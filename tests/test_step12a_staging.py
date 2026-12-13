"""Disposable local archives only; no SMB, GPU or OS input resources."""
from pathlib import Path
import json
import os
import runpy
import subprocess
import sys

import numpy as np
import pyarrow.parquet as pq
import pytest

from legamer.dataset.recorder import EpisodeRecorder, digest
from legamer.dataset.replay import list_episodes, ReplayEnv
from legamer.dataset.staging import archive_game_episodes, stage_from_archive, clean_staging
from legamer.dataset.mixed import MixedGameDataset
from legamer.dataset.window import LeGamerWindowDataset
from legamer.core.codec import Event
from legamer.envs.synthetic_ui import SyntheticUIEnv


@pytest.fixture
def cold_source(tmp_path):
    source=tmp_path/'source'
    for game,count in (('long_game',4),('short_game',1)):
        root=source/game
        for index in range(count):
            env=SyntheticUIEnv();env.reset(100+index,'train','click')
            with EpisodeRecorder(root,env,episode_id=f'ep{index}') as writer:
                writer.record_events((Event(10,'move',value=(2,1)),))
                writer.record_events((Event(110,'move',value=(2,1)),))
                writer.finalize()
            for folder,ext in (('feedback','parquet'),('goals','parquet'),('audio','wav'),('custom','json')):
                path=root/folder/f'ep{index}.{ext}';path.parent.mkdir(exist_ok=True)
                if ext=='parquet':
                    from legamer.dataset.recorder import write_table
                    write_table(path,[dict(episode_id=f'ep{index}',note='optional')])
                else:path.write_bytes(b'sidecar payload')
        pending=root/'.pending'/'not_committed';pending.mkdir(parents=True)
        (pending/'ep0.secret').write_text('not committed')
        (root/'ep0.part').write_text('partial')
    return source


def test_archive_bundle_idempotence_collision_and_verified_prune(cold_source,tmp_path):
    archive=tmp_path/'archive'
    result=archive_game_episodes(cold_source,archive)
    assert result['copied_episodes']==5 and result['pruned_episodes']==0
    assert not list(archive.rglob('*.part')) and not list(archive.rglob('.pending'))
    for game in ('long_game','short_game'):
        assert (archive/game/'custom/ep0.json').is_file()
        assert (archive/game/'audio/ep0.wav').is_file()
        assert ReplayEnv(archive/game,'ep0').validate()['frames_valid']
    again=archive_game_episodes(cold_source,archive)
    assert again['skipped_episodes']==5 and again['copied_episodes']==0
    target=archive/'long_game'/'custom/ep0.json';original=target.read_bytes();target.write_bytes(b'changed payload')
    with pytest.raises(ValueError,match='collision'):archive_game_episodes(cold_source,archive,prune_source=True)
    assert len(list_episodes(cold_source/'long_game'))==4
    target.write_bytes(original)
    pruned=archive_game_episodes(cold_source,archive,prune_source=True,verify_sha256=False)
    assert pruned['pruned_episodes']==5
    assert (cold_source/'long_game/meta/info.json').is_file()
    assert not list_episodes(cold_source/'long_game') and not (cold_source/'long_game/custom/ep0.json').exists()
    assert (cold_source/'long_game/.pending/not_committed/ep0.secret').is_file()


def test_replay_and_staging_manifest_policies(tmp_path):
    from legamer.dataset.recorder import write_table

    archive = tmp_path/'archive'
    game = archive/'game'
    env = SyntheticUIEnv()
    env.reset(100, 'train', 'click')
    with EpisodeRecorder(game, env, episode_id='ep0') as writer:
        writer.record_events((Event(10,'move',value=(2,1)),))
        writer.record_events((Event(110,'move',value=(2,1)),))
        writer.finalize()
    assert ReplayEnv(game, 'ep0').validate()['frames_valid']

    marker_path = game/'meta/episodes/ep0.parquet'
    marker = pq.read_table(marker_path).to_pylist()[0]
    assets = json.loads(marker['assets_json'])
    extra = 'custom/ep0.json'
    extra_path = game/extra
    extra_path.parent.mkdir()
    extra_path.write_bytes(b'{}')
    assets[extra] = digest(extra_path)
    marker['assets_json'] = json.dumps(assets)
    write_table(marker_path, [marker])

    with pytest.raises(ValueError, match='invalid asset manifest paths'):
        ReplayEnv(game, 'ep0')
    hot = tmp_path/'hot'
    stage_from_archive(archive, hot, seconds_per_game=.1)
    assert digest(hot/'game'/extra) == assets[extra]
    assert pq.read_table(hot/'game/meta/episodes/ep0.parquet').to_pylist()[0]['assets_json'] == marker['assets_json']

    del assets['signals/ep0.parquet']
    marker['assets_json'] = json.dumps(assets)
    write_table(marker_path, [marker])
    with pytest.raises(ValueError, match='invalid asset manifest paths'):
        ReplayEnv(game, 'ep0')
    with pytest.raises(ValueError, match='incomplete episode manifest'):
        stage_from_archive(archive, tmp_path/'incomplete', seconds_per_game=.1)


def test_stage_time_selection_budget_audio_and_actual_loaders(cold_source,tmp_path,monkeypatch):
    from collections import Counter

    archive=tmp_path/'archive';archive_game_episodes(cold_source,archive)
    marker_reads, signal_reads = Counter(), Counter()
    read_table = pq.read_table

    def count_tables(path, *args, **kwargs):
        if not isinstance(path, (str, Path)):
            marker_reads['buffer'] += 1
        elif Path(path).parent.name == 'signals':
            signal_reads[Path(path)] += 1
        elif Path(path).parent.name == 'episodes':
            pytest.fail('episode marker must not be reopened for Parquet parsing')
        return read_table(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(pq, 'read_table', count_tables)
        result=stage_from_archive(archive,tmp_path/'hot1',seconds_per_game=.3,seed=17)
    assert marker_reads['buffer'] == len(signal_reads) == sum(signal_reads.values()) == 5
    other=stage_from_archive(archive,tmp_path/'hot2',seconds_per_game=.3,seed=17)
    assert result['games']==other['games']
    assert len(result['games']['long_game']['episode_ids'])==3
    assert result['games']['short_game']['shortfall_seconds']==pytest.approx(.2)
    hot=tmp_path/'hot1';assert not list(hot.rglob('*.wav'))
    assert (hot/'short_game/feedback/ep0.parquet').is_file() and (hot/'short_game/goals/ep0.parquet').is_file()
    dataset=MixedGameDataset(hot,keep_idle_ratio=1)
    assert dataset.sample(np.random.default_rng(1)).game in ('long_game','short_game')
    windows=LeGamerWindowDataset(hot/'short_game',split='train')
    assert windows[0]['images'].shape==(4,3,256,256)
    exact=sum(p.stat().st_size for p in hot.rglob('*') if p.is_file())
    assert result['total_bytes']+result['manifest_bytes']==exact
    with pytest.raises(ValueError,match='budget'):stage_from_archive(archive,tmp_path/'budget',seconds_per_game=.3,max_bytes=1)
    assert not (tmp_path/'budget').exists()
    audio=stage_from_archive(archive,tmp_path/'with_audio',seconds_per_game=.1,games=['short_game'],include_audio=True)
    assert (tmp_path/'with_audio/short_game/audio/ep0.wav').is_file()
    sequential=stage_from_archive(archive,tmp_path/'seq',seconds_per_game=.1,games=['long_game'],selection='sequential')
    assert sequential['games']['long_game']['episode_ids']==['ep0']
    newest=stage_from_archive(archive,tmp_path/'new',seconds_per_game=.1,games=['long_game'],selection='newest')
    assert newest['games']['long_game']['episode_ids']==['ep3']
    with pytest.raises(ValueError,match='filters'):
        stage_from_archive(archive,tmp_path/'profile',allowed_profiles=['game_raw_counts'])
    assert not (tmp_path/'profile').exists()


def test_schema_preflight_and_injected_copy_failure_do_not_publish(cold_source,tmp_path,monkeypatch):
    import legamer.dataset.staging as module
    archive=tmp_path/'archive';archive_game_episodes(cold_source,archive)
    info=archive/'short_game/meta/info.json';old=info.read_text();changed=json.loads(old);changed['fps']=99;info.write_text(json.dumps(changed))
    with pytest.raises(ValueError,match='schema/config'):archive_game_episodes(cold_source,archive)
    info.write_text(old)
    marker = archive/'long_game/meta/episodes/ep0.parquet'
    saved = marker.read_bytes()
    verify = module._verify_episode

    def change_marker(root, episode):
        marker.write_bytes(saved[:-1] + bytes([saved[-1] ^ 1]))
        return verify(root, episode)

    with monkeypatch.context() as patch:
        patch.setattr(module, '_verify_episode', change_marker)
        with pytest.raises(ValueError, match='source asset checksum.*meta/episodes'):
            stage_from_archive(archive,tmp_path/'stale_marker',selection='sequential')
    assert not (tmp_path/'stale_marker').exists()
    marker.write_bytes(saved)
    original=module.shutil.copyfile
    def fail(source,dest,*args,**kw):
        if 'videos' in str(source):raise OSError('injected copy failure')
        return original(source,dest,*args,**kw)
    monkeypatch.setattr(module.shutil,'copyfile',fail)
    with pytest.raises(OSError,match='injected'):stage_from_archive(archive,tmp_path/'failed')
    assert not (tmp_path/'failed').exists() and not list(tmp_path.glob('.failed-staging-*'))
    with pytest.raises(OSError,match='injected'):
        archive_game_episodes(cold_source,tmp_path/'broken_archive',prune_source=True)
    assert list_episodes(cold_source/'long_game') and not list((tmp_path/'broken_archive').rglob('meta/episodes/*.parquet'))
    def corrupt(source,dest,*args,**kw):
        result=original(source,dest,*args,**kw)
        if 'videos' in str(source):
            path=Path(dest);data=bytearray(path.read_bytes());data[0]^=1;path.write_bytes(data)
        return result
    monkeypatch.setattr(module.shutil,'copyfile',corrupt)
    with pytest.raises(ValueError,match='copied asset checksum'):
        archive_game_episodes(cold_source,tmp_path/'corrupt_archive',verify_sha256=False,prune_source=True)
    assert len(list_episodes(cold_source/'long_game'))==4


def test_cleanup_guard_and_cli_roundtrip(cold_source,tmp_path):
    script=Path(__file__).resolve().parents[1]/'scripts/stage_dataset.py'
    def cli(*args):
        return subprocess.run([sys.executable,'-I','-B',str(script),*map(str,args)],capture_output=True,text=True,encoding='utf8',timeout=60)
    assert cli('--help').returncode==0
    archive=tmp_path/'archive';run=cli('archive','--source',cold_source,'--archive',archive)
    assert run.returncode==0,run.stderr
    hot=tmp_path/'hot';run=cli('stage','--archive',archive,'--staging',hot,'--game-seconds','long_game=0.1','--seconds-per-game','0.1','--max-gb','0.01','--profile','ui_client_px')
    assert run.returncode==0,run.stderr
    with pytest.raises(ValueError,match='manifest'):clean_staging(cold_source)
    assert cold_source.exists()
    extra=hot/'user_notes.txt';extra.write_text('preserve')
    with pytest.raises(ValueError,match='unmanaged'):clean_staging(hot)
    assert extra.exists() and (hot/'staging_manifest.json').is_file()
    extra.unlink();run=cli('clean','--staging',hot)
    assert run.returncode==0,run.stderr
    assert not hot.exists() and list_episodes(archive/'short_game')==['ep0']


def test_path_ownership_isolation_and_layer_import(cold_source,tmp_path):
    import legamer.dataset.staging as module
    with pytest.raises(ValueError,match='overlap'):archive_game_episodes(cold_source,cold_source/'archive')
    with pytest.raises(ValueError,match='unsafe'):module._path(tmp_path,'../outside')
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.staging;assert 'torch' not in sys.modules and not any(n.startswith('PyQt') for n in sys.modules)"
    run=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
    outside=tmp_path/'outside';outside.write_text('keep')
    marker=cold_source/'long_game/meta/episodes/ep0.parquet'
    rows=pq.read_table(marker).to_pylist();assets=json.loads(rows[0]['assets_json']);assets['../outside']=digest(outside)
    rows[0]['assets_json']=json.dumps(assets)
    import pyarrow as pa
    pq.write_table(pa.Table.from_pylist(rows),marker)
    with pytest.raises(ValueError,match='unsafe'):archive_game_episodes(cold_source,tmp_path/'unsafe_archive',prune_source=True)
    assert outside.read_text()=='keep' and marker.exists() and not (tmp_path/'unsafe_archive').exists()
