"""Real compressed-media importer checks; no downloads, torch, GPU or OS hooks."""
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import tarfile

import numpy as np
import pyarrow.parquet as pq
import pytest

from legamer.core.action_registry import PHYSICAL_CHANNELS as CHANNELS
from legamer.dataset.lumine2 import import_lumine2, read_events
from legamer.dataset.mixed import MixedGameDataset
from legamer.dataset.replay import ReplayEnv, list_episodes
from legamer.dataset.window import LeGamerWindowDataset
from legamer.dataset.video import ffmpeg_path


@pytest.fixture
def clip(tmp_path):
    source=tmp_path/'game'/'clips';source.mkdir(parents=True)
    video=source/'one.mp4';exe=ffmpeg_path()
    subprocess.run([exe,'-hide_banner','-loglevel','error','-f','lavfi','-i',
                    'color=c=blue:s=960x540:r=60:d=0.65','-c:v','libx264','-pix_fmt','yuv420p',str(video)],check=True,timeout=30)
    rows=[dict(time=1,type=0,keyCode=65),dict(time=5,type=3,mouseX=3,mouseY=-2),
          dict(time=8,type=3,mouseX=5,mouseY=0),dict(time=15,type=2,mouseX=480,mouseY=270),
          dict(time=51,type=4,mouseButton='Left'),dict(time=60,type=5,mouseButton='Left'),
          dict(time=101,type=4,mouseButton='Right'),dict(time=110,type=5,mouseButton='Right'),
          dict(time=151,type=4,mouseButton='Middle'),dict(time=160,type=5,mouseButton='Middle'),
          dict(time=201,type=6,mouseY=240),dict(time=310,type=1,keyCode=65),
          dict(time=351,type=0,keyCode=255),dict(time=451,type=1,keyCode=255)]
    (source/'one.macroEvents.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows),encoding='utf8')
    return source


def make_tar(source, destination):
    with tarfile.open(destination,'w') as tar:
        for p in sorted(source.iterdir()):tar.add(p,arcname=p.name)
    return destination


def signals(root):
    episodes=[]
    for eid in list_episodes(root):
        marker=pq.read_table(root/'meta/episodes'/f'{eid}.parquet').to_pylist()[0]
        episodes.append((json.loads(marker['lumine2_json'])['start_tick'],eid))
    return [(start,eid,pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist()) for start,eid in sorted(episodes)]


def test_tar_roundtrip_segment_state_profiles_and_skip(clip,tmp_path):
    shard=make_tar(clip,tmp_path/'000.tar');output=tmp_path/'out'
    result=import_lumine2(shard,output,game_name='한글 게임',segment_seconds=.2)
    root=Path(result['roots'][0]);info=json.loads((root/'meta/info.json').read_text())
    assert info['schema_version']=='0.5' and info['profile']=='game_raw_counts'
    assert info['source_kind']=='lumine2_import' and info['supervised_input_enabled']
    assert result['committed_segments']==3 and result['unmapped_vk_count']==2
    parts=signals(root);assert [x[0] for x in parts]==[0,4,8]
    first=parts[0][2][0];action=json.loads(first['action_json'])['step']
    assert first['loss_mask'] and action['dx']==(8) and action['dy']==(-2)
    assert action['commands'][CHANNELS.index('A')]==1
    assert parts[1][2][0]['held_before'][CHANNELS.index('A')]
    assert json.loads(parts[1][2][0]['action_json'])['step']['wheel_y']==1
    assert not parts[2][2][0]['loss_mask'] # rare key remains down across segment boundary
    for tick,button in ((1,'LMB'),(2,'RMB'),(3,'MMB')):
        assert json.loads(parts[0][2][tick]['action_json'])['step']['commands'][CHANNELS.index(button)]==3
    for _,eid,rows in parts:
        assert rows[-1]['unsupported_reason']=='terminal_boundary' and not rows[-1]['loss_mask']
        replay=ReplayEnv(root,eid);assert replay.validate()['frames_valid']
    ds=LeGamerWindowDataset(root,split='train');sample=ds[ds.index.index((parts[0][1],0))]
    assert sample['images'].shape==(4,3,432,768)
    assert sample['state'].profile=='game_raw_counts' and any(sample['observation_supported'])
    assert ds[ds.index.index((parts[0][1],1))]['state'].cursor_uv==(.5,.5) and not sample['state'].cursor_position_valid
    mixed=MixedGameDataset(output,keep_idle_ratio=1,allowed_profiles=('game_raw_counts',))
    assert mixed.sample(np.random.default_rng(4)).profile=='game_raw_counts'
    again=import_lumine2(shard,output,game_name='한글 게임',segment_seconds=.2)
    assert again['skipped_clips']==1 and len(list_episodes(root))==3
    assert not list((output/'.tmp_lumine2').iterdir()) and shard.exists()


def test_lumine2_shard_receipt_skips_only_verified_nondestructive_repeats(clip, tmp_path, monkeypatch):
    from legamer.dataset import lumine2, video_digests
    from legamer.tools import stt_model_hash

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    shard = make_tar(clip, tmp_path/'indexed.tar')
    uses_cache = stt_model_hash._on_local_ntfs(shard)
    reads = []
    direct = stt_model_hash.file_sha256

    def measured_sha(path):
        reads.append(path)
        return direct(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', measured_sha)
    monkeypatch.setattr(video_digests, 'file_sha256', measured_sha)
    output = tmp_path/'out'
    options = dict(game_name='indexed', segment_seconds=.2)
    initial = import_lumine2(shard, output, **options)
    root = Path(initial['roots'][0])
    receipt, = (root/'meta/lumine2/shards-v1').glob('*.json')
    calls = []
    scans = []
    original = lumine2._local_pair
    original_pairs = lumine2._pairs

    def measured_pairs(path):
        scans.append(path)
        return original_pairs(path)

    monkeypatch.setattr(lumine2, '_pairs', measured_pairs)

    def measured(*args, **kwargs):
        calls.append(args[0])
        return original(*args, **kwargs)

    monkeypatch.setattr(lumine2, '_local_pair', measured)
    reads.clear()
    assert import_lumine2(shard, output, **options)['skipped_clips'] == 1
    assert calls == [] and scans == []
    if uses_cache:
        assert reads == []

    legacy = json.loads(receipt.read_text('utf-8'))
    del legacy['receipt_sha256']
    receipt.write_text(json.dumps(legacy), encoding='utf-8')
    assert import_lumine2(shard, output, **options)['skipped_clips'] == 1
    assert calls == [] and scans == [shard]
    assert 'receipt_sha256' in json.loads(receipt.read_text('utf-8'))
    scans.clear()

    # Change only archive padding and restore mtime to exercise NTFS change-time invalidation.
    before = json.loads(receipt.read_bytes())['shard_sha256']
    reads.clear()
    stat = shard.stat()
    with shard.open('r+b') as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b'x')
    os.utime(shard, ns=(stat.st_atime_ns, stat.st_mtime_ns))
    assert (shard.stat().st_size, shard.stat().st_mtime_ns) == (stat.st_size, stat.st_mtime_ns)
    assert import_lumine2(shard, output, **options)['skipped_clips'] == 1
    assert reads == [shard.resolve()]
    assert json.loads(receipt.read_bytes())['shard_sha256'] != before
    assert calls == [shard] and scans == [shard]
    reads.clear()
    assert import_lumine2(shard, output, **options)['skipped_clips'] == 1
    assert calls == [shard] and scans == [shard]
    if uses_cache:
        assert reads == []

    altered = json.loads(receipt.read_text('utf-8'))
    altered['receipt_sha256'] = '0' * 64
    receipt.write_text(json.dumps(altered), encoding='utf-8')
    assert import_lumine2(shard, output, **options)['skipped_clips'] == 1
    assert calls == [shard, shard] and scans == [shard, shard]
    changed_recipe = import_lumine2(shard, output, game_name='indexed', segment_seconds=.25)
    assert changed_recipe['converted_clips'] == 1
    assert calls == [shard, shard, shard]

    indexed_receipt = json.loads(receipt.read_text('utf-8'))
    clip_receipt = root/'meta/lumine2'/f"{indexed_receipt['clips'][0]}.json"
    eid = json.loads(clip_receipt.read_text('utf-8'))['episodes'][0]
    marker = root/'meta/episodes'/f'{eid}.parquet'
    hidden = tmp_path/'missing-marker.parquet'
    marker.rename(hidden)
    try:
        with monkeypatch.context() as scoped:
            def require_scan(path):
                assert path == shard
                raise RuntimeError('header scan required')
            scoped.setattr(lumine2, '_pairs', require_scan)
            with pytest.raises(RuntimeError, match='header scan required'):
                import_lumine2(shard, output, **options)
    finally:
        hidden.rename(marker)
    with (root/'videos/screen'/f'{eid}.mp4').open('ab') as stream:
        stream.write(b'tampered output')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        import_lumine2(shard, output, delete_source_tar=True, **options)
    assert calls == [shard, shard, shard, shard] and shard.exists()


@pytest.mark.parametrize('name,kind',[('../evil.mp4','file'),('/absolute.mp4','file'),('C:/evil.mp4','file'),('safe.mp4','symlink'),('safe.mp4','hardlink')])
def test_unsafe_tar_is_rejected_without_source_deletion(tmp_path,name,kind):
    shard=tmp_path/'unsafe.tar'
    with tarfile.open(shard,'w') as tar:
        entry=tarfile.TarInfo(name)
        if kind!='file':entry.type=tarfile.SYMTYPE if kind=='symlink' else tarfile.LNKTYPE;entry.linkname='outside'
        tar.addfile(entry,io.BytesIO())
    with pytest.raises(ValueError,match='unsafe TAR'):
        import_lumine2(shard,tmp_path/'out',delete_source_tar=True)
    assert shard.exists() and not list((tmp_path/'out').rglob('*.parquet'))


@pytest.mark.parametrize('rows',[[{'time':-1,'type':0,'keyCode':65}],
    [{'time':float('nan'),'type':0,'keyCode':65}],
    [{'time':2,'type':0,'keyCode':65},{'time':1,'type':1,'keyCode':65}]])
def test_event_clock_rejected_before_commits(clip,tmp_path,rows):
    (clip/'one.macroEvents.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    shard=make_tar(clip,tmp_path/'bad.tar')
    with pytest.raises(ValueError):import_lumine2(shard,tmp_path/'out',delete_source_tar=True)
    assert shard.exists() and not list((tmp_path/'out').rglob('*.parquet'))


def test_invalid_event_after_conversion_limit_prevents_all_commits(clip, tmp_path):
    events = clip / 'one.macroEvents.jsonl'
    with events.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(dict(time=900, type=3, mouseX=1)) + '\n')
    shard = make_tar(clip, tmp_path / 'late-invalid.tar')
    output = tmp_path / 'out'
    with pytest.raises(ValueError, match='integer payload required'):
        import_lumine2(shard, output, segment_seconds=.1, max_seconds_per_clip=.2)
    assert not list(output.rglob('*.parquet'))
    assert not list((output / '.tmp_lumine2').iterdir())
    assert shard.exists()


def test_event_proof_reuses_prefix_and_rejects_changed_tail(clip, tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import lumine2

    monkeypatch.setattr(lumine2, '_MIN_EVENT_SNAPSHOT', 0)
    source = clip/'one.macroEvents.jsonl'
    rows = [json.loads(line) for line in source.read_text(encoding='utf8').splitlines()]
    rows[2]['time'] = rows[1]['time']  # Two moves at the same time retain their source order.
    source.write_text(''.join(json.dumps(row)+'\n' for row in rows), encoding='utf8')
    output = tmp_path/'out'
    original = lumine2._validated_events
    modes = []

    def track(*args, **kwargs):
        modes.append(kwargs['verified'])
        return original(*args, **kwargs)

    monkeypatch.setattr(lumine2, '_validated_events', track)

    def run(game, length, source=clip):
        summary = import_lumine2(source, output, game_name=game, segment_seconds=length,
                                 max_seconds_per_clip=.4, max_long_side=64)
        root = Path(summary['roots'][0])
        result = []
        for start, eid, labels in signals(root):
            raw = [json.loads(line) for line in (root/'raw/events'/f'{eid}.jsonl').read_text('utf8').splitlines()]
            for row in raw:
                row.pop('episode_id')
                row.pop('event_id')
            for row in labels:
                row.pop('episode_id')
                row['frame_id'] = row['frame_id'].removeprefix(eid + ':')
            result.append((start, labels, raw))
        return result

    shard = make_tar(clip, tmp_path/'clip.tar')
    run('prime', .20, shard)
    warm = run('same-events', .15)
    assert modes == [False, True]
    assert [row['value'] for row in warm[0][2] if row['kind'] == 'move'][:2] == [[3, -2], [5, 0]]
    assert warm[1][1][0]['held_before'][CHANNELS.index('A')]
    with closing(sqlite3.connect(output/'.lumine2-pts.sqlite3')) as db, db:
        db.execute("UPDATE event_proofs_v1 SET checksum=x'00'")
    assert run('repaired', .15) == warm
    assert modes == [False, True, False]

    with source.open('a', encoding='utf8') as stream:
        stream.write(json.dumps(dict(time=900, type=3, mouseX=1)) + '\n')
    with pytest.raises(ValueError, match='integer payload required'):
        run('bad', .15)
    assert modes[-1] is False
    assert not list((output/'bad').rglob('*.parquet'))


def test_folder_cli_caps_and_safe_source_deletion(clip,tmp_path):
    script=Path(__file__).resolve().parents[1]/'scripts/import_lumine2.py'
    help_result=subprocess.run([sys.executable,'-I','-B',str(script),'--help'],capture_output=True,text=True)
    assert help_result.returncode==0 and '--delete-source-tar' in help_result.stdout
    cmd=[sys.executable,'-I','-B',str(script),'--source',str(clip),'--output-dir',str(tmp_path/'folder-out'),
         '--max-seconds','0.3','--segment-seconds','0.2']
    run=subprocess.run(cmd,capture_output=True,text=True,encoding='utf8',timeout=60)
    assert run.returncode==0,run.stderr
    assert json.loads(run.stdout)['converted_clips']==1
    shard=make_tar(clip,tmp_path/'keep.tar')
    import_lumine2(shard,tmp_path/'capped',max_clips=1,delete_source_tar=True)
    assert shard.exists()
    import_lumine2(shard,tmp_path/'complete',delete_source_tar=True)
    assert not shard.exists()


def test_folder_video_digest_reuses_mp4_and_rechecks_each_input(clip, tmp_path, monkeypatch):
    import struct
    from legamer.dataset import lumine2, video_digests
    from legamer.tools import stt_model_hash

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    video, events = clip/'one.mp4', clip/'one.macroEvents.jsonl'
    with video.open('ab') as stream:
        stream.write(struct.pack('>I4sB', 9, b'free', 0))
    uses_cache = stt_model_hash._on_local_ntfs(video)
    video_reads, event_reads = [], []
    direct = stt_model_hash.file_sha256
    old_digest = lumine2.digest

    def source_hash(path):
        if path == video:
            video_reads.append(path)
        return direct(path)

    def file_hash(path):
        if path == events:
            event_reads.append(path)
        return old_digest(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', source_hash)
    monkeypatch.setattr(video_digests, 'file_sha256', source_hash)
    monkeypatch.setattr(lumine2, 'digest', file_hash)
    output = tmp_path/'folder'
    options = dict(game_name='folder', max_long_side=128, segment_seconds=.2)

    def run():
        video_reads.clear()
        event_reads.clear()
        result = import_lumine2(clip, output, **options)
        assert event_reads == [events]
        return result

    first = run()
    assert first['converted_clips'] == 1 and video_reads == [video]
    root = Path(first['roots'][0])
    receipts = root/'meta/lumine2'
    original, = receipts.glob('*.json')
    assert run()['skipped_clips'] == 1
    assert video_reads == ([] if uses_cache else [video])

    before = video.stat()
    with video.open('r+b') as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b'\x01')
    os.utime(video, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (video.stat().st_size, video.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert run()['converted_clips'] == 1 and video_reads == [video]
    revised = set(receipts.glob('*.json'))
    assert len(revised) == 2 and original in revised

    before = events.stat()
    event_bytes = events.read_bytes()
    changed = event_bytes.replace(b'"mouseX": 3', b'"mouseX": 4', 1)
    assert changed != event_bytes and len(changed) == len(event_bytes)
    events.write_bytes(changed)
    os.utime(events, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert run()['converted_clips'] == 1
    assert video_reads == ([] if uses_cache else [video])
    assert len(set(receipts.glob('*.json')) - revised) == 1


def test_multiple_clips_share_one_marker_scan(clip,tmp_path,monkeypatch):
    from contextlib import contextmanager
    import shutil
    import legamer.dataset.lumine2 as module
    from legamer.dataset import video_digests
    from legamer.tools import stt_model_hash

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    for key in ('two', 'three'):
        shutil.copyfile(clip/'one.mp4', clip/f'{key}.mp4')
        shutil.copyfile(clip/'one.macroEvents.jsonl', clip/f'{key}.macroEvents.jsonl')
    out = tmp_path/'out'
    options = dict(max_long_side=128, segment_seconds=.2)
    initial = import_lumine2(clip, out, max_clips=1, **options)
    root = Path(initial['roots'][0])
    before = {path.name: path.read_bytes() for path in (root/'meta/episodes').glob('*.parquet')}

    scans = []
    read_markers = module._episode_markers

    def count_markers(folder):
        seen = []
        scans.append(seen)
        for eid, marker in read_markers(folder):
            seen.append(eid)
            yield eid, marker

    monkeypatch.setattr(module, '_episode_markers', count_markers)
    result = import_lumine2(clip, out, **options)
    assert scans == [sorted(Path(name).stem for name in before)]
    assert result['converted_clips'] == 2 and result['skipped_clips'] == 1
    assert len(list_episodes(root)) == 9
    assert all((root/'meta/episodes'/name).read_bytes() == raw for name, raw in before.items())
    opened = []
    closed = []
    original_reader = stt_model_hash._hash_rows

    @contextmanager
    def track_reader(database):
        opened.append(database)
        with original_reader(database) as lookup:
            yield lookup
        closed.append(database)

    monkeypatch.setattr(stt_model_hash, '_hash_rows', track_reader)
    assert import_lumine2(clip, out, **options)['skipped_clips'] == 3
    assert len(scans) == 1
    if stt_model_hash._on_local_ntfs(clip):
        expected = tmp_path/'profile'/'legamer'/video_digests._VIDEO_ASSET_DB
        assert opened == closed == [expected]


def test_partial_commit_retry_and_exact_segment_boundary(clip,tmp_path,monkeypatch):
    import legamer.dataset.lumine2 as module
    original=module._LumineSegment.finalize;calls=[]
    def fail_second(self):
        calls.append(1)
        if len(calls)==2:raise RuntimeError('injected encoder failure')
        return original(self)
    monkeypatch.setattr(module._LumineSegment,'finalize',fail_second)
    shard=make_tar(clip,tmp_path/'retry.tar');out=tmp_path/'out'
    with pytest.raises(RuntimeError,match='injected'):import_lumine2(shard,out,segment_seconds=.2,delete_source_tar=True)
    assert shard.exists()
    first, = out.glob('*/meta/episodes/*.parquet')
    marker = first.read_bytes()
    monkeypatch.setattr(module._LumineSegment,'finalize',original)
    result=import_lumine2(shard,out,segment_seconds=.2)
    assert result['committed_segments']==3 and len(list_episodes(Path(result['roots'][0])))==3
    assert first.read_bytes() == marker
    # 0.45 seconds -> eight complete ticks, no empty third segment at t=0.4.
    boundary=import_lumine2(clip,tmp_path/'boundary',segment_seconds=.2,max_seconds_per_clip=.45)
    assert boundary['ticks']==8 and boundary['committed_segments']==2


def test_raw_count_trainer_real_step_and_policy_profile_guard(clip,tmp_path):
    import runpy
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.adapters.trainer import MixedGameTrainer
    imported=import_lumine2(clip,tmp_path/'train',max_long_side=32)
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base,_=setup()
    from legamer.dataset.lumine2 import IMPORT_MASK, IMPORT_MOTION
    policy=HNetBCPolicy(base.lm,vision_backend='conv_precision',action_profile='game_raw_counts',motion=IMPORT_MOTION,max_center_tokens=32)
    trainer=MixedGameTrainer(policy,tmp_path/'train',allowed_profiles=('game_raw_counts',),keep_idle_ratio=1,recon_weight=0,training_capabilities=IMPORT_MASK)
    _,sample=trainer._next_sample()
    assert sample['state'].profile=='game_raw_counts' and policy._state(sample['state']).profile=='game_raw_counts'
    action_before = [parameter.detach().clone() for parameter in policy.action.parameters()]
    result = trainer.train_step()
    assert np.isfinite(result['loss'])
    assert any(not torch.equal(before, after)
               for before, after in zip(action_before, policy.action.parameters()))
    assert all(parameter.grad is None for parameter in policy.action.parameters())
    assert all(not parameter.requires_grad and parameter.grad is None for parameter in policy.lm.parameters())
    with pytest.raises(ValueError,match='profile mismatch'):
        base._state(sample['state'])


def test_causal_nonintegral_video_sampling(tmp_path,monkeypatch):
    from legamer.dataset.lumine2 import _decode_causal
    from legamer.dataset.video_import import _decoded_video
    exe=ffmpeg_path();video=tmp_path/'24fps.mp4'
    subprocess.run([exe,'-hide_banner','-loglevel','error','-f','lavfi','-i','testsrc2=s=64x64:r=24:d=0.3',
                    '-c:v','libx264','-pix_fmt','yuv420p',str(video)],check=True,timeout=30)
    native=list(_decoded_video(video,exe,64,64,24))
    sampled=list(_decode_causal(video,exe,64,64,4))
    assert len(sampled)==4
    assert all(np.array_equal(frame,native[index]) for frame,index in zip(sampled,(0,1,2,3)))

    children=[]
    popen=subprocess.Popen
    def track(*args, **kwargs):
        child=popen(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(subprocess,'Popen',track)
    for frames,count in ((_decoded_video(video,exe,64,64,24),1),(_decode_causal(video,exe,64,64,4),2)):
        children.clear()
        try:
            assert np.array_equal(next(frames),native[0])
        finally:
            frames.close()
        assert len(children)==count
        assert all(child.stdout.closed and child.returncode is not None for child in children)


def test_causal_timestamp_cache_reuses_across_segmentation_and_repairs(clip, tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3

    output = tmp_path / 'output'
    spawn = subprocess.Popen
    calls = []

    def track(args, *other, **kwargs):
        if any('best_effort_timestamp_time' in value for value in args):
            calls.append('timestamps')
        elif 'stream=width,height,duration:format=duration' in args:
            calls.append('stream')
        return spawn(args, *other, **kwargs)

    monkeypatch.setattr(subprocess, 'Popen', track)

    def imported(game, seconds):
        root, = import_lumine2(clip, output, game_name=game, segment_seconds=seconds,
                               max_long_side=64)['roots']
        root = Path(root)
        return [
            (start, pq.read_table(root / 'frames' / 'screen' / f'{eid}.parquet',
                                  columns=['raw_image_sha256', 'decoded_image_sha256']).to_pylist(),
             [{**row, 'episode_id': None, 'frame_id': row['frame_id'].removeprefix(eid + ':')}
              for row in rows])
            for start, eid, rows in signals(root)
        ]

    imported('prime', .20)
    assert calls == ['stream', 'timestamps']
    database = output / '.lumine2-pts.sqlite3'
    with closing(sqlite3.connect(database)) as db, db:
        db.execute('DROP TABLE streams_v1')  # A cache made before metadata reuse.
    connect = sqlite3.connect
    readers = []

    def count_reader(path, *args, **kwargs):
        db = connect(path, *args, **kwargs)
        if path == database.as_uri() + '?mode=ro':
            readers.append(db)
        return db

    with monkeypatch.context() as scoped:
        scoped.setattr(sqlite3, 'connect', count_reader)
        warm = imported('warm', .30)
    assert calls == ['stream', 'timestamps', 'stream']
    reader, = readers
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        reader.execute('SELECT 1')

    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE streams_v1 SET checksum=x'00'")
    assert imported('repaired-stream', .30) == warm
    assert calls == ['stream', 'timestamps', 'stream', 'stream']

    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE timestamps SET checksum=x'00'")
    assert imported('repaired-timestamps', .30) == warm
    assert calls == ['stream', 'timestamps', 'stream', 'stream', 'timestamps']
    assert imported('warm-again', .30) == warm
    assert calls == ['stream', 'timestamps', 'stream', 'stream', 'timestamps']


def test_lumine_cache_reader_is_lazy_and_closes_on_error(tmp_path, monkeypatch):
    import sqlite3
    from legamer.dataset.lumine_pts_cache import PTS, TimestampCache

    path = tmp_path/'cache.sqlite3'
    cache = TimestampCache(path)
    readers = []
    connect = sqlite3.connect

    def tracked(database, *args, **kwargs):
        db = connect(database, *args, **kwargs)
        if database == path.as_uri() + '?mode=ro':
            readers.append(db)
        return db

    monkeypatch.setattr(sqlite3, 'connect', tracked)
    with pytest.raises(RuntimeError, match='stop import'):
        with cache.read_session():
            assert cache.read_stream(b'a') is None and not readers
            cache.write(b'a', 1, PTS.pack(0), stream=(64, 32, 1.), event_key=b'proof')
            assert cache.read_stream(b'a') == (64, 32, 1.)
            assert cache.read(b'a', 1).tolist() == [0]
            assert cache.event_validated(b'proof')
            cache.write(b'b', 1, PTS.pack(0), stream=(32, 64, 1.))
            assert cache.read_stream(b'b') == (32, 64, 1.)
            assert len(readers) == 1
            raise RuntimeError('stop import')
    with pytest.raises(sqlite3.ProgrammingError, match='closed'):
        readers[0].execute('SELECT 1')


def test_tail_event_receipt_never_allows_source_deletion(clip,tmp_path):
    with (clip/'one.macroEvents.jsonl').open('a') as stream:stream.write(json.dumps(dict(time=1000,type=0,keyCode=65))+'\n')
    shard=make_tar(clip,tmp_path/'tail.tar');output=tmp_path/'out'
    import_lumine2(shard,output,delete_source_tar=True)
    assert shard.exists()
    again=import_lumine2(shard,output,delete_source_tar=True)
    assert again['skipped_clips']==1 and shard.exists()


def test_import_reuses_only_matching_verified_mp4(clip, tmp_path, monkeypatch):
    from legamer.dataset import lumine2, recorder

    options = dict(game_name='sample', segment_seconds=.35)
    indexed = import_lumine2(clip, tmp_path/'indexed', **options)
    previous = Path(indexed['roots'][0])
    old_signals = signals(previous)
    called = []
    checked = []
    encode = recorder.encode_video
    verify = recorder.verify_quality
    decode = recorder.decode_frames
    decodes = []

    def counted_decode(*args, **kwargs):
        decodes.append(1)
        return decode(*args, **kwargs)

    def counted_encode(*args, **kwargs):
        called.append(1)
        return encode(*args, **kwargs)

    def counted_verify(*args, **kwargs):
        checked.append(1)
        return verify(*args, **kwargs)

    monkeypatch.setattr(recorder, 'encode_video', counted_encode)
    monkeypatch.setattr(recorder, 'verify_quality', counted_verify)
    monkeypatch.setattr(recorder, 'decode_frames', counted_decode)
    events = clip/'one.macroEvents.jsonl'
    events.write_text(json.dumps(dict(time=1, type=3, mouseX=-9, mouseY=1))+'\n', encoding='utf8')

    def snapshot(game):
        return [
            (start, recorder.digest(game/'videos/screen'/f'{eid}.mp4'),
             [{key: value for key, value in row.items() if key not in ('episode_id','frame_id')}
              for row in labels],
             pq.read_table(game/'frames/screen'/f'{eid}.parquet',
                           columns=['raw_image_sha256','decoded_image_sha256','psnr_db','mae']).to_pylist())
            for start, eid, labels in signals(game)
        ]

    direct = Path(import_lumine2(clip, tmp_path/'fresh', **options)['roots'][0])
    expected = snapshot(direct)
    expected_verification = len(checked)
    assert len(called) == len(expected) == 2
    assert old_signals[0][2][0]['action_json'] != expected[0][2][0]['action_json']
    called.clear()
    checked.clear()
    decodes.clear()
    warm = import_lumine2(clip, tmp_path/'warm', reuse_video_from=previous, **options)
    assert warm['video_reuse_hits'] == warm['video_verification_hits'] == 2
    assert not called and not checked and not decodes
    warm_game = Path(warm['roots'][0])
    assert snapshot(warm_game) == expected

    with monkeypatch.context() as patch:
        patch.setattr(lumine2, '_verification_id', lambda: 'different software')
        stale = import_lumine2(clip, tmp_path/'stale', reuse_video_from=previous, **options)
    assert stale['video_reuse_hits'] == 2 and stale['video_verification_hits'] == 0
    assert not called and len(checked) == expected_verification and len(decodes) == 2
    assert snapshot(Path(stale['roots'][0])) == expected

    # Corrupt only the old frame table. The MP4 remains independently reusable.
    frame_table = previous/'frames/screen'/f'{old_signals[0][1]}.parquet'
    with frame_table.open('ab') as stream:
        stream.write(b'corrupt')
    decodes.clear()
    repaired = import_lumine2(clip, tmp_path/'table-repair', reuse_video_from=previous, **options)
    assert repaired['video_reuse_hits'] == 2 and repaired['video_verification_hits'] == 1
    assert not called and len(decodes) == 1
    assert snapshot(Path(repaired['roots'][0])) == expected

    verify_video = lumine2._LumineSegment._verify_video
    def damaged_spool(segment, *args):
        with segment.rgb.open('r+b') as stream:
            first = stream.read(1)
            stream.seek(0)
            stream.write(bytes([first[0] ^ 1]))
        return verify_video(segment, *args)

    with monkeypatch.context() as patch:
        patch.setattr(lumine2._LumineSegment, '_verify_video', damaged_spool)
        with pytest.raises(ValueError, match='raw spool checksum mismatch'):
            import_lumine2(clip, tmp_path/'bad-spool', reuse_video_from=warm_game, **options)
    assert not list((tmp_path/'bad-spool').rglob('episodes/*.parquet'))

    # An older marker has no recipe key. A corrupt MP4 still has its original
    # key, but fails checksum verification before the normal encode fallback.
    old_id, corrupt_id = (entry[1] for entry in old_signals)
    old_marker = previous/'meta/episodes'/f'{old_id}.parquet'
    row, = pq.read_table(old_marker).to_pylist()
    row.pop('lumine2_video_key')
    recorder.write_table(old_marker, [row])
    bad_video = previous/'videos/screen'/f'{corrupt_id}.mp4'
    with bad_video.open('ab') as stream:
        stream.write(b'corrupt')
    fallback = import_lumine2(clip, tmp_path/'fallback', reuse_video_from=previous, **options)
    assert fallback['video_reuse_hits'] == 0 and len(called) == 2
    assert snapshot(Path(fallback['roots'][0])) == expected
    smaller = import_lumine2(clip, tmp_path/'smaller', max_long_side=640, reuse_video_from=direct, **options)
    assert smaller['video_reuse_hits'] == 0 and len(called) == 4
    with pytest.raises(ValueError, match='must be disjoint'):
        import_lumine2(clip, tmp_path/'indexed', reuse_video_from=previous, **options)


def test_importer_layer_stays_torch_and_qt_free():
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.lumine2;assert 'torch' not in sys.modules and not any(n.startswith('PyQt') for n in sys.modules)"
    run=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
