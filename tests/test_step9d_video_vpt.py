"""Video provenance/timing, portable own vision and offline IDM->causal BC route."""
import os,json,sys,subprocess,hashlib,runpy
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pyarrow.parquet as pq
import pytest
from legamer.dataset.video import encode_video,ffmpeg_path
from legamer.dataset.video_import import import_video_to_episodes,detect_scene_cuts
from legamer.dataset.replay import ReplayEnv,list_episodes


def video(tmp_path,*,width=64,height=64,count=20,cut=False,fps=20):
    raw=tmp_path/'source.rgb';path=tmp_path/'source.mp4'
    y,x=np.mgrid[:height,:width];frame=np.zeros((height,width,3),np.uint8)
    frame[...,0]=(x*100//width+40).astype(np.uint8);frame[...,1]=(y*80//height+60).astype(np.uint8)
    frame[height//4:height//2,width//4:width//2]=[200,170,80]
    with raw.open('wb') as f:
        for i in range(count):f.write((255-frame if cut and i>=count//2 else frame).tobytes())
    encode_video(raw,path,ffmpeg=ffmpeg_path(),width=width,height=height,fps=fps)
    return path


def imported(tmp_path,*,fps=20):
    path=video(tmp_path,fps=fps)
    out=tmp_path/'videos'
    result=import_video_to_episodes(path,out,game_name='demo.exe',fps=fps,min_segment_frames=2,cut_threshold=999)
    return out,result


def human(tmp_path):
    from legamer.dataset.recorder import EpisodeRecorder
    from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
    root=tmp_path/'human'/'example';env=SyntheticUIEnv();env.reset(101,'train','click')
    with EpisodeRecorder(root,env,max_frames=64) as rec:
        from dataclasses import replace
        from legamer.core.codec import Event
        for tick, dx in enumerate((0, 2, 0, -2, 0, 0, 2, 0, -2, 0)):
            rec.record_events((Event(tick*50, 'move', value=(dx, 0)),))
        def record_later(events):
            return rec.record_events(replace(event,time_ms=event.time_ms+500) for event in events)
        OracleRelativePolicy(overshoot_recovery=True).run(env,on_events=record_later)
        rec.finalize()
    return root.parent


def tiny_policy():
    from legamer.adapters.hnets import HNetBCPolicy
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base,_=setup();policy=HNetBCPolicy(base.lm,max_center_tokens=32)
    policy.training_capabilities=base.training_capabilities
    return policy


def test_torch_free_import_and_scene_partition():
    src=str(Path(__file__).resolve().parents[1]/'src')
    r=subprocess.run([sys.executable,'-I','-B','-c',"import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.video_import,legamer.adapters.vpt;assert 'torch' not in sys.modules;assert not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)",src],capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    a=np.zeros((8,8,3),np.uint8);b=np.full_like(a,255)
    assert detect_scene_cuts([a]*16+[b]*16)==[(0,16),(16,32)]
    assert detect_scene_cuts([a]*3+[b]*16)==[(3,19)] # never merge a short scene across a cut


def test_video_import_cut_geometry_timestamps_and_unlabeled(tmp_path):
    path=video(tmp_path,width=800,height=450,count=32,cut=True,fps=10);before=hashlib.sha256(path.read_bytes()).hexdigest()
    result=import_video_to_episodes(path,tmp_path/'out',game_name='../Game.exe',fps=10)
    root=Path(result['root']);assert root.name=='game' and root.parent==(tmp_path/'out').resolve()
    assert (result['width'],result['height'])==(768,432) and len(result['episodes'])==2
    for eid in result['episodes']:
        replay=ReplayEnv(root,eid);assert replay.validate()['frame_count']==16
        assert replay.source_kind=='video_import' and replay.frames[1]['available_ns']==100_000_000
        obs=next(replay.observations());assert (obs.width,obs.height)==(768,432)
        rows=pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist()
        assert len(rows)==31 and all(not r['loss_mask'] and r['action_json'] is None for r in rows)
        by_id={r['frame_id']:r for r in replay.frames}
        assert all(by_id[r['frame_id']]['available_ns']<=r['decision_ns'] for r in rows)
    assert before==hashlib.sha256(path.read_bytes()).hexdigest()
    assert not list((root/'.pending').glob('*'))
    from legamer.adapters.vpt import pseudo_label_dataset
    from legamer.core.action import ActionStep, decode_label, encode_label
    class ConstantDown:
        def predict_step(self,frames,**kwargs):
            assert np.abs(frames[0].astype(float)-frames[-1].astype(float)).mean()<32 # never cross scene cuts
            return ActionStep('label',0,commands=(1,)+(0,)*111),1.
    pseudo_label_dataset(ConstantDown(),tmp_path/'out',tmp_path/'derived')
    derived=tmp_path/'derived'/'game';eid=list_episodes(derived)[0];labels=pq.read_table(derived/'signals'/f'{eid}.parquet').to_pylist()
    assert labels[2]['loss_mask'] and labels[2]['label_available_ns']==200_000_000
    assert not labels[3]['held_before'][0] # 150ms cannot see a 200ms future witness
    assert labels[4]['held_before'][0]


def test_scene_preview_caches_scores_and_matches_import_and_cli(tmp_path, monkeypatch):
    from contextlib import closing
    import os
    import sqlite3
    from legamer.dataset import video_import
    from legamer.tools import stt_model_hash

    path = video(tmp_path, count=34, cut=True)
    with path.open('ab') as stream:
        stream.write((9).to_bytes(4,'big')+b'freea')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'app'))
    uses_cache = stt_model_hash._on_local_ntfs(path.resolve())
    direct = stt_model_hash.file_sha256
    source_reads = []

    def trace_source_reads(file):
        if file == path.resolve():
            source_reads.append(file)
        return direct(file)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', trace_source_reads)
    cache = tmp_path/'scene.sqlite'
    cuts = (32., 999.)
    settings = dict(fps=20, min_segment_frames=5, max_segment_frames=7)
    cold = video_import.preview_video_cuts(path, cut_thresholds=cuts, scene_cache=cache, **settings)
    assert not cold['cache_hit'] and cold['source_frames'] == 34
    assert not list(tmp_path.rglob('meta/episodes'))
    assert cold['previews'][0]['scene_cut_frames'] == [17]
    assert cold['previews'][0]['segments'] == [[0,7],[7,14],[17,24],[24,31]]
    assert cold['previews'][0]['dropped_frames'] == 6

    from importlib.util import module_from_spec, spec_from_file_location

    original_popen = subprocess.Popen
    decodes = []

    def track_decode(args, *rest, **kwargs):
        if '-vf' in args and 'rawvideo' in args:
            decodes.append(args)
        return original_popen(args, *rest, **kwargs)

    def load_variant(name, content):
        file = tmp_path/f'{name}.py'
        file.write_text(content, encoding='utf-8')
        spec = spec_from_file_location(f'legamer.dataset.{name}', file)
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        return module

    code = Path(video_import.__file__).read_text(encoding='utf-8')
    neutral = code.replace('Decode incrementally, spool each scene on disk',
                           'Decode incrementally, write each scene to disk', 1)
    changed = code.replace('delta.astype(np.float32).mean()', 'np.float32(0)', 1)
    assert code != neutral and code != changed
    import_revision = load_variant('scene_import_revision', neutral)
    score_revision = load_variant('scene_score_revision', changed)
    with monkeypatch.context() as p:
        p.setattr(subprocess, 'Popen', track_decode)
        warm = video_import.preview_video_cuts(path, cut_thresholds=cuts, scene_cache=cache, **settings)
        assert warm == cold | {'cache_hit': True}
        changed_budget = video_import.preview_video_cuts(path, cut_thresholds=(32.,), scene_cache=cache, fps=20)
        assert changed_budget['cache_hit'] and changed_budget['previews'][0]['segments'] == [[0,17],[17,34]]
        assert import_revision.preview_video_cuts(path, cut_thresholds=cuts, scene_cache=cache,
                                                  **settings) == warm
        assert not decodes
        recomputed = score_revision.preview_video_cuts(path, cut_thresholds=cuts, scene_cache=cache,
                                                       **settings)
        assert not recomputed['cache_hit'] and len(decodes) == 1
        assert recomputed['previews'][0]['scene_cut_frames'] == []
        assert video_import.preview_video_cuts(path, cut_thresholds=cuts, scene_cache=cache, **settings) == warm
        assert len(decodes) == 1

    for threshold, expected in zip(cuts, cold['previews'], strict=True):
        imported = import_video_to_episodes(path, tmp_path/f'out-{threshold}', game_name='demo',
                                            cut_threshold=threshold, **settings)
        folder = Path(imported['root'])
        observed = []
        for eid in imported['episodes']:
            marker, = pq.read_table(folder/'meta/episodes'/f'{eid}.parquet').to_pylist()
            start = json.loads(marker['video_import_json'])['source_start_frame']
            observed.append([start,start+marker['frame_count']])
        assert observed == expected['segments']
        assert imported['dropped_frames'] == expected['dropped_frames']

    if uses_cache:
        assert source_reads == [path.resolve()]
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute('UPDATE scene_scores SET payload=?', (b'corrupt',))
    assert video_import.preview_video_cuts(path, cut_thresholds=cuts, scene_cache=cache, **settings) == cold
    changed_fps = video_import.preview_video_cuts(path, fps=10, scene_cache=cache)
    assert not changed_fps['cache_hit'] and changed_fps['source_frames'] == 17
    source_reads.clear()
    before = path.stat()
    with path.open('r+b') as stream:
        stream.seek(-1, os.SEEK_END)
        stream.write(b'b')
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert video_import.preview_video_cuts(path, cut_thresholds=cuts, scene_cache=cache, **settings) == cold
    if uses_cache:
        assert source_reads == [path.resolve()]

    cli = Path(__file__).resolve().parents[1]/'scripts'/'import_video.py'
    result = subprocess.run([sys.executable,'-I','-B',str(cli),'--video',str(path),
                             '--fps','20','--preview-cuts','--cut-threshold','32','--cut-threshold','999',
                             '--min-segment-frames','5','--max-segment-frames','7','--scene-cache',str(cache)],
                            capture_output=True,text=True,check=True,timeout=45)
    assert json.loads(result.stdout) == cold | {'cache_hit': True}


def test_import_reuses_preview_scores_and_rejects_damage(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    from legamer.dataset import video_import

    source = video(tmp_path, width=96, height=54, count=34, cut=True)
    cache = tmp_path/'scores.sqlite'
    settings = dict(fps=20, min_segment_frames=5, max_segment_frames=7)
    thresholds = (32., 999.)
    expected_preview = video_import.preview_video_cuts(source, cut_thresholds=thresholds, scene_cache=cache, **settings)
    expected_ranges = expected_preview['previews'][0]['segments']
    import_cache = tmp_path/'import-scores.sqlite'
    plain = import_video_to_episodes(source, tmp_path/'plain', game_name='demo', scene_cache=import_cache, **settings)
    with monkeypatch.context() as patch:
        def no_process(*args, **kwargs):
            pytest.fail('preview started a process after a successful import')

        patch.setattr(video_import.subprocess, 'Popen', no_process)
        from_import = video_import.preview_video_cuts(source, cut_thresholds=thresholds, scene_cache=import_cache, **settings)
    assert from_import == expected_preview | {'cache_hit': True}
    original = video_import._is_scene_cut
    calls = []
    probes = []
    run = video_import.subprocess.run

    def trace_probe(args, *rest, **kwargs):
        if 'stream=width,height' in args:
            probes.append(args)
        return run(args, *rest, **kwargs)

    def score(*args):
        calls.append(1)
        return original(*args)

    monkeypatch.setattr(video_import, '_is_scene_cut', score)
    monkeypatch.setattr(video_import.subprocess, 'run', trace_probe)
    warm = import_video_to_episodes(source, tmp_path/'warm', game_name='demo', scene_cache=cache, **settings)
    assert not calls and not probes
    assert (warm['width'], warm['height']) == (plain['width'], plain['height']) == (96, 54)
    with closing(sqlite3.connect(cache)) as db, db:
        key, payload, checksum = db.execute('SELECT key, payload, sha FROM scene_scores').fetchone()
        db.execute('INSERT INTO scene_scores VALUES (?,?,?)', ('copied-key', payload, checksum))
    reader = video_import.SceneScoreCache(cache, source)
    assert reader.read(key, max_long_side=768)[:2] == (96, 54)
    assert reader.read('copied-key', max_long_side=768) is None
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("UPDATE scene_scores SET payload=x'00' WHERE key=?", (key,))
    damaged = import_video_to_episodes(source, tmp_path/'damaged', game_name='demo', scene_cache=cache, **settings)
    assert damaged['source_frames'] == plain['source_frames'] == 34
    assert len(probes) == 1
    assert reader.read(key, max_long_side=768)[2].tobytes() == payload[8:]

    def contents(result):
        root = Path(result['root'])
        records = []
        for eid in result['episodes']:
            replay = ReplayEnv(root, eid)
            assert replay.validate()['frame_count'] == len(replay.frames)
            marker = pq.read_table(root/'meta/episodes'/f'{eid}.parquet').to_pylist()[0]
            start = json.loads(marker['video_import_json'])['source_start_frame']
            frames = tuple(obs.image.tobytes() for obs in replay.observations())
            signals = pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist()
            for row in signals:
                row.pop('episode_id', None)
                row['frame_id'] = row['frame_id'].removeprefix(f'{eid}:')
            records.append(([start, start + len(frames)], frames, signals))
        return records

    expected = contents(plain)
    assert [record[0] for record in expected] == expected_ranges
    assert contents(warm) == contents(damaged) == expected
    assert warm['dropped_frames'] == damaged['dropped_frames'] == plain['dropped_frames']

    video_import.preview_video_cuts(source, scene_cache=cache, **settings)
    cli = Path(__file__).resolve().parents[1]/'scripts'/'import_video.py'
    result = subprocess.run([sys.executable, '-I', '-B', str(cli), '--video', str(source),
                             '--output-dir', str(tmp_path/'cli'), '--game', 'demo', '--fps', '20',
                             '--min-segment-frames', '5', '--max-segment-frames', '7', '--scene-cache', str(cache)],
                            capture_output=True, text=True, check=True, timeout=60)
    assert contents(json.loads(result.stdout)) == expected


def test_video_tool_digest_reused_and_rechecks_same_size_rewrite(tmp_path, monkeypatch):
    import os
    from legamer.dataset import video_import, video_digests
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent tool digests require fixed Windows NTFS')
    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    tool = tmp_path/'ffprobe.exe'
    tool.write_bytes(b'original')
    direct = stt_model_hash.file_sha256
    reads = []

    def traced(path):
        reads.append(path)
        return direct(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', traced)
    expected = direct(tool)
    assert video_import._tool_digest(tool) == expected
    video_digests._tool_digest_for_revision.cache_clear()
    assert video_import._tool_digest(tool) == expected and reads == [tool.resolve()]

    before = tool.stat()
    tool.write_bytes(b'modified')
    os.utime(tool, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = tool.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert video_import._tool_digest(tool) == direct(tool) != expected
    assert reads == [tool.resolve()]*2


def test_repeat_mp4_import_reuses_complete_episodes_and_rejects_damage(tmp_path, monkeypatch):
    import os
    from contextlib import closing, nullcontext
    import sqlite3
    from legamer.dataset import episode_catalog, video_digests, video_import
    from legamer.tools import stt_model_hash

    monkeypatch.setenv('LOCALAPPDATA', str(tmp_path/'profile'))
    monkeypatch.setattr(video_digests, '_MIN_CACHED_OUTPUT_BYTES', 0)
    reads = []
    direct_hash = stt_model_hash.file_sha256

    def track_hash(path):
        reads.append(path)
        return direct_hash(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', track_hash)

    source = video(tmp_path, count=64, cut=True)
    output = tmp_path/'out'
    options = dict(game_name='repeat', fps=20, min_segment_frames=4)
    cold = import_video_to_episodes(source, output, **options)
    root = Path(cold['root'])
    assert len(cold['episodes']) == 2

    def unexpected(*args, **kwargs):
        pytest.fail('a completed import must not open the probe/decoder/encoder')

    with monkeypatch.context() as p:
        p.setattr(video_import, '_decoded_video', unexpected)
        p.setattr(video_import._VideoSegment, 'finalize', unexpected)
        parse = episode_catalog.read_episode_marker
        calls = []

        def track_parse(path, **kwargs):
            calls.append(path.stem)
            return parse(path, **kwargs)

        p.setattr(episode_catalog, 'read_episode_marker', track_parse)
        assert import_video_to_episodes(source, output, **options) == cold
        assert calls == cold['episodes']
        calls.clear()
        assert import_video_to_episodes(source, output, **options) == cold and not calls
        catalogue_path = root/'meta/.episode-catalog.sqlite3'
        with closing(sqlite3.connect(catalogue_path)) as db, db:
            db.execute("UPDATE markers_v1 SET payload=x'00' WHERE episode=?", (cold['episodes'][0],))
        assert import_video_to_episodes(source, output, **options) == cold
        assert calls == [cold['episodes'][0]]
        calls.clear()
        with monkeypatch.context() as no_catalogue:
            no_catalogue.setattr(video_import, 'episode_catalog',
                                 lambda root: nullcontext(episode_catalog.EpisodeCatalog(None)))
            assert import_video_to_episodes(source, output, **options) == cold
            assert calls == cold['episodes']
        calls.clear()
        marker_file = root/'meta/episodes'/f"{cold['episodes'][0]}.parquet"
        original_marker = marker_file.read_bytes()
        marker_stamp = marker_file.stat()
        marker_file.write_bytes(bytes([original_marker[0] ^ 1]) + original_marker[1:])
        os.utime(marker_file, ns=(marker_stamp.st_atime_ns, marker_stamp.st_mtime_ns))
        assert (marker_file.stat().st_size, marker_file.stat().st_mtime_ns) == (marker_stamp.st_size, marker_stamp.st_mtime_ns)
        with pytest.raises(ValueError, match='missing or changed outputs'):
            import_video_to_episodes(source, output, **options)
        assert not calls
        marker_file.write_bytes(original_marker)
        assert list_episodes(root) == sorted(cold['episodes'])
        eid = cold['episodes'][0]
        asset = root/'videos'/'screen'/f'{eid}.mp4'
        original = asset.read_bytes()
        reads.clear()
        assert import_video_to_episodes(source, output, **options) == cold
        if stt_model_hash._on_local_ntfs(asset):
            assert asset.resolve() not in reads

        before = asset.stat()
        with asset.open('r+b') as stream:
            stream.write(bytes([original[0] ^ 1]))
        os.utime(asset, ns=(before.st_atime_ns, before.st_mtime_ns))
        assert (asset.stat().st_size, asset.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
        with pytest.raises(ValueError, match='missing or changed outputs'):
            import_video_to_episodes(source, output, **options)
        assert asset.resolve() in reads

        asset.write_bytes(original + b'damaged')
        with pytest.raises(ValueError, match='missing or changed outputs'):
            import_video_to_episodes(source, output, **options)
        asset.write_bytes(original)
        signals = root/'signals'/f'{eid}.parquet'
        signals.unlink()
        with pytest.raises(ValueError, match='missing or changed outputs'):
            import_video_to_episodes(source, output, **options)
        assert list_episodes(root) == sorted(cold['episodes'])

    revised = import_video_to_episodes(source, output, cut_threshold=999., **options)
    assert len(revised['episodes']) == 1 and revised['episodes'] != cold['episodes']
    other_folder = tmp_path/'other'
    other_folder.mkdir()
    other = video(other_folder,count=96,cut=True)
    source.write_bytes(other.read_bytes())
    changed = import_video_to_episodes(source, output, **options)
    assert changed['source_frames'] == 96 and changed['episodes'] != cold['episodes']


def test_changed_cuts_reuse_only_matching_mp4s_and_keep_new_labels(tmp_path, monkeypatch):
    from legamer.dataset import recorder, video_import

    raw, source = tmp_path/'gray.rgb', tmp_path/'gray.mp4'
    with raw.open('wb') as stream:
        for level in (0, 150, 210, 30):
            stream.write(bytes([level]) * (18 * 64 * 64 * 3))
    encode_video(raw, source, ffmpeg=ffmpeg_path(), width=64, height=64, fps=20)
    options = dict(game_name='cuts', fps=20, min_segment_frames=6, scene_cache=tmp_path/'cuts.sqlite3')
    prime = import_video_to_episodes(source, tmp_path/'prior', cut_threshold=32, **options)
    prior = Path(prime['root'])
    direct = import_video_to_episodes(source, tmp_path/'direct', cut_threshold=85, **options)

    def assets(report):
        output = Path(report['root'])
        results = {}
        for episode in report['episodes']:
            replay = ReplayEnv(output, episode)
            start = json.loads(replay.marker['video_import_json'])['source_start_frame']
            frames = [(row['capture_ns'], row['available_ns'], row['raw_image_sha256'],
                       row['decoded_image_sha256'], row['psnr_db'], row['mae']) for row in replay.frames]
            signals = pq.read_table(output/'signals'/f'{episode}.parquet',
                                    columns=['tick_index', 'decision_ns', 'loss_mask', 'action_json']).to_pylist()
            results[start] = (hashlib.sha256((output/'videos/screen'/f'{episode}.mp4').read_bytes()).hexdigest(),
                              frames, signals)
        return results

    expected = assets(direct)
    assert list(assets(prime)) == [0, 18, 36, 54]
    assert list(expected) == [0, 18, 54]
    encodes, decodes, quality = [], [], []
    stock_encode = recorder.encode_video
    stock_decode = recorder.decode_frames
    stock_quality = recorder.verify_quality
    source_reads = []
    stock_source = video_import._decoded_video

    def track_source(*args, **kwargs):
        source_reads.append(kwargs.get('ranges'))
        yield from stock_source(*args, **kwargs)

    # Freeze the real recipe before wrapping its decoder to count RGB reads.
    real_score_key = video_import._scene_score_key
    exe = Path(ffmpeg_path()).resolve()
    source_tools = (exe, exe.with_name('ffprobe'+exe.suffix))
    recipe = real_score_key(video_import._source_digest(source), 768, 20,
                            [video_import._tool_digest(tool) for tool in source_tools])
    monkeypatch.setattr(video_import, '_scene_score_key', lambda *_: recipe)
    monkeypatch.setattr(video_import, '_decoded_video', track_source)

    def count(*args, **kwargs):
        encodes.append(1)
        return stock_encode(*args, **kwargs)

    def decode(*args, **kwargs):
        decodes.append(1)
        return stock_decode(*args, **kwargs)

    def check(*args, **kwargs):
        quality.append(1)
        return stock_quality(*args, **kwargs)

    monkeypatch.setattr(recorder, 'encode_video', count)
    monkeypatch.setattr(recorder, 'decode_frames', decode)
    monkeypatch.setattr(recorder, 'verify_quality', check)
    cached = import_video_to_episodes(source, tmp_path/'cached', cut_threshold=85,
                                      reuse_video_from=prior, **options)
    assert cached['video_reuse_hits'] == cached['video_verification_hits'] == 2
    assert len(encodes) == len(decodes) == 1 and len(quality) == 36 and assets(cached) == expected
    assert source_reads == [[[18, 54]]]

    source_reads.clear()
    all_hits = import_video_to_episodes(source, tmp_path/'all-hits', cut_threshold=31,
                                        reuse_video_from=prior, **options)
    assert not source_reads and all_hits['video_verification_hits'] == 4
    assert assets(all_hits) == assets(prime)

    decodes.clear()
    with monkeypatch.context() as patch:
        patch.setattr(video_import, '_verification_id', lambda: 'stale recipe')
        stale = import_video_to_episodes(source, tmp_path/'stale', cut_threshold=85,
                                         reuse_video_from=prior, **options)
    assert stale['video_reuse_hits'] == 2 and stale['video_verification_hits'] == 0
    assert len(decodes) == 3 and assets(stale) == expected

    frame_table = prior/'frames/screen'/f"{prime['episodes'][0]}.parquet"
    with frame_table.open('ab') as stream:
        stream.write(b'damaged table')
    decodes.clear()
    repaired = import_video_to_episodes(source, tmp_path/'table-repair', cut_threshold=85,
                                       reuse_video_from=prior, **options)
    assert repaired['video_reuse_hits'] == 2 and repaired['video_verification_hits'] == 1
    assert len(decodes) == 2 and assets(repaired) == expected

    damaged = prior/'videos/screen'/f"{prime['episodes'][0]}.mp4"
    with damaged.open('ab') as stream:
        stream.write(b'damaged')
    encodes.clear()
    recovered = import_video_to_episodes(source, tmp_path/'recovered', cut_threshold=85,
                                         reuse_video_from=prior, **options)
    assert recovered['video_reuse_hits'] == 1 and len(encodes) == 2 and assets(recovered) == expected
    with pytest.raises(ValueError, match='a separate game directory'):
        import_video_to_episodes(source, tmp_path/'prior', cut_threshold=85,
                                 reuse_video_from=prior, **options)

    cli = Path(__file__).resolve().parents[1]/'scripts/import_video.py'
    run = subprocess.run(
        [sys.executable, '-I', '-B', str(cli), '--video', str(source), '--game', 'cuts',
         '--output-dir', str(tmp_path/'cli'), '--fps', '20', '--min-segment-frames', '6',
         '--cut-threshold', '85', '--reuse-video-from', str(prior)],
        capture_output=True, text=True, check=True, timeout=45,
    )
    report = json.loads(run.stdout)
    assert report['video_reuse_hits'] == report['video_verification_hits'] == 1
    assert assets(report) == expected


def test_filtered_import_rgb_keeps_vfr_sampling_positions(tmp_path):
    from contextlib import closing
    from legamer.dataset.video_import import _decoded_video

    raw, source = tmp_path/'vfr.rgb', tmp_path/'vfr.mp4'
    frames = np.random.default_rng(17).integers(0, 256, (6, 32, 64, 3), dtype=np.uint8)
    raw.write_bytes(frames.tobytes())
    times = [0, 54_000_000, 159_000_000, 271_000_000, 499_000_000, 620_000_000]
    exe = ffmpeg_path()
    encode_video(raw, source, ffmpeg=exe, width=64, height=32, fps=20,
                 video_profile='lossless_rgb', timestamps_ns=times)
    with closing(_decoded_video(source, exe, 48, 24, 20)) as stream:
        full = list(stream)
    assert len(full) >= 9
    with closing(_decoded_video(source, exe, 48, 24, 20, ranges=((2, 4), (7, 9)))) as stream:
        selected = list(stream)
    for cached, original in zip(selected, [*full[2:4], *full[7:9]], strict=True):
        np.testing.assert_array_equal(cached, original)


def test_shared_optimizer_step_keeps_cpu_nonfinite_policies():
    import torch
    from legamer.adapters.optimizer_step import optimizer_step

    model=torch.nn.Linear(1,1,bias=False)
    weight=model.weight
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    before=weight.detach().clone()
    with pytest.raises(ValueError,match='nonfinite training loss'):
        optimizer_step(model,optimizer,None,weight.sum()*float('nan'),1.)
    assert weight.grad is None
    with pytest.raises(ValueError,match='nonfinite training gradient'):
        optimizer_step(model,optimizer,None,(weight-before).sqrt().sum(),1.)
    assert torch.equal(weight,before)

    optimizer.zero_grad(set_to_none=True)
    result=optimizer_step(model,optimizer,None,(weight-before).sqrt().sum(),1.,check_finite=False)
    assert result['skipped']==0 and np.isinf(result['grad_norm'])


@pytest.mark.parametrize('check_finite',[False,True])
def test_shared_optimizer_step_unscales_clips_and_skips(check_finite):
    import torch
    from legamer.adapters.optimizer_step import optimizer_step

    model=torch.nn.Linear(1,1,bias=False)
    weight=model.weight
    optimizer=torch.optim.SGD(model.parameters(),lr=.1)
    scaler=torch.amp.GradScaler('cpu',init_scale=32)
    before=weight.detach().clone()
    result=optimizer_step(model,optimizer,scaler,2*weight.sum(),1.,check_finite=check_finite)
    assert result['skipped']==0 and result['grad_norm']==pytest.approx(2.)
    torch.testing.assert_close(weight,before-.1)

    optimizer.zero_grad(set_to_none=True)
    before=weight.detach().clone()
    result=optimizer_step(model,optimizer,scaler,(weight-before).sqrt().sum(),1.,check_finite=check_finite)
    assert result['skipped']==1 and scaler.get_scale()==16
    assert torch.equal(weight,before)


def test_pretrain_checkpoint_policy_idm_and_shape_guard(tmp_path,monkeypatch):
    import torch
    from legamer.adapters.vpt import VisionPretrainer,load_vision_checkpoint,save_vision_checkpoint,HiTInverseDynamicsModel,export_policy_vision_checkpoint
    torch.set_num_threads(1);torch.manual_seed(11);root,result=imported(tmp_path)
    seen_markers = []
    read_table = pq.read_table

    def count_markers(path, *args, **kwargs):
        table = read_table(path, *args, **kwargs)
        if {'episode_id', 'assets_json', 'finalized'} <= set(table.column_names):
            seen_markers.extend(table['episode_id'].to_pylist())
        return table

    with monkeypatch.context() as patch:
        patch.setattr(pq, 'read_table', count_markers)
        trainer=VisionPretrainer(root,dim=64,batch_size=2,lr=1e-3)
    assert seen_markers == sorted(result['episodes'])
    replay=ReplayEnv(result['root'],result['episodes'][0]);image=next(replay.observations()).image
    x=torch.tensor(image.copy(),dtype=torch.float32)[None]/255
    with torch.no_grad():before=float(trainer.vision.reconstruction_loss(x,weight=1.)['loss'])
    history=[trainer.train_step() for _ in range(10)]
    with torch.no_grad():after=float(trainer.vision.reconstruction_loss(x,weight=1.)['loss'])
    assert after<before,(before,after)
    assert all(np.isfinite(r['loss']) and not r['skipped'] for r in history)
    ckpt=trainer.save_checkpoint(tmp_path/'vision.pt',metadata={'own_from_scratch':True});trainer.close()
    idm=HiTInverseDynamicsModel(64,vision_checkpoint=ckpt);policy=tiny_policy();load_vision_checkpoint(policy.vision,ckpt)
    for k,v in trainer.vision.state_dict().items():
        assert torch.equal(v,idm.vision.state_dict()[k]) and torch.equal(v,policy.vision.state_dict()[k])
    old_policy=tmp_path/'trained-policy.pt';torch.save(policy.learned_state_dict(),old_policy)
    exported=export_policy_vision_checkpoint(old_policy,tmp_path/'exported-eye.pt',dim=64)
    resumed=VisionPretrainer(root,dim=64,batch_size=1,resume_policy_vision=old_policy)
    assert all(torch.equal(v,resumed.vision.state_dict()[k]) for k,v in trainer.vision.state_dict().items());resumed.close()
    assert torch.load(exported,weights_only=True)['format']=='legamer-vision-v1'
    wrong=HiTInverseDynamicsModel(32);saved={k:v.clone() for k,v in wrong.vision.state_dict().items()}
    with pytest.raises(ValueError,match='dim'):load_vision_checkpoint(wrong.vision,ckpt)
    assert all(torch.equal(v,wrong.vision.state_dict()[k]) for k,v in saved.items())
    protected=tmp_path/'original-lm.pt';torch.save({'model':{'example':torch.ones(2)}},protected);digest=hashlib.sha256(protected.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='overwrite'):save_vision_checkpoint(idm.vision,protected,dim=64)
    assert digest==hashlib.sha256(protected.read_bytes()).hexdigest()


def test_policy_vision_extraction_accepts_mapped_legacy_and_stream_inputs(tmp_path):
    from io import BytesIO
    import torch
    from legamer.adapters.vpt import load_policy_vision

    expected = torch.nn.Linear(5, 3)
    weights = {f'vision.{key}': value for key, value in expected.state_dict().items()}
    weights['lm.other'] = torch.ones(16)
    modern = tmp_path / 'modern.pt'
    legacy = tmp_path / 'legacy.pt'
    torch.save(weights, modern)
    torch.save(weights, legacy, _use_new_zipfile_serialization=False)
    for source in (modern, legacy, BytesIO(modern.read_bytes())):
        target = torch.nn.Linear(5, 3)
        assert load_policy_vision(target, source) is target
        assert all(torch.equal(value, target.state_dict()[key]) for key, value in expected.state_dict().items())
    with pytest.raises(ValueError, match='policy vision keys/dimension mismatch'):
        load_policy_vision(torch.nn.Linear(6, 3), modern)


def test_idm_frozen_training_pseudo_provenance_and_mixed_bc(tmp_path, monkeypatch):
    import torch
    from legamer.adapters.vpt import VisionPretrainer,IDMTrainer,pseudo_label_dataset,load_idm_checkpoint
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.core.action import ActionStep, decode_label, encode_label
    torch.set_num_threads(1);torch.manual_seed(23)
    source,result=imported(tmp_path,fps=10);pre=VisionPretrainer(source,dim=64,batch_size=1)
    pre.train_step();eye=pre.save_checkpoint(tmp_path/'eye.pt');pre.close()
    from legamer.adapters import vpt

    monkeypatch.setattr(vpt, '_IDM_TRIPLET_CACHE_MIN_FRAMES', 0)
    trainer=IDMTrainer(human(tmp_path),dim=64,vision_checkpoint=eye,freeze_vision=True,keep_idle_ratio=1.)
    frozen={k:v.clone() for k,v in trainer.model.vision.state_dict().items()}
    rows=[trainer.train_step() for _ in range(4)];assert all(np.isfinite(r['loss']) for r in rows)
    assert trainer.model.command_support.tolist()==[True]+[False]*111
    assert not any(p.grad is not None for p in trainer.model.vision.parameters())
    assert all(torch.equal(v,trainer.model.vision.state_dict()[k]) for k,v in frozen.items())
    saved=trainer.save_checkpoint(tmp_path/'idm.pt');idm=load_idm_checkpoint(saved)
    unfrozen=IDMTrainer(tmp_path/'human',dim=64,vision_checkpoint=eye,freeze_vision=False,keep_idle_ratio=1.)
    assert np.isfinite(unfrozen.train_step()['loss'])
    assert any(p.grad is not None and p.grad.abs().sum()>0 for p in unfrozen.model.vision.parameters())
    # A human takeover can occur inside a committed episode; offline future
    # pixels must not attribute another controller's action to the current label.
    from legamer.dataset.recorder import digest,write_table
    hroot=tmp_path/'human'/'example';heid=list_episodes(hroot)[0];sig=hroot/'signals'/f'{heid}.parquet'
    records=pq.read_table(sig).to_pylist();boundary=records[-1]['decision_ns']
    first_action, label = decode_label(records[0]['action_json'])
    records[0]['action_json'] = encode_label(ActionStep(first_action.step_id, first_action.offset_ms),
                                          motion=label.motion, observed_label_mask=label.observed_label_mask)
    for tick, row in enumerate(records):
        row['input_epoch'] = 0 if row['decision_ns'] < boundary else 1
        row['control_source'] = 'policy' if tick == len(records)//2 else 'demo'
    write_table(sig,records);marker_path=hroot/'meta/episodes'/f'{heid}.parquet';marker=pq.read_table(marker_path).to_pylist()[0]
    assets=json.loads(marker['assets_json']);assets[f'signals/{heid}.parquet']=digest(sig);marker['assets_json']=json.dumps(assets);write_table(marker_path,[marker])
    from legamer.dataset.mixed import filter_idle_ticks
    seed, idle_ratio = 23, .5
    bounded=IDMTrainer(tmp_path/'human',dim=64,vision_checkpoint=eye,freeze_vision=True,keep_idle_ratio=idle_ratio,seed=seed)
    assert len(bounded.refs)<len(trainer.refs)
    for game,eid,i,_,_ in bounded.refs:
        frame_rows=bounded.datasets[game].episodes[eid]['replay'].frames
        assert not (frame_rows[i-1]['available_ns']<boundary<=frame_rows[i+1]['available_ns'])

    # Compare the complete candidate order with the former per-triplet scan.
    replay = bounded.datasets['example'].episodes[heid]['replay']
    frame_times = [row['available_ns'] for row in replay.frames]
    label_times = [row['decision_ns'] for row in records]
    expected = []
    rng = np.random.default_rng(seed)
    selected = filter_idle_ticks(records, keep_idle_ratio=idle_ratio, rng=rng)
    assert selected.idle_total > 0 and selected.idle_kept < selected.idle_total
    for tick in selected.kept_indices:
        row = records[tick]
        index = int(np.searchsorted(frame_times, row['decision_ns'], side='right') - 1)
        if not 0 < index < len(frame_times) - 1:
            continue
        lo = max(0, int(np.searchsorted(label_times, frame_times[index - 1], side='right') - 1))
        hi = int(np.searchsorted(label_times, frame_times[index + 1], side='right'))
        binding = row['input_epoch'], row['control_source']
        if any((candidate['input_epoch'], candidate['control_source']) != binding for candidate in records[lo:hi]):
            continue
        action, label = decode_label(row['action_json'])
        if action.text is None and action.kind == 'STATE':
            expected.append(('example', heid, index, action, tuple(row.get('supported', (True,) + (False,)*111))))
    assert bounded.refs == expected
    assert bounded.rng.bit_generator.state == rng.bit_generator.state

    def unexpected_compilation(*args):
        pytest.fail('warm IDM triplet cache recomputed eligibility')

    with monkeypatch.context() as guard:
        guard.setattr(vpt, '_compile_idm_triplets', unexpected_compilation)
        warm = IDMTrainer(tmp_path/'human', dim=64, vision_checkpoint=eye,
                          keep_idle_ratio=idle_ratio, seed=seed)
    assert warm.refs == expected
    assert warm.rng.bit_generator.state == rng.bit_generator.state
    assert torch.equal(warm.model.command_support, bounded.model.command_support)
    cached_mask = hroot/'.idm-triplet-cache'/f'{heid}.arrow'
    cached_mask.write_bytes(b'damaged')
    repaired = IDMTrainer(tmp_path/'human', dim=64, vision_checkpoint=eye,
                          keep_idle_ratio=idle_ratio, seed=seed)
    assert repaired.refs == expected
    before={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()}
    with pytest.raises(ValueError,match='separate'):pseudo_label_dataset(idm,source,source)
    out=tmp_path/'pseudo';stats=pseudo_label_dataset(idm,source,out,min_confidence=0.)
    assert sum(x['accepted'] for x in stats)>0
    model_pin = idm.prediction_cache_identity()
    assert len(model_pin) == 64
    for game in out.iterdir():
        for eid in list_episodes(game):
            replay=ReplayEnv(game,eid);assert replay.validate()['frames_valid']
            assert json.loads(replay.marker['pseudo_json'])['model_sha256'] == model_pin
            labels=pq.read_table(game/'signals'/f'{eid}.parquet').to_pylist()
            assert not labels[0]['loss_mask'] and not labels[-1]['loss_mask']
            for row in labels:
                assert row['labeler_version']=='idm-action'
                assert row['supported']==[True]+[False]*111 # unknown keys never become expert KEEP
                if row['loss_mask']:
                    step, label = decode_label(row['action_json']);assert isinstance(step, ActionStep)
                    assert row['label_available_ns']>row['decision_ns'] and row['confidence']>=0
                else:assert row['action_json'] is None
    after={str(p.relative_to(source)):hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob('*') if p.is_file()};assert before==after
    no_labels=pseudo_label_dataset(idm,source,tmp_path/'rejected',min_confidence=1.);assert sum(x['accepted'] for x in no_labels)==0
    policy=tiny_policy();mix=MixedGameTrainer(policy,out,keep_idle_ratio=1.,drop_prob=0.,recon_weight=.1)
    assert set(mix.label_provenance['idm_pseudo_labels']) == {model_pin}
    step=mix.train_step();assert np.isfinite(step['loss']) and step['recon_loss']>0
    # Future witness pixels are only labels. Every causal policy image remains <= decision.
    _,sample=mix._next_sample();assert all(t<=sample['decision_ns'] for t in sample['frame_available_ns'] if t is not None)
    both=MixedGameTrainer(policy,{'recorded':tmp_path/'human'/'example','pseudo':out/'demo'},keep_idle_ratio=1.,drop_prob=0.,recon_weight=.1)
    assert set(both.mixed.game_names)=={'recorded','pseudo'}
    assert np.isfinite(both.train_step()['loss'])


def test_idm_shares_frame_budget_without_aliasing_same_episode_ids(tmp_path):
    from contextlib import closing
    from legamer.adapters.vpt import IDMTrainer
    from legamer.dataset.recorder import EpisodeRecorder
    from legamer.envs.synthetic_ui import SyntheticUIEnv, OracleRelativePolicy

    games = {}
    for game, seed in (('first', 101), ('second', 102)):
        root = games[game] = tmp_path / game
        env = SyntheticUIEnv()
        env.reset(seed, 'train', 'click')
        with EpisodeRecorder(root, env, max_frames=64, episode_id='same') as rec:
            OracleRelativePolicy(overshoot_recovery=True).run(env, on_events=rec.record_events)
            rec.finalize()

    budget = 8 * 1024 * 1024
    trainer = IDMTrainer(games, dim=64, keep_idle_ratio=1., cache_bytes=budget)
    first, second = trainer.datasets.values()
    assert first.cache is second.cache
    assert first.cache.budget == budget
    frame_id = first.episodes['same']['replay'].frames[0]['frame_id']
    assert second.episodes['same']['replay'].frames[0]['frame_id'] == frame_id
    expected = []
    for ds in (first, second):
        with closing(ds.episodes['same']['replay'].observations()) as stream:
            expected.append(next(stream).image)
    assert not np.array_equal(*expected)
    for ds, pixels in zip((first, second), expected, strict=True):
        np.testing.assert_array_equal(ds.frame_image('same', frame_id), pixels)
    np.testing.assert_array_equal(first.frame_image('same', frame_id), expected[0])
    assert first.cache.bytes_used <= budget


def test_idm_training_uses_verified_rgb_when_features_miss(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    import torch
    from legamer.adapters.vpt import IDMTrainer, _Frames
    from legamer.dataset.replay import list_episodes

    torch.set_num_threads(1)
    root = human(tmp_path)
    rgb, features = tmp_path/'rgb.sqlite', tmp_path/'features.sqlite'
    with closing(_Frames(root, frame_disk_cache=rgb)) as warmup:
        warmup.batch(sum(len(ReplayEnv(root/'example', eid).frames) for eid in list_episodes(root/'example')))
    options = dict(dim=64, keep_idle_ratio=1., seed=53, cache_bytes=1)

    def trainer(weights, **kwargs):
        torch.manual_seed(weights)
        result = IDMTrainer(root, **options, **kwargs)
        result.refs = result.refs[:1]
        return result

    trainer(21, feature_cache=features).train_step()
    expected = trainer(23).train_step()
    warm = trainer(23, feature_cache=features, frame_disk_cache=rgb)
    dataset, = warm.datasets.values()
    calls = []
    hook = warm.model.vision.priors.register_forward_hook(lambda *_: calls.append(1))
    try:
        with warm.training_session() as step:
            assert step() == expected
    finally:
        hook.remove()
    assert calls == [1] and dataset.cache.disk_hits > 0 and dataset.cache.decoder_opens == 0

    with closing(sqlite3.connect(rgb)) as db, db:
        db.execute("UPDATE rgb_blocks SET payload=? WHERE length(payload)>8", (b'bad',))
    repair = trainer(23, frame_disk_cache=rgb)
    assert repair.train_step() == expected
    assert next(iter(repair.datasets.values())).cache.decoder_opens > 0
    with pytest.raises(ValueError, match='distinct paths'):
        trainer(23, feature_cache=rgb, frame_disk_cache=rgb)


def test_pseudo_label_button_order_and_causal_held_before(tmp_path, monkeypatch):
    from legamer.adapters import vpt
    from legamer.adapters.vpt import pseudo_label_dataset
    from legamer.core.action import ActionStep, decode_label, encode_label
    from legamer.core.action_registry import PHYSICAL_CHANNELS as CHANNELS

    channel = CHANNELS.index('A')

    class ScriptedIDM:
        def __init__(self):
            self.predictions = iter(((1, .9), (2, .9), (1, .9), (3, .9), (1, .2), (1, .9)))

        def predict_step(self, frames, *, dt_seconds):
            code, confidence = next(self.predictions, (0, .9))
            commands = [0] * len(CHANNELS)
            commands[channel] = code
            return ActionStep('fixture', 0, commands=tuple(commands)), confidence

    source, _ = imported(tmp_path)
    out = tmp_path/'pseudo'
    decoded = []
    observations = ReplayEnv.observations

    def count_decode(replay):
        decoded.append(replay.root)
        return observations(replay)

    with monkeypatch.context() as patch:
        patch.setattr(ReplayEnv, 'observations', count_decode)
        patch.setattr(vpt, '_IDM_LABEL_BATCH_ROWS', 3)
        result, = pseudo_label_dataset(ScriptedIDM(), source, out)
    assert len(decoded) == 1 and decoded[0].is_relative_to(source)
    assert ReplayEnv(out/result['game'], result['episode_id']).validate()['frames_valid']
    signal = out/result['game']/'signals'/f"{result['episode_id']}.parquet"
    rows = pq.read_table(signal).to_pylist()
    assert [row['held_before'][channel] for row in rows[:8]] == [
        False, False, True, False, True, False, False, True,
    ]
    assert [decode_label(rows[tick]['action_json'])[0].commands[channel]
            for tick in (1, 2, 3, 4, 6)] == [1, 2, 1, 3, 1]
    assert all(rows[tick]['label_available_ns'] == rows[tick+1]['decision_ns'] for tick in range(1, 7))
    assert not rows[5]['loss_mask'] and rows[5]['action_json'] is None


def test_pseudo_label_infers_only_aligned_centers_at_30_fps(tmp_path):
    from legamer.adapters.vpt import pseudo_label_dataset
    from legamer.core.action import ActionStep, decode_label, encode_label

    class TimedIDM:
        def __init__(self):
            self.deltas = []

        def predict_step(self, frames, *, dt_seconds):
            self.deltas.append(dt_seconds)
            assert frames.shape[:2] == (3, 3)
            return ActionStep('fixture', 0), .9

    source, _ = imported(tmp_path, fps=30)
    output = tmp_path/'pseudo'
    idm = TimedIDM()
    result, = pseudo_label_dataset(idm, source, output)
    eid = result['episode_id']
    replay = ReplayEnv(output/result['game'], eid)
    frames = replay.frames
    signal_path = output/result['game']/'signals'/f'{eid}.parquet'
    signals = pq.read_table(signal_path).to_pylist()
    assert len(frames) == 20 and len(idm.deltas) == result['accepted'] == 6
    expected = {frames[i]['available_ns']: frames[i+1]['available_ns'] for i in range(3, 19, 3)}
    assert {r['decision_ns']: r['label_available_ns'] for r in signals if r['loss_mask']} == expected
    assert all(r['confidence'] == .9 for r in signals if r['loss_mask'])
    assert all(r['label_available_ns'] is None for r in signals if not r['loss_mask'])


@pytest.mark.parametrize('corrupt', ['video', 'frame index', 'signals'])
def test_pseudo_labels_reject_damaged_staged_assets_before_publish(tmp_path, monkeypatch, corrupt):
    from legamer.adapters import vpt
    from legamer.core.action import ActionStep, decode_label, encode_label
    class IdleIDM:
        def predict_step(self, *args, **kwargs):
            return ActionStep('idle', 0), .9

    source, _ = imported(tmp_path)
    out = tmp_path/'pseudo'
    expected_error = 'copied asset checksum mismatch'
    if corrupt == 'signals':
        write_table = pq.ParquetWriter.write_table

        def altered_signals(writer, table):
            rows = table.to_pylist()
            rows[0]['loss_mask'] = True
            import pyarrow as pa
            return write_table(writer, pa.Table.from_pylist(rows, schema=table.schema))

        monkeypatch.setattr(pq.ParquetWriter, 'write_table', altered_signals)
        expected_error = 'derived signals round-trip mismatch'
    else:
        copy = vpt.shutil.copy2
        suffix = '.mp4' if corrupt == 'video' else '.parquet'

        def altered_copy(src, dst):
            result = copy(src, dst)
            if dst.parent.name == 'screen' and dst.suffix == suffix:
                with dst.open('ab') as file:
                    file.write(b'copy changed')
            return result

        monkeypatch.setattr(vpt.shutil, 'copy2', altered_copy)

    with pytest.raises(ValueError, match=expected_error):
        vpt.pseudo_label_dataset(IdleIDM(), source, out)
    assert not list(out.glob('*/meta/episodes/*.parquet'))
    assert not list(out.glob('*/videos/screen/*.mp4'))
    if os.name == 'nt':
        assert not list(out.glob('*/.writer.lock'))
    else:
        from legamer.core.writer_lease import close_writer_lease, open_writer_lease
        for lock in out.glob('*/.writer.lock'):
            close_writer_lease(lock, open_writer_lease(lock))


def test_pseudo_label_rejects_corrupt_signals_before_idm(tmp_path):
    from legamer.adapters.vpt import pseudo_label_dataset

    class Never:
        def predict_step(self, *args, **kwargs):
            pytest.fail('corrupt signals reached IDM')

    source, result = imported(tmp_path)
    signal = Path(result['root'])/'signals'/f"{result['episodes'][0]}.parquet"
    content = signal.read_bytes()
    signal.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    out = tmp_path/'pseudo'
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        pseudo_label_dataset(Never(), source, out)
    assert not list(out.glob('*/meta/episodes/*.parquet'))


@pytest.mark.skipif(os.environ.get('LEGAMER_GPU_TEST')!='1',reason='explicit CUDA FP16 smoke only')
def test_cuda_pretrainer_and_frozen_idm(tmp_path):
    import torch
    from legamer.adapters.vpt import VisionPretrainer,IDMTrainer
    if not torch.cuda.is_available():pytest.skip('CUDA unavailable')
    torch.set_num_threads(2);torch.manual_seed(31);torch.cuda.reset_peak_memory_stats()
    root,_=imported(tmp_path);pre=VisionPretrainer(root,dim=1024,device='cuda',batch_size=2)
    row=pre.train_step();assert np.isfinite(row['loss']) and row['skipped']==0
    eye=pre.save_checkpoint(tmp_path/'gpu-eye.pt');pre.close();del pre;torch.cuda.empty_cache()
    trainer=IDMTrainer(human(tmp_path),dim=1024,device='cuda',vision_checkpoint=eye,freeze_vision=True,keep_idle_ratio=1.)
    result=trainer.train_step();assert np.isfinite(result['loss']) and result['skipped']==0
    assert not any(p.grad is not None for p in trainer.model.vision.parameters())
    peak=torch.cuda.max_memory_allocated()/2**20;assert peak<6*1024
    print(json.dumps(dict(device=torch.cuda.get_device_name(),peak_allocated_mib=peak,vision=row,idm=result)))


def test_frozen_idm_feature_cache_preserves_training_and_invalidates(tmp_path, monkeypatch):
    import sqlite3
    import torch
    from contextlib import closing
    from legamer.adapters.vpt import IDMTrainer

    torch.set_num_threads(1)
    root = human(tmp_path)
    database = tmp_path/'features.sqlite'
    options = dict(dim=64, keep_idle_ratio=1., seed=53)

    def build(cache=None):
        torch.manual_seed(23)
        trainer = IDMTrainer(root, feature_cache=cache, **options)
        trainer.refs = trainer.refs[:1]
        seen = {}
        original = trainer.model.action_logits

        def head(pooled, *args, **kw):
            out = original(pooled, *args, **kw)
            seen['logits'] = {name: value.detach().clone() for name,value in out.items()}
            return out

        monkeypatch.setattr(trainer.model,'action_logits',head)
        for name, parameter in trainer.model.head.named_parameters():
            parameter.register_hook(lambda gradient, name=name: seen.__setitem__(name, gradient.detach().clone()))
        return trainer, seen

    baseline, old_outputs = build()
    cold, cold_outputs = build(database)
    warm, warm_outputs = build(database)
    expected = baseline.train_step()
    assert cold.train_step() == expected
    assert cold_outputs.keys() == old_outputs.keys()
    for key in cold_outputs.keys() - {'logits'}:
        assert torch.equal(cold_outputs[key], old_outputs[key])
    for key in cold_outputs['logits']:
        assert torch.equal(cold_outputs['logits'][key], old_outputs['logits'][key])

    def no_images(*args, **kwargs):
        pytest.fail('cache hit decoded the source frames')

    from legamer.adapters.idm_feature_cache import FrozenIDMFeatures

    readers = []
    direct = FrozenIDMFeatures._open_reader

    def track_open(cache):
        connection = direct(cache)
        readers.append(connection)
        return connection

    def assert_closed(connection):
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            connection.execute('SELECT 1')

    with monkeypatch.context() as p:
        p.setattr(FrozenIDMFeatures, '_open_reader', track_open)
        for ds in warm.datasets.values():
            p.setattr(ds,'frame_image',no_images)
        with warm.training_session() as step:
            assert readers == []
            assert step() == expected
            assert len(readers) == 1
            for key in warm_outputs.keys() - {'logits'}:
                assert torch.equal(warm_outputs[key], old_outputs[key])
            for key, tensor in warm_outputs['logits'].items():
                assert torch.equal(tensor, old_outputs['logits'][key])
            assert step() == baseline.train_step()
            assert len(readers) == 1
        assert_closed(readers[0])
        with pytest.raises(RuntimeError, match='interrupt'):
            with warm.training_session() as step:
                assert step() == baseline.train_step()
                raise RuntimeError('interrupt')
        assert len(readers) == 2
        assert_closed(readers[1])
    assert warm_outputs.keys() == old_outputs.keys()
    for key in warm_outputs.keys() - {'logits'}:
        assert torch.equal(warm_outputs[key], old_outputs[key])
    for key in warm_outputs['logits']:
        assert torch.equal(warm_outputs['logits'][key], old_outputs['logits'][key])

    with closing(sqlite3.connect(database)) as db, db:
        db.execute("UPDATE idm_frozen_features_v1 SET payload=?", (b'bad',))
    repaired, _ = build(database)
    assert repaired.train_step() == expected
    with closing(sqlite3.connect(database)) as db:
        assert db.execute('SELECT length(payload) FROM idm_frozen_features_v1').fetchone() == (3840,)

    with torch.no_grad():
        next(repaired.model.vision.parameters()).add_(.01)
    repaired.train_step()
    with closing(sqlite3.connect(database)) as db:
        assert db.execute('SELECT COUNT(*) FROM idm_frozen_features_v1').fetchone() == (2,)

    with pytest.raises(ValueError,match='requires frozen vision'):
        IDMTrainer(root,freeze_vision=False,feature_cache=database,**options)


def test_pseudo_label_reuses_frozen_features_across_heads(tmp_path, monkeypatch):
    from contextlib import closing
    import sqlite3
    import torch
    from legamer.adapters.vpt import HiTInverseDynamicsModel, pseudo_label_dataset

    torch.set_num_threads(1)
    torch.manual_seed(53)
    source = tmp_path/'videos'
    import_video_to_episodes(video(tmp_path, count=70), source, game_name='demo.exe',
                             fps=20, min_segment_frames=2, cut_threshold=999)
    model = HiTInverseDynamicsModel(dim=64).eval()
    database = tmp_path/'features.sqlite'
    original_head = model.action_logits
    encodes = 0
    logits = []

    def count_encode(_module, _args, _result):
        nonlocal encodes
        encodes += 1

    def head(pooled, *args, **kwargs):
        result = original_head(pooled, *args, **kwargs)
        logits.append({key: value.detach().clone() for key, value in result.items()})
        return result

    model.vision.priors.register_forward_hook(count_encode)
    monkeypatch.setattr(model, 'action_logits', head)

    decodes = []
    original_observations = ReplayEnv.observations

    def observations(replay):
        if replay.root.is_relative_to(source.resolve()):
            decodes.append(replay.episode_id)
        return original_observations(replay)

    monkeypatch.setattr(ReplayEnv, 'observations', observations)

    def run(name, parent, cache=None):
        nonlocal encodes
        encodes = 0
        logits.clear()
        decodes.clear()
        output = tmp_path/parent/name
        pseudo_label_dataset(model, source, output, min_confidence=0., feature_cache=cache)
        (signals,) = output.rglob('signals/*.parquet')
        return pq.read_table(signals), list(logits), encodes

    before, _, cold_calls = run('cold', 'cached', database)
    assert cold_calls > 0 and len(decodes) == 1
    with torch.no_grad():
        model.head[-1].weight.zero_()
        bias = model.head[-1].bias
        bias.zero_()
        bias[0] = .5
        bias[8] = 16.  # DOWN for the first command, to exercise held_before.
    expected, expected_logits, baseline_calls = run('baseline', 'plain')
    original_connect = sqlite3.connect
    readers = []
    closed_readers = []
    selects = []

    class Reader(sqlite3.Connection):
        def close(self):
            super().close()
            closed_readers.append(self)

    def connect(path, *args, **kwargs):
        if path == database.as_uri() + '?mode=ro':
            connection = original_connect(path, *args, factory=Reader, **kwargs)
            readers.append(connection)
            connection.set_trace_callback(
                lambda sql: selects.append(sql) if sql.startswith('SELECT') else None
            )
            return connection
        return original_connect(path, *args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(sqlite3, 'connect', connect)
        actual, actual_logits, warm_calls = run('warm_new_head', 'cached', database)

    assert len(readers) == 1 and readers == closed_readers
    assert len(selects) == 3 and all('WHERE key IN (' in sql for sql in selects)
    assert warm_calls == 0 and not decodes
    assert len(actual_logits) == len(expected_logits) == baseline_calls == cold_calls
    for actual_step, expected_step in zip(actual_logits, expected_logits, strict=True):
        for key, expected_tensor in expected_step.items():
            assert torch.equal(actual_step[key], expected_tensor)
    assert actual.equals(expected)
    assert actual['action_json'] != before['action_json']
    assert any(row[0] for row in actual['held_before'].to_pylist())

    with closing(sqlite3.connect(database)) as db, db:
        db.execute('UPDATE idm_frozen_features_v1 SET payload=? WHERE rowid=(SELECT MAX(rowid) FROM idm_frozen_features_v1)',
                   (b'corrupt',))
    repaired, _, repaired_calls = run('repaired', 'repair', database)
    assert repaired.equals(expected) and repaired_calls == 1 and len(decodes) == 1
    again, _, again_calls = run('again', 'warm-after-repair', database)
    assert again.equals(expected) and again_calls == 0 and not decodes

    from legamer.adapters.idm_feature_cache import FrozenIDMFeatures
    from legamer.adapters.vpt import _idm_predictions

    partial = tmp_path/'partial.sqlite'
    marker, = source.rglob('meta/episodes/*.parquet')
    replay = ReplayEnv(marker.parents[2], marker.stem)
    signal = replay.root/'signals'/f'{replay.episode_id}.parquet'
    decisions = pq.read_table(signal, columns=['decision_ns'])['decision_ns']
    with closing(_idm_predictions(model, replay, decisions, FrozenIDMFeatures(partial))) as stream:
        next(stream)
        assert not partial.exists()
    with closing(sqlite3.connect(partial)) as db:
        saved, = db.execute('SELECT count(*) FROM idm_frozen_features_v1').fetchone()
    assert 0 < saved < cold_calls
    resumed, _, remaining = run('resumed', 'resume', partial)
    assert resumed.equals(expected) and remaining == cold_calls - saved

    media, = source.rglob('*.mp4')
    with media.open('ab') as stream:
        stream.write(b'changed source')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        run('damaged', 'reject', database)
    assert not decodes


def test_idm_prediction_cache_reuses_pre_threshold_rows(tmp_path, monkeypatch):
    import os
    from legamer.adapters.vpt import pseudo_label_dataset
    from legamer.core.action import ActionStep, decode_label, encode_label
    from legamer.dataset import replay as replay_module
    from legamer.tools import stt_model_hash

    class CacheableIDM:
        calls = 0
        key = 'fixed-idm'

        def prediction_cache_identity(self):
            return self.key

        def predict_step(self, frames, *, dt_seconds):
            self.calls += 1
            return ActionStep('prediction', 0), .5

    imported_video = import_video_to_episodes(video(tmp_path, count=20), tmp_path/'source',
                                               game_name='demo', min_segment_frames=2, cut_threshold=999)
    source = Path(imported_video['root'])
    model = CacheableIDM()
    cold, = pseudo_label_dataset(model, tmp_path/'source', tmp_path/'cold', min_confidence=.75)
    calls = model.calls
    assert calls > 0 and cold['accepted'] == 0
    index = source/'meta/.training-video-hashes-v1.sqlite3'
    assert not index.exists()
    media = source/'videos/screen'/f"{cold['episode_id']}.mp4"
    use_cache = stt_model_hash._on_local_ntfs(media)
    ReplayEnv(source, cold['episode_id'], _reuse_video_digest=True)
    index_before = index.read_bytes() if use_cache else None
    reads = []

    def track(function):
        def measured(path):
            if path == media:
                reads.append(path)
            return function(path)
        return measured

    monkeypatch.setattr(stt_model_hash, 'file_sha256', track(stt_model_hash.file_sha256))
    monkeypatch.setattr(replay_module, 'digest', track(replay_module.digest))
    warm, = pseudo_label_dataset(model, tmp_path/'source', tmp_path/'warm', min_confidence=.25)
    assert model.calls == calls and warm['accepted'] == calls
    if use_cache:
        assert reads == [] and index.read_bytes() == index_before
    from contextlib import closing
    import sqlite3
    from legamer.adapters import vpt

    cache, = (tmp_path/'.idm-predictions').glob('*.sqlite3')
    warm_labels, = (tmp_path/'warm').rglob('signals/*.parquet')
    real_recipe = vpt._idm_label_recipe()
    with monkeypatch.context() as scoped:
        def reject_rebuild(*args, **kwargs):
            pytest.fail('a verified final-label hit should not rebuild the Parquet')
        # Keep the real recipe while replacing the writer with a test sentinel.
        scoped.setattr(vpt, '_idm_label_recipe', lambda: real_recipe)
        scoped.setattr(vpt, '_write_idm_labels', reject_rebuild)
        scoped.setattr(vpt._VerifiedSignalAsset, 'read', reject_rebuild)
        repeat, = pseudo_label_dataset(model, tmp_path/'source', tmp_path/'final-hit', min_confidence=.25)
        high, = pseudo_label_dataset(model, tmp_path/'source', tmp_path/'return-high', min_confidence=.75)
    assert high == cold
    high_labels, = (tmp_path/'return-high').rglob('signals/*.parquet')
    cold_labels, = (tmp_path/'cold').rglob('signals/*.parquet')
    assert high_labels.read_bytes() == cold_labels.read_bytes()
    hit_labels, = (tmp_path/'final-hit').rglob('signals/*.parquet')
    assert repeat == warm and model.calls == calls
    assert hit_labels.read_bytes() == warm_labels.read_bytes()
    with closing(sqlite3.connect(cache)) as db, db:
        db.execute("UPDATE action_labels SET payload=x'00' WHERE accepted>0")
    repaired, = pseudo_label_dataset(model, tmp_path/'source', tmp_path/'final-repaired', min_confidence=.25)
    repaired_labels, = (tmp_path/'final-repaired').rglob('signals/*.parquet')
    assert repaired == warm and model.calls == calls
    assert repaired_labels.read_bytes() == warm_labels.read_bytes()

    cache.write_bytes(b'corrupt sqlite cache')
    rebuilt, = pseudo_label_dataset(model, tmp_path/'source', tmp_path/'rebuilt', min_confidence=.25)
    assert model.calls == 2*calls and rebuilt == warm
    warm_labels, = (tmp_path/'warm').rglob('signals/*.parquet')
    rebuilt_labels, = (tmp_path/'rebuilt').rglob('signals/*.parquet')
    assert warm_labels.read_bytes() == rebuilt_labels.read_bytes()
    model.key = 'different-checkpoint'
    pseudo_label_dataset(model, tmp_path/'source', tmp_path/'new_model', min_confidence=.25)
    assert model.calls == 3*calls
    reads.clear()
    before = media.stat()
    with media.open('r+b') as stream:
        original = stream.read(1)
        stream.seek(0)
        stream.write(bytes([original[0] ^ 1]))
    os.utime(media, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (media.stat().st_size, media.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        pseudo_label_dataset(model, tmp_path/'source', tmp_path/'corrupt_source', min_confidence=.25)
    assert model.calls == 3*calls and reads == [media]
    if use_cache:
        assert index.read_bytes() == index_before


def test_idm_label_cache_migrates_legacy_and_enforces_payload_and_variant_limits(tmp_path, monkeypatch):
    from contextlib import closing
    from hashlib import sha256
    import sqlite3
    from legamer.adapters import idm_prediction_cache as cache

    path = tmp_path/'episode.sqlite3'
    old = b'a' * 5
    digest = sha256(old).hexdigest()
    with closing(sqlite3.connect(path)) as db, db:
        db.execute('CREATE TABLE identity (cache_key TEXT)')
        db.execute("INSERT INTO identity VALUES ('pred')")
        db.execute('CREATE TABLE labels_v1 (slot INTEGER PRIMARY KEY, key TEXT, total INTEGER, '
                   'accepted INTEGER, payload BLOB, receipt BLOB)')
        db.execute('INSERT INTO labels_v1 VALUES (1, ?, 3, 1, ?, ?)',
                   ('legacy', old, cache._label_receipt('legacy', 3, 1, digest)))
    assert cache.read_verified_labels(path, 'legacy') == (3, 1, old, digest)

    def save(key, payload, prediction='pred'):
        cache.remember_verified_labels(path, prediction, key, 3, 1, payload, sha256(payload).hexdigest())

    monkeypatch.setattr(cache, '_LABEL_BYTE_BUDGET', 12)
    save('second', b'b' * 5)
    assert cache.read_verified_labels(path, 'legacy') == (3, 1, old, digest)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute("SELECT 1 FROM sqlite_master WHERE name='labels_v1'").fetchone() is None

    save('third', b'c' * 5)
    assert cache.read_verified_labels(path, 'legacy') is None
    assert cache.read_verified_labels(path, 'second')[2] == b'b' * 5
    save('stale', b'd' * 7, prediction='obsolete')
    save('oversized', b'e' * 13)
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT count(*), sum(length(payload)) FROM action_labels').fetchone() == (2, 10)
    assert cache.read_verified_labels(path, 'stale') is None
    assert cache.read_verified_labels(path, 'oversized') is None

    for key in ('small-a', 'small-b', 'small-c', 'small-d'):
        save(key, b'x')
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT key FROM action_labels ORDER BY sequence').fetchall() == [
            ('small-b',), ('small-c',), ('small-d',),
        ]


def test_idm_prediction_cache_tracks_decisions_after_verified_signal_rewrites(tmp_path):
    import pyarrow as pa
    from legamer.adapters.vpt import pseudo_label_dataset
    from legamer.core.action import ActionStep, decode_label, encode_label
    from legamer.dataset.recorder import digest

    class IDM:
        calls = 0

        def prediction_cache_identity(self):
            return 'fixed'

        def predict_step(self, frames, *, dt_seconds):
            self.calls += 1
            return ActionStep('prediction', 0), .5

    source, _ = imported(tmp_path)
    marker, = source.rglob('meta/episodes/*.parquet')
    eid = marker.stem
    relative = f'signals/{eid}.parquet'
    signal = marker.parents[2]/relative
    metadata = pq.read_table(marker)
    original = pq.read_table(signal)
    model = IDM()

    def publish(table):
        pq.write_table(table, signal, row_group_size=3)
        assets = json.loads(metadata['assets_json'][0].as_py())
        assets[relative] = digest(signal)
        column = metadata.schema.get_field_index('assets_json')
        pq.write_table(metadata.set_column(column, metadata.schema.field(column),
                                           pa.array([json.dumps(assets)])), marker)

    def run(name):
        output = tmp_path/'outputs'/name
        report, = pseudo_label_dataset(model, source, output, min_confidence=.25)
        labels, = output.rglob('signals/*.parquet')
        return report, pq.read_table(labels)

    baseline, labels = run('baseline')
    initial_calls = model.calls
    assert initial_calls > 0 and baseline['accepted'] > 0
    edited = original.append_column('annotation', pa.array(['updated']*len(original)))
    pq.write_table(edited, signal)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        run('unverified')
    assert model.calls == initial_calls

    publish(edited)
    same, new_labels = run('metadata')
    assert same == baseline and model.calls == initial_calls
    assert new_labels.drop(['annotation']).equals(labels)
    assert new_labels['annotation'].to_pylist() == ['updated']*len(edited)

    decisions = edited['decision_ns'].to_pylist()
    tick = next(i for i, row in enumerate(labels['loss_mask'].to_pylist()) if row)
    decisions[tick] += 1
    column = edited.schema.get_field_index('decision_ns')
    publish(edited.set_column(column, edited.schema.field(column), pa.array(decisions, type=pa.int64())))
    shifted, shifted_labels = run('shifted')
    assert model.calls > initial_calls and shifted['accepted'] == baseline['accepted'] - 1
    assert shifted_labels['decision_ns'].to_pylist() == decisions
    assert shifted_labels['loss_mask'][tick].as_py() is False


def test_idm_prediction_cache_tracks_prediction_sources_not_unrelated_vpt_edits(
    tmp_path, monkeypatch, record_property,
):
    from importlib.util import module_from_spec, spec_from_file_location
    import torch
    from legamer.adapters import vpt

    source, _ = imported(tmp_path)
    code = Path(vpt.__file__).read_text(encoding='utf-8')
    torch.manual_seed(41)
    base = vpt.HiTInverseDynamicsModel(dim=64).eval()

    def load_variant(name, text):
        path = tmp_path/f'{name}.py'
        path.write_text(text, encoding='utf-8')
        spec = spec_from_file_location(f'legamer.adapters.{name}', path)
        module = module_from_spec(spec)
        monkeypatch.setitem(sys.modules, spec.name, module)
        spec.loader.exec_module(module)
        model = module.HiTInverseDynamicsModel(dim=64).eval()
        model.load_state_dict(base.state_dict())
        return module, model

    neutral_code = code.replace('Sequential episode stream, bounded memory', 'Sequential training frames, bounded memory', 1)
    assert neutral_code != code
    neutral, same_model = load_variant('unrelated_vpt_change', neutral_code)
    changed_code = code.replace('confidence = packed[-1]', 'confidence = 0.0', 1)
    assert changed_code != code
    changed, changed_model = load_variant('changed_idm_prediction', changed_code)
    assert base.prediction_cache_identity() == same_model.prediction_cache_identity()
    assert base.prediction_cache_identity() != changed_model.prediction_cache_identity()
    opens = []
    observations = ReplayEnv.observations

    def track(replay):
        opens.append(replay.episode_id)
        return observations(replay)

    monkeypatch.setattr(ReplayEnv, 'observations', track)

    def run(module, model, name):
        opens.clear()
        out = tmp_path/'outputs'/name
        result, = module.pseudo_label_dataset(model, source, out, min_confidence=.01)
        labels, = out.rglob('signals/*.parquet')
        return result, labels.read_bytes()

    first = run(vpt, base, 'base')
    assert len(opens) == 1 and first[0]['accepted'] > 0
    assert run(neutral, same_model, 'neutral') == first and opens == []

    with monkeypatch.context() as scope:
        scope.setattr(neutral, 'video_tool_digest', lambda _: 'f'*64)
        assert run(neutral, same_model, 'different_decoder') == first and len(opens) == 1

    actual, labels = run(changed, changed_model, 'different_prediction')
    assert len(opens) == 1 and actual['accepted'] == 0 and labels != first[1]
    from contextlib import closing
    from time import perf_counter

    marker, = source.rglob('meta/episodes/*.parquet')
    replay = ReplayEnv(marker.parents[2], marker.stem)
    decisions = pq.read_table(
        replay.root/'signals'/f'{replay.episode_id}.parquet', columns=['decision_ns'],
    )['decision_ns']

    head_code = code.replace('out=self.head(x);return', 'out=self.head(x).clone();return', 1)
    encoder_code = code.replace('features.mean((-2,-1))', 'features.mean((-2,-1)).clone()', 1)
    pixels_code = code.replace('return torch.as_tensor(pixels, device=device, dtype=torch.float32)',
                               'return torch.as_tensor(pixels, device=device, dtype=torch.float32).clone()', 1)
    assert all(variant != code for variant in (head_code, encoder_code, pixels_code))
    head, head_model = load_variant('changed_head_source', head_code)
    encoder, encoder_model = load_variant('changed_encoder_source', encoder_code)
    pixels, pixels_model = load_variant('changed_rgb_conversion', pixels_code)
    assert head_model.prediction_cache_identity() != base.prediction_cache_identity()

    def features(module, model, database):
        opens.clear()
        calls = []
        hook = model.vision.priors.register_forward_hook(lambda *_: calls.append(1))
        started = perf_counter()
        try:
            with closing(module._idm_predictions(model, replay, decisions, module.FrozenIDMFeatures(database))) as stream:
                result = list(stream)
        finally:
            hook.remove()
        return result, len(opens), len(calls), perf_counter()-started

    database = tmp_path/'feature-recipes.sqlite'
    expected, decodes, encodes, _ = features(vpt, base, database)
    assert expected and decodes == 1 and encodes > 0
    assert features(neutral, same_model, database)[:3] == (expected, 0, 0)
    cold_times, warm_times = [], []
    for index in range(3):
        # Alternate the order to reduce one-time decoder and OS cache effects.
        modes = ('cold', 'warm') if index % 2 == 0 else ('warm', 'cold')
        for mode in modes:
            path = tmp_path/f'cold-{index}.sqlite' if mode == 'cold' else database
            result, decodes, calls, elapsed = features(head, head_model, path)
            assert result == expected
            if mode == 'cold':
                assert (decodes, calls) == (1, encodes)
                cold_times.append(elapsed)
            else:
                assert (decodes, calls) == (0, 0)
                warm_times.append(elapsed)
    record_property('feature_recipe_cold_seconds', cold_times)
    record_property('feature_recipe_warm_seconds', warm_times)
    record_property('feature_recipe_cold_encoder_calls', encodes)
    for module, model in ((encoder, encoder_model), (pixels, pixels_model)):
        assert features(module, model, database)[:3] == (expected, 1, encodes)
        assert features(module, model, database)[:3] == (expected, 0, 0)

    with torch.no_grad():
        same_model.head[-1].bias.add_(.01)
    assert same_model.prediction_cache_identity() != base.prediction_cache_identity()


@pytest.mark.parametrize('timing', ['vfr', 'cfr'])
def test_vision_pretraining_reuses_verified_sequential_blocks(tmp_path, monkeypatch, timing):
    from contextlib import closing
    import os
    import sqlite3
    from legamer.adapters.vpt import _Frames
    from legamer.capture.session import CaptureSession
    from legamer.dataset import replay as replay_module
    from legamer.dataset.replay import ReplayEnv
    from legamer.tools import stt_model_hash
    from test_step3 import FakeBackend, FakeClock

    roots = {}
    episodes = []
    for game, bias in ('a', 10), ('b', 50):
        root = tmp_path/game
        if timing == 'cfr':
            clips = tmp_path/f'{game}-media'
            clips.mkdir()
            movie = video(clips, count=9, cut=game == 'b')
            result = import_video_to_episodes(movie, root, game_name=game, fps=20,
                                              cut_threshold=999., min_segment_frames=9)
            root = Path(result['root'])
            eid, = result['episodes']
            assert not ReplayEnv(root, eid).indexed_video
            roots[game] = root
            episodes.append((root, eid))
            continue

        roots[game] = root
        clock = FakeClock()

        class MovingBackend(FakeBackend):
            def capture_client(self, state):
                pixels = super().capture_client(state)
                pixels[:, :32, :32] = bias + self.captures
                return pixels

        with CaptureSession(root, 123, backend=MovingBackend(clock), clock=clock) as capture:
            for _ in range(9):
                assert capture.poll()
                clock.t += 50_000_000
            episodes.append((root, capture.segment.episode_id))

    def frames(path=None, count=18):
        with closing(_Frames(roots, seed=37, frame_disk_cache=path)) as stream:
            return [image for at in range(0, count, 4) for image in stream.batch(min(4, count-at))]

    expected = frames()
    hash_paths = [root/'meta/.training-video-hashes-v1.sqlite3' for root, _ in episodes]
    assert not any(path.exists() for path in hash_paths)
    for root, eid in episodes:
        ReplayEnv(root, eid, _reuse_video_digest=True)
    video_paths = {root/'videos/screen'/f'{eid}.mp4' for root, eid in episodes}
    use_cache = all(stt_model_hash._on_local_ntfs(path) for path in video_paths)
    saved_hashes = [path.read_bytes() for path in hash_paths] if use_cache else None
    video_reads = []

    def trace(function):
        def digest(path):
            if path in video_paths:
                video_reads.append(path)
            return function(path)
        return digest

    monkeypatch.setattr(replay_module, 'digest', trace(replay_module.digest))
    monkeypatch.setattr(stt_model_hash, 'file_sha256', trace(stt_model_hash.file_sha256))
    db_path = tmp_path/'frames.sqlite'
    frames(db_path, 4)  # Stopping midway through an episode must not attest the whole decode.
    with closing(_Frames(roots, seed=37, frame_disk_cache=db_path)) as stream:
        for root, eid in episodes:
            replay = ReplayEnv(root, eid)
            assert not stream.disk.sequence_verified(stream.disk.sequence_key(replay))
    np.testing.assert_array_equal(frames(db_path), expected)

    real_observations = ReplayEnv.observations
    real_indexed = ReplayEnv.iter_indexed_images
    db_connect = sqlite3.connect
    readers, closed = [], []

    class Reader(sqlite3.Connection):
        def close(self):
            super().close()
            closed.append(self)

    def connect(path, *args, **kwargs):
        if path == db_path.as_uri()+'?mode=ro':
            connection = db_connect(path, *args, factory=Reader, **kwargs)
            readers.append(connection)
            return connection
        return db_connect(path, *args, **kwargs)

    with monkeypatch.context() as patch:
        def no_decoder(*args):
            pytest.fail('warm sequential cache opened FFmpeg')
        patch.setattr(sqlite3, 'connect', connect)
        patch.setattr(ReplayEnv, 'observations', no_decoder)
        patch.setattr(ReplayEnv, 'iter_indexed_images', no_decoder)
        video_reads.clear()
        np.testing.assert_array_equal(frames(db_path), expected)
        if use_cache:
            assert video_reads == [] and [path.read_bytes() for path in hash_paths] == saved_hashes
        assert len(readers) == 2 and closed == readers
        np.testing.assert_array_equal(frames(db_path, 4), expected[:4])
        assert len(readers) == 3 and closed == readers

    replay = ReplayEnv(*episodes[0])
    with closing(_Frames(roots, seed=37, frame_disk_cache=db_path)) as stream:
        key = stream.disk._key(replay, 4)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute('UPDATE rgb_blocks SET payload=? WHERE key=?', (b'broken', key))
    starts, seeks = [], []

    def count(replay):
        starts.append(replay.episode_id)
        return real_observations(replay)

    def seek(replay, start, stop):
        seeks.append((replay.episode_id, start, stop))
        return real_indexed(replay, start, stop)

    monkeypatch.setattr(ReplayEnv, 'observations', count)
    monkeypatch.setattr(ReplayEnv, 'iter_indexed_images', seek)
    np.testing.assert_array_equal(frames(db_path), expected)
    if timing == 'vfr':
        assert not starts and seeks == [(replay.episode_id, 4, 8)]
        from legamer.adapters import vpt

        with closing(sqlite3.connect(db_path)) as db, db:
            db.execute('DELETE FROM rgb_blocks WHERE key=?', (key,))
        seeks.clear()
        with monkeypatch.context() as patch:
            patch.setattr(vpt, 'find_spec', lambda name: None)
            np.testing.assert_array_equal(frames(db_path), expected)
        assert starts == [replay.episode_id] and not seeks
    else:
        assert starts == [replay.episode_id] and not seeks
    assert db_path.stat().st_size <= 512 * 1024**2

    source = episodes[0][0]/'videos'/'screen'/f'{replay.episode_id}.mp4'
    before = source.stat()
    with source.open('r+b') as stream:
        first = stream.read(1)
        stream.seek(0)
        stream.write(bytes([first[0] ^ 1]))
    os.utime(source, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (source.stat().st_size, source.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    video_reads.clear()
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        frames(db_path)
    assert source in video_reads
    if use_cache:
        assert [path.read_bytes() for path in hash_paths] == saved_hashes
