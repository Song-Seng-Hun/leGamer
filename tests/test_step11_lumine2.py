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

from legamer.core.codec import CHANNELS, MOTION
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
    assert info['schema_version']=='0.4' and info['profile']=='game_raw_counts'
    assert info['source_kind']=='lumine2_import' and info['supervised_input_enabled']
    assert result['committed_segments']==3 and result['unmapped_vk_count']==2
    parts=signals(root);assert [x[0] for x in parts]==[0,4,8]
    first=parts[0][2][0];action=json.loads(first['action_json'])
    assert first['loss_mask'] and action['dx']==MOTION.quantize(8) and action['dy']==MOTION.quantize(-2)
    assert action['commands'][CHANNELS.index('A')]==1
    assert parts[1][2][0]['held_before'][CHANNELS.index('A')]
    assert json.loads(parts[1][2][0]['action_json'])['wheel_y']==1
    assert not parts[2][2][0]['loss_mask'] # rare key remains down across segment boundary
    for tick,button in ((1,'LMB'),(2,'RMB'),(3,'MMB')):
        assert json.loads(parts[0][2][tick]['action_json'])['commands'][CHANNELS.index(button)]==3
    for _,eid,rows in parts:
        assert rows[-1]['unsupported_reason']=='terminal_boundary' and not rows[-1]['loss_mask']
        replay=ReplayEnv(root,eid);assert replay.validate()['frames_valid']
    ds=LeGamerWindowDataset(root,split='train');sample=ds[ds.index.index((parts[0][1],0))]
    assert sample['images'].shape==(4,3,432,768)
    assert sample['state'].profile=='game_raw_counts' and all(sample['state'].supported)
    assert ds[ds.index.index((parts[0][1],1))]['state'].cursor_uv==(.5,.5) and not sample['state'].cursor_position_valid
    mixed=MixedGameDataset(output,keep_idle_ratio=1,allowed_profiles=('game_raw_counts',))
    assert mixed.sample(np.random.default_rng(4)).profile=='game_raw_counts'
    again=import_lumine2(shard,output,game_name='한글 게임',segment_seconds=.2)
    assert again['skipped_clips']==1 and len(list_episodes(root))==3
    assert not list((output/'.tmp_lumine2').iterdir()) and shard.exists()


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


def test_multiple_clips_share_one_marker_scan(clip,tmp_path,monkeypatch):
    import shutil
    import legamer.dataset.lumine2 as module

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
    assert import_lumine2(clip, out, **options)['skipped_clips'] == 3
    assert len(scans) == 1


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
    policy=HNetBCPolicy(base.lm,vision_backend='conv_precision',action_profile='game_raw_counts',max_center_tokens=32)
    trainer=MixedGameTrainer(policy,tmp_path/'train',allowed_profiles=('game_raw_counts',),keep_idle_ratio=1,recon_weight=0)
    _,sample=trainer._next_sample()
    assert sample['state'].profile=='game_raw_counts' and policy._state(sample['state']).profile=='game_raw_counts'
    result=trainer.train_step()
    assert np.isfinite(result['loss']) and any(p.grad is not None and p.grad.abs().sum()>0 for p in policy.action.parameters())
    assert not any(p.grad is not None for p in policy.lm.parameters())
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


def test_tail_event_receipt_never_allows_source_deletion(clip,tmp_path):
    with (clip/'one.macroEvents.jsonl').open('a') as stream:stream.write(json.dumps(dict(time=1000,type=0,keyCode=65))+'\n')
    shard=make_tar(clip,tmp_path/'tail.tar');output=tmp_path/'out'
    import_lumine2(shard,output,delete_source_tar=True)
    assert shard.exists()
    again=import_lumine2(shard,output,delete_source_tar=True)
    assert again['skipped_clips']==1 and shard.exists()


def test_importer_layer_stays_torch_and_qt_free():
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.lumine2;assert 'torch' not in sys.modules and not any(n.startswith('PyQt') for n in sys.modules)"
    run=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr
