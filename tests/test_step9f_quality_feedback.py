"""Optional evaluator data, loopback parsing, lifecycle and quality-weighted BC gates."""
import os,sys,json,subprocess,hashlib,socket,runpy,inspect
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pytest
from legamer.dataset.feedback import FeedbackEvent,write_episode_feedback,read_episode_feedback,compute_tick_weights
from legamer.runtime.feedback_bridge import ANTI_CHEAT_NOTICE,LoopbackFeedbackBridge,parse_feedback_json_line,read_feedback_jsonl


def record(root):
    from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
    from legamer.dataset.recorder import EpisodeRecorder
    env=SyntheticUIEnv();env.reset(133,'train','click')
    with EpisodeRecorder(root,env) as rec:
        OracleRelativePolicy().run(env,on_events=rec.record_events);eid=rec.finalize()
    return eid


def originals(root):
    return {str(p.relative_to(root)):hashlib.sha256(p.read_bytes()).hexdigest() for top in ('frames','signals','videos','meta/episodes') for p in (root/top).rglob('*') if p.is_file()}


def test_feedback_boundary_validation_and_anticheet_notice(tmp_path):
    repo=Path(__file__).resolve().parents[1];src=str(repo/'src')
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.feedback,legamer.runtime.feedback_bridge;assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules"
    r=subprocess.run([sys.executable,'-I','-B','-c',code,src],capture_output=True,text=True);assert r.returncode==0,r.stderr
    for bad in (float('nan'),float('inf'),True):
        with pytest.raises(ValueError):FeedbackEvent('e',0,'hotkey',bad)
    with pytest.raises(ValueError):FeedbackEvent('../outside',0,'posthoc',1.)
    with pytest.raises(ValueError):write_episode_feedback(tmp_path,'uncommitted',[])
    for line in ('{"reward":NaN}','{"reward":1,"reward":2}','{"command":"run"}','{"reward":true}','{"episode_id":"other","reward":1}','{"event_tag":"'+('a'*129)+'"}'):
        with pytest.raises(ValueError):parse_feedback_json_line(line,episode_id='e',default_ns=0)
    with pytest.raises(ValueError):parse_feedback_json_line('['*1500+'0'+']'*1500,episode_id='e',default_ns=0)
    help_=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/grade_episodes.py'),'--help'],capture_output=True,text=True)
    assert help_.returncode==0 and 'anti-cheat' in help_.stdout and 'hotkey' in help_.stdout
    assert ANTI_CHEAT_NOTICE in (repo/'docs/QUALITY_FEEDBACK.md').read_text(encoding='utf8')
    assert 'anti-cheat' in __import__('legamer.runtime.feedback_bridge',fromlist=['']).__doc__


def test_loopback_udp_jsonl_and_rejections(tmp_path):
    with pytest.raises(ValueError):LoopbackFeedbackBridge('e',host='0.0.0.0',port=0)
    with LoopbackFeedbackBridge('e',port=0) as bridge:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:
            sender.sendto(b'{"reward":2,"window_ms":4000}',('127.0.0.1',bridge.port))
            sender.sendto(b'{"reward":NaN}',('127.0.0.1',bridge.port))
            sender.sendto(b'not-json',('127.0.0.1',bridge.port))
            sender.sendto(('['*1500+'0'+']'*1500).encode(),('127.0.0.1',bridge.port))
        rows=bridge.drain(default_ns=5_000_000_000)
        assert len(rows)==1 and rows[0].source=='mod_bridge' and rows[0].reward==2 and bridge.rejected==3
    assert bridge.closed and bridge.drain()==[]
    path=tmp_path/'feedback.jsonl';path.write_text('{"reward":-1,"window_ms":100}\n',encoding='utf8')
    assert read_feedback_jsonl(path,episode_id='e',default_ns=10)[0].reward==-1


def test_tick_math_overlap_outcome_and_atomic_posthoc(tmp_path):
    signals=[dict(decision_ns=n*1_000_000_000) for n in range(7)]
    good=FeedbackEvent('e',4_000_000_000,'hotkey',1.,window_ms=4000)
    bad=FeedbackEvent('e',6_000_000_000,'hotkey',-2.,window_ms=4000)
    weights=compute_tick_weights(signals,[good,bad]);assert np.array_equal(weights,[2,2,0,0,0,0,0])
    assert compute_tick_weights(signals,[]).dtype==np.float32 and np.all(compute_tick_weights(signals,[])==1)
    win=FeedbackEvent('e',0,'posthoc',3.,outcome='win',event_tag='episode_summary')
    assert np.all(compute_tick_weights(signals,[win])==3)
    loss=FeedbackEvent('e',0,'posthoc',0.,outcome='loss',event_tag='episode_summary')
    assert np.all(compute_tick_weights(signals,[win,loss])==0)
    root=tmp_path/'data';eid=record(root);before=originals(root)
    from legamer.dataset.voice_goals import GoalSegment, read_episode_goals, write_episode_goals

    goal = GoalSegment(eid, 0, 1, 'open door', 'manual_timeline')
    for folder, read, write in (
        ('feedback', read_episode_feedback, write_episode_feedback),
        ('goals', read_episode_goals, write_episode_goals),
    ):
        assert read(root, 'uncommitted') == read(root, eid) == []
        with pytest.raises(ValueError, match='committed episode'):
            write(root, 'uncommitted', [])
        for bad in ('../outside', 'a' * 65, None):
            with pytest.raises(ValueError, match='unsafe episode ID'):
                read(root, bad)
            with pytest.raises(ValueError, match='unsafe episode ID'):
                write(root, bad, [])
        assert not (root / folder).exists()
    assert write_episode_goals(root, eid, [goal]) == root / 'goals' / f'{eid}.parquet'
    assert read_episode_goals(root, eid) == [asdict(goal)]

    events=[FeedbackEvent(eid,0,'posthoc',1.,score=55.,outcome='win',event_tag='episode_summary')]
    path=write_episode_feedback(root,eid,events);assert len(read_episode_feedback(root,eid))==1
    with pytest.raises(ValueError):write_episode_feedback(root,eid,[FeedbackEvent('wrong',0,'hotkey',0.)])
    assert len(read_episode_feedback(root,eid))==1 and originals(root)==before
    assert not list(path.parent.glob('*.tmp'))
    repo=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/grade_episodes.py'),'--dataset-root',str(root),'--episode-id',eid,'--outcome','loss'],capture_output=True,text=True)
    assert result.returncode==0,result.stderr
    assert len(read_episode_feedback(root,eid))==2 and originals(root)==before
    from legamer.dataset.replay import ReplayEnv
    assert ReplayEnv(root,eid).validate()['frames_valid']


def test_recording_marks_bridge_segment_commit_and_cancel(tmp_path):
    from test_step3 import FakeClock,FakeBackend
    from legamer.ui.state import SessionController
    from legamer.ui.session import UiCaptureSession
    c=FakeClock();b=FakeBackend(c)
    def factory(*args,**kwargs):return UiCaptureSession(*args,segment_max_frames=2,**kwargs)
    with LoopbackFeedbackBridge(port=0) as bridge:
        ctrl=SessionController(tmp_path,backend=b,clock_factory=lambda:c,session_factory=factory,feedback_bridge=bridge)
        assert not ctrl.mark_feedback(1.,event_tag='good_play')
        ctrl.select_target(123);ctrl.start();ctrl.poll();eid=ctrl.session.segment.episode_id
        assert ctrl.mark_feedback(1.,event_tag='good_play')
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:sender.sendto(json.dumps(dict(episode_id=eid,reward=2.,window_ms=4000)).encode(),('127.0.0.1',bridge.port))
        c.t+=50_000_000;ctrl.poll() # queues the first segment
        ctrl.session.drain_seals(wait=True) # feedback attaches only after atomic commit
        assert {e['source'] for e in read_episode_feedback(tmp_path,eid)}=={'hotkey','mod_bridge'}
        c.t+=50_000_000;ctrl.poll();pending=ctrl.session.segment.episode_id
        assert ctrl.mark_feedback(-1.,event_tag='mistake') # window also applies to preceding segment
        assert len(read_episode_feedback(tmp_path,eid))==3
        ctrl.cancel();assert read_episode_feedback(tmp_path,pending)==[] and pending not in ctrl.feedback.pending
        assert not ctrl.mark_feedback(1.,event_tag='good_play')


def test_configurable_feedback_shortcuts_no_os_resources(tmp_path):
    from legamer.ui.native import GlobalHotkeys,parse_feedback_hotkey
    from test_step5 import NativeStub
    class Stub(NativeStub):
        def __init__(self):super().__init__();self.calls=[]
        def RegisterHotKey(self,hwnd,key,mods,vk):self.calls.append((key,mods,vk));return True
    api=Stub();keys=GlobalHotkeys(1,api,good_hotkey='Ctrl+Alt+F9',mistake_hotkey='Ctrl+Alt+M');assert keys.register()
    assert (6,0x4003,0x78) in api.calls and (7,0x4003,ord('M')) in api.calls
    keys.close();assert {6,7}<=set(api.removed)
    api=Stub();keys=GlobalHotkeys(1,api,good_hotkey=None,mistake_hotkey='');keys.register();assert all(i<6 for i,_,_ in api.calls);keys.close()
    with pytest.raises(ValueError):parse_feedback_hotkey('Ctrl+Banana')
    with pytest.raises(ValueError):GlobalHotkeys(1,api,good_hotkey='Ctrl+Shift+F9')
    from legamer.ui.app import TrayApp,IoWorker
    assert inspect.signature(TrayApp).parameters['good_hotkey'].default=='Ctrl+Alt+F9'
    # Real Qt command entry forwards both quality marks to the I/O owner.
    from legamer.ui.state import SessionController
    ctrl=SessionController(tmp_path);calls=[];ctrl.mark_feedback=lambda *a,**kw:calls.append((a,kw))
    worker=IoWorker(ctrl);worker.command('mark_good',None);worker.command('mark_mistake',None)
    assert [a[0] for a,kw in calls]==[1.,-1.]


def test_quality_trainer_neutral_default_masking_and_weighted_gradient(tmp_path):
    import torch
    from legamer.adapters.trainer import MixedGameTrainer,compute_joint_step_loss
    from legamer.adapters.hnets import HNetBCPolicy
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    torch.set_num_threads(1);base,_=setup();policy=HNetBCPolicy(base.lm,max_center_tokens=32)
    root=tmp_path/'game';eid=record(root)
    plain=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,seed=5,drop_prob=0.)
    neutral=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,seed=5,drop_prob=0.,use_quality_weights=True)
    _,s1=plain._next_sample();_,s2=neutral._next_sample();assert s1['decision_ns']==s2['decision_ns'] and s2['quality_weight']==1 and 'quality_weight' not in s1
    signals=pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist();at=signals[2]['decision_ns']
    write_episode_feedback(root,eid,[FeedbackEvent(eid,0,'posthoc',1.,event_tag='episode_summary'),FeedbackEvent(eid,at,'posthoc',-3.)])
    trainer=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,drop_prob=0.,use_quality_weights=True,seed=5)
    assert all(r.tick_index!=2 for r in trainer.mixed.games['game'])
    # Fix RNG selection to a valid earlier anchor: zero-weight future label must also be masked.
    refs=trainer.mixed.games['game'];trainer.mixed.sample=lambda rng:next(r for r in refs if r.tick_index==1)
    _,sample=trainer._next_sample();assert not sample['action_loss_mask'][1] and sample['quality_weight']==2
    row=trainer.train_step();assert np.isfinite(row['loss']) and row['quality_weight']==2 and not row['skipped']
    assert np.isclose(row['loss'],2*row['action_loss']+row['recon_loss'],rtol=1e-5)
    assert not any(p.grad is not None for p in policy.lm.parameters())
    class Dummy:
        vision=object()
        def __init__(self):self.x=torch.tensor(2.,requires_grad=True)
        def loss(self,sample):return {'loss':self.x.square()}
    d=Dummy();weighted=compute_joint_step_loss(d,{},quality_weight=3,recon_weight=0);weighted['loss'].backward();assert d.x.grad==12
    write_episode_feedback(root,eid,[FeedbackEvent(eid,0,'posthoc',-1.,event_tag='episode_summary')])
    with pytest.raises(ValueError,match='excludes all'):MixedGameTrainer(policy,{'game':root},use_quality_weights=True)
