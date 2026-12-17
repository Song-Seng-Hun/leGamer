"""Optional evaluator data, loopback parsing, lifecycle and quality-weighted BC gates."""
import os,sys,json,subprocess,hashlib,socket,runpy,inspect
from dataclasses import asdict
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
import pytest
from legamer.dataset.feedback import FeedbackEvent,write_episode_feedback,read_episode_feedback,compute_tick_weights
from legamer.runtime.feedback_bridge import ANTI_CHEAT_NOTICE,LoopbackFeedbackBridge,parse_feedback_json_line,read_feedback_jsonl


def record(root, *, tail_frames=0):
    from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
    from legamer.dataset.recorder import EpisodeRecorder
    env=SyntheticUIEnv();env.reset(133,'train','click')
    with EpisodeRecorder(root,env) as rec:
        OracleRelativePolicy().run(env,on_events=rec.record_events)
        if tail_frames:
            from legamer.core.codec import Event
            at=rec.raw[-1].occurred_ns//1_000_000
            for offset in range(1,tail_frames+1):
                rec.record_events((Event(at+offset*50,'move',value=(0,0)),))
        eid=rec.finalize()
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


def test_recording_feedback_window_boundary_and_unordered_commits(tmp_path):
    from types import SimpleNamespace
    from legamer.ui.state import SessionController, TrayStatus

    ctrl = SessionController(tmp_path)
    ctrl.status = TrayStatus.RECORDING
    now = 10_000_000_000
    ctrl.session = SimpleNamespace(clock=SimpleNamespace(now_ns=lambda: now), segment=None)
    events = []
    ctrl.feedback = SimpleNamespace(add=events.append, flush=lambda root: None)
    ctrl._feedback_start(tmp_path)

    def commit(eid, end):
        ctrl._feedback_committed(SimpleNamespace(
            episode_id=eid, meta=SimpleNamespace(start_ns=end - 1),
            frames=[{'available_ns': end}],
        ))

    commit('old', 5_999_999_999)
    commit('at_cutoff', 6_000_000_000)
    commit('recent', 9_000_000_000)
    ctrl.session.segment = SimpleNamespace(episode_id='active', meta=SimpleNamespace(start_ns=now))
    assert ctrl.mark_feedback(1., event_tag='good_play')
    assert [event.episode_id for event in events] == ['at_cutoff', 'recent', 'active']
    assert [eid for eid, _, _ in ctrl.feedback_segments] == ['old', 'at_cutoff', 'recent']

    events.clear()
    commit('out_of_order', 8_000_000_000)
    assert ctrl.mark_feedback(-1., event_tag='mistake', window_ms=5000)
    assert [event.episode_id for event in events] == ['old', 'at_cutoff', 'recent', 'out_of_order', 'active']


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


def test_quality_trainer_neutral_default_masking_and_weighted_gradient(tmp_path, monkeypatch):
    from legamer.dataset import feedback
    import torch
    from legamer.adapters.trainer import MixedGameTrainer,compute_joint_step_loss
    from legamer.adapters.hnets import HNetBCPolicy
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    torch.set_num_threads(1);base,_=setup();policy=HNetBCPolicy(base.lm,max_center_tokens=32)
    policy.training_capabilities = base.training_capabilities
    root=tmp_path/'game';eid=record(root, tail_frames=4)
    plain=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,seed=5,drop_prob=0.)
    neutral=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,seed=5,drop_prob=0.,use_quality_weights=True)
    _,s1=plain._next_sample();_,s2=neutral._next_sample();assert s1['decision_ns']==s2['decision_ns'] and s2['quality_weight']==1 and 'quality_weight' not in s1
    signals=pq.read_table(root/'signals'/f'{eid}.parquet').to_pylist();at=signals[2]['decision_ns']
    write_episode_feedback(root,eid,[FeedbackEvent(eid,0,'posthoc',1.,event_tag='episode_summary'),FeedbackEvent(eid,at,'posthoc',-3.)])
    options = dict(keep_idle_ratio=1., drop_prob=0., use_quality_weights=True, seed=5)
    from legamer.adapters import trainer as trainer_module

    def scalar_filter(ds, refs, weights):
        class ScalarTrainer:
            quality_weights = {'game': weights}

        return [ref for ref in refs
                if (first := ds.first_train_action(ref.episode_id, ref.tick_index)) < ds.horizon
                and MixedGameTrainer._feedback_weights(ScalarTrainer, ref, ref.decision_ns, first+1)[first] > 0]

    with monkeypatch.context() as scoped:
        scoped.setattr(trainer_module, '_quality_training_refs', scalar_filter)
        baseline = MixedGameTrainer(policy, {'game': root}, **options)
    monkeypatch.setattr(feedback, '_RANGE_CACHE_MIN_BYTES', 1)
    MixedGameTrainer(policy, {'game': root}, **options)  # Populate real startup cache.
    assert (root/'.feedback-range-cache'/f'{eid}.arrow').exists()
    trainer = MixedGameTrainer(policy, {'game': root}, **options)
    assert trainer.mixed.games == baseline.mixed.games
    for _ in range(20):
        a = baseline.mixed.sample(baseline.rng)
        b = trainer.mixed.sample(trainer.rng)
        assert (a.episode_id, a.tick_index) == (b.episode_id, b.tick_index)
    np.testing.assert_array_equal(baseline.quality_weights['game'][eid][0], trainer.quality_weights['game'][eid][0])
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


def test_quality_tick_filter_uses_first_executable_slot_on_aligned_timeline():
    from types import SimpleNamespace
    from legamer.adapters.trainer import MixedGameTrainer, _quality_training_refs
    from legamer.core.frame_stack import FRAME_PERIOD_NS
    from legamer.dataset.window import LeGamerWindowDataset

    offsets = np.array([[0, 4], [2, 4], [4, 4], [3, 4], [1, 4]], dtype=np.uint8)
    times = np.arange(12, dtype=np.int64) * FRAME_PERIOD_NS
    weights = np.ones(len(times), dtype=np.float32)
    weights[[2, 8]] = 0.0
    dataset = object.__new__(LeGamerWindowDataset)
    dataset.first_action_index = 1
    dataset.horizon = 4
    dataset.episodes = {'aligned': dict(replay_action_windows=offsets)}
    refs = [SimpleNamespace(game='game', episode_id='aligned', tick_index=tick, decision_ns=at)
            for tick, at in enumerate(times[:len(offsets)] + 1)]
    trainer = SimpleNamespace(quality_weights={'game': {'aligned': (weights, times)}})
    expected = [ref for ref in refs
                if (first := dataset.first_train_action(ref.episode_id, ref.tick_index)) < dataset.horizon
                and MixedGameTrainer._feedback_weights(trainer, ref, ref.decision_ns, first+1)[first] > 0]
    assert [ref.tick_index for ref in expected] == [1, 3, 4]
    assert _quality_training_refs(dataset, refs, trainer.quality_weights['game']) == expected


def test_quality_range_cache_reuses_mapping_and_invalidates_exact_inputs(tmp_path, monkeypatch):
    from legamer.dataset import feedback

    eid = 'e'
    marker = tmp_path/'meta/episodes'/f'{eid}.parquet'
    marker.parent.mkdir(parents=True)
    marker.touch()
    events = [
        FeedbackEvent(eid, 0, 'posthoc', .5, outcome='win', event_tag='episode_summary'),
        FeedbackEvent(eid, 100_000_000, 'hotkey', -.8, window_ms=50),
        FeedbackEvent(eid, 50_000_000, 'hotkey', .2, window_ms=50, outcome='loss'),
        FeedbackEvent(eid, 0, 'posthoc', .0, outcome='loss', event_tag='episode_summary'),
        FeedbackEvent(eid, 0, 'posthoc', .2, outcome='win', event_tag='episode_summary'),
    ]
    write_episode_feedback(tmp_path, eid, events)
    signals = [{'decision_ns': ns} for ns in (0, 50_000_000, 50_000_000, 100_000_000, 150_000_000)]
    monkeypatch.setattr(feedback, '_RANGE_CACHE_MIN_BYTES', 1)

    def compare(rows, **settings):
        expected = compute_tick_weights(rows, events, **settings)
        found = feedback.episode_tick_weights(tmp_path, eid, rows, **settings)
        np.testing.assert_array_equal(found, expected)

    compare(signals)
    alternatives = dict(outcome_loss_weight=.4, positive_gain=2., max_weight=1.25, exclude_negative=False)
    expected = compute_tick_weights(signals, events, **alternatives)
    with monkeypatch.context() as warm:
        def unexpected(*args):
            pytest.fail('warm range cache reparsed the feedback sidecar')
        warm.setattr(feedback, '_read_feedback_events', unexpected)
        np.testing.assert_array_equal(feedback.episode_tick_weights(tmp_path, eid, signals, **alternatives), expected)

    layout = [dict(decision_ns=ns) for ns in (1, 50_000_000, 75_000_000, 100_000_000, 160_000_000)]
    compare(layout, **alternatives)
    compare(list(reversed(layout)), **alternatives)
    events[1] = FeedbackEvent(eid, 100_000_000, 'hotkey', 2., window_ms=100)
    write_episode_feedback(tmp_path, eid, events)
    compare(layout, **alternatives)
    cache = tmp_path/'.feedback-range-cache'/f'{eid}.arrow'
    cache.write_bytes(b'broken')
    compare(layout, **alternatives)
    (tmp_path/'feedback'/f'{eid}.parquet').write_bytes(b'not parquet')
    with pytest.raises(ValueError):
        feedback.episode_tick_weights(tmp_path, eid, layout, **alternatives)


def test_feedback_port_round_trip_settings_and_score(tmp_path):
    import os
    os.environ.setdefault('QT_QPA_PLATFORM', 'offscreen')
    from PySide6.QtWidgets import QApplication
    from legamer.ui.prefs import RecordingPrefs
    from legamer.ui.score_hud import ScoreOverlay
    from legamer.ui.settings_dialog import SettingsDialog

    application = QApplication.instance() or QApplication([])
    prefs = RecordingPrefs()
    assert prefs.feedback_bridge_port is None
    prefs.set_feedback_bridge_port(17845)
    path = tmp_path/'prefs.json'
    prefs.save(path)
    saved = RecordingPrefs.load(path)
    assert saved.effective_feedback_bridge_port() == 17845
    assert saved.effective_feedback_bridge_port(17846) == 17846
    assert saved.feedback_bridge_port == 17845
    dialog = SettingsDialog()
    seen = []
    dialog.feedback_port_chosen.connect(seen.append)
    dialog.feedback_port.setValue(17846)
    dialog.save_feedback_port()
    dialog.feedback_port.setValue(0)
    dialog.save_feedback_port()
    assert seen == [17846, None]
    score = ScoreOverlay(clock=lambda: 100)
    score.reading = {'event_count': 1, 'score': 21, 'reward': 1.}
    assert score.live() and score.primary_runs()[0][0] == '21'
    score.close()
    dialog.close()
