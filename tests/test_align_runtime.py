"""ALIGN1 actual record/policy/fake actuator and spawn startup authority boundaries."""
from dataclasses import asdict, replace
from pathlib import Path
import json,time
import pytest
from legamer.core.deployment import DeploymentContract,ActuatorSnapshot,format_goal
from legamer.core.action_v2 import ActionStateV2,ActionChunkV2,ActionStepV2,MotionSpec
from legamer.runtime.async_pipeline import AsyncPipeline,AsyncConfig,BackendSpec
from test_temporal_runtime import FakeCapture


@pytest.mark.parametrize('contract', [
    DeploymentContract(),
    DeploymentContract.for_capture(
        'monitor', action_profile='game_raw_counts',
        motion=MotionSpec('GAME_RAW_COUNTS', 'raw_count', (8192, 4096.5), 'raw-counts:게임'),
        capability_limits=(False,) * 112, frame_size=(448, 768),
        spatial_recipe='aspect-letterbox-448x768-v1', recording_encoding='lossless_rgb', recording_crf=0,
    ),
])
def test_deployment_dict_matches_persisted_json(contract):
    legacy_json = json.dumps(asdict(contract))
    exported = contract.to_dict()
    assert json.dumps(exported) == legacy_json
    assert DeploymentContract.from_dict(exported) == contract
    assert isinstance(exported['frame_size'], list)
    assert isinstance(exported['capability_limits'], list)
    assert isinstance(exported['motion']['axis_range'], list)
    exported['frame_size'][0] = 1
    exported['capability_limits'][0] = not exported['capability_limits'][0]
    exported['motion']['axis_range'][0] = 0
    assert contract.to_dict() == json.loads(legacy_json)


class AlignCapture(FakeCapture):
    def __init__(self,deployment_contract=None):super().__init__()

class AlignPolicy:
    def __init__(self,audit='',deployment_contract=None,action_format='action-v2',action_profile='ui_client_px',policy_checkpoint=None,valid=True):
        self.audit=audit;self.action_format=action_format;self.deployment_contract=DeploymentContract.from_dict(deployment_contract);self.validated_artifact=valid
    def prewarm(self,sample):
        assert type(sample['state']) is ActionStateV2 and len(sample['state'].held)==112
        assert sample['state'].cursor_uv[0]==100/1919 and sample['state_valid'] is True
        assert 0<sample['state_sampled_ns']<=time.monotonic_ns()
        Path(self.audit).write_text(json.dumps(dict(prewarmed_ns=time.monotonic_ns(),sampled_ns=sample['state_sampled_ns'])))
    def predict_chunk(self,sample,*,commit_prefix):
        return ActionChunkV2('align',tuple(ActionStepV2(str(i),i*50) for i in range(commit_prefix)),commit_prefix)
    def close(self):pass

class AlignActuator:
    def __init__(self,audit,deployment_contract=None,allow_os_input=False,learned_artifact_ready=False):
        assert not allow_os_input or learned_artifact_ready
        time.sleep(.12);self.audit=audit;Path(audit).write_text('constructed')
    def state(self):return ActionStateV2(width=1920,height=1080,cursor_uv=(100/1919,100/1079),supported=DeploymentContract().capability_limits)
    def execute_step(self,*a,**kw):return True
    def submit_plan(self,*a,**kw):return True
    def tick(self):return True
    def stop(self,reason):pass
    def close(self):return True


def specs(tmp_path,*,armed=False,valid=True):
    c=DeploymentContract();artifact=tmp_path/'artifact';artifact.write_text('fake protected loader boundary')
    return c,BackendSpec('test_align_runtime:AlignCapture',{}),BackendSpec('test_align_runtime:AlignPolicy',dict(audit=str(tmp_path/'model'),action_format='action-v2',action_profile='ui_client_px',policy_checkpoint=str(artifact),valid=valid)),BackendSpec('test_align_runtime:AlignActuator',dict(audit=str(tmp_path/'actuator'),allow_os_input=armed))


def test_spawn_slow112_state_before_prewarm_and_invalid_artifact_before_actuator(tmp_path):
    for armed,valid in ((False,True),(True,False)):
        folder=tmp_path/str(armed);folder.mkdir();c,cap,model,act=specs(folder,armed=armed,valid=valid)
        runtime=AsyncPipeline(cap,model,act,config=AsyncConfig(deployment_contract=c.to_dict()))
        try:
            runtime.start()
            if valid:
                assert runtime.ready.wait(10),'prewarm readiness timeout'
                runtime.wait(.3)
            else:
                assert runtime.stop_event.wait(10),'invalid artifact was not rejected'
        finally:result=runtime.stop()
        if valid:
            proof=json.loads((folder/'model').read_text());assert proof['sampled_ns']<=proof['prewarmed_ns']
            assert result['inferences']>0 and result['cleanup_confirmed']
        else:
            assert not (folder/'actuator').exists() and not (folder/'model').exists()
            assert any(e.get('role')=='model' and e.get('kind')=='error' for e in result['events'])


def test_native_prearm_refusals_and_observed_cursor_seed(monkeypatch,tmp_path):
    from legamer.runtime.async_backends import SafeActuatorBackend
    from legamer.capture.backend import WindowState
    binding=dict(hwnd=123,pid=42,geometry=[1920,1080,50,70],obs_id='host',lease_until_ms=time.monotonic_ns()//1_000_000+10000,action_format='action-v2')
    class Backend:
        state=WindowState(123,42,width=1920,height=1080,origin_x=50,origin_y=70,cursor_x=150,cursor_y=170,cursor_visible=True)
        def status(self,hwnd):return self.state
    monkeypatch.setattr('legamer.capture.backend.Win32Backend',Backend)
    with pytest.raises(ValueError,match='artifact readiness'):SafeActuatorBackend(binding,allow_os_input=True)
    backend=SafeActuatorBackend(binding,deployment_contract=DeploymentContract().to_dict())
    try:
        assert backend.controller.cursor==(100,100) and backend.state().cursor_uv==(100/1919,100/1079) and not any(backend.state().owned)
        owner=backend.controller.backend;before=backend.controller.core.snapshot()
        owner.state=replace(owner.state,cursor_x=250,cursor_visible=False)
        hidden=backend.state();assert not hidden.cursor_visible and not hidden.cursor_position_valid
        owner.state=replace(owner.state,cursor_visible=True)
        assert backend.state().cursor_uv==(200/1919,100/1079)
        assert backend.controller.core.snapshot().held==before.held and backend.controller.core.snapshot().owned==before.owned
        owner.state=replace(owner.state,width=1900)
        with pytest.raises(ValueError,match='geometry'):backend.state()
        owner.state=replace(owner.state,width=1920)
    finally:backend.close()
    c,cap,model,act=specs(tmp_path,armed=True);Path(model.kwargs['policy_checkpoint']).unlink()
    with pytest.raises(ValueError,match='policy_checkpoint'):AsyncPipeline(cap,model,act,config=AsyncConfig(deployment_contract=c.to_dict()))
    for bad in (replace(c,capture_target='monitor',view_transform='monitor-full-v1'),replace(c,frame_size=(128,128)),replace(c,action_profile='game_raw_counts',motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:fake'))):
        with pytest.raises(ValueError):bad.require_native()
    for key,value in (('action_format','action-v1'),('action_profile','game_raw_counts'),('motion',dict(motion_profile='UI_PIXEL',motion_unit='physical_px',axis_range=[128.,256.],coordinate_transform_id='client-physical:identity-v1'))):
        kw=dict(model.kwargs);kw[key]=value
        with pytest.raises(ValueError):AsyncPipeline(cap,BackendSpec(model.factory,kw),replace(act,kwargs=dict(act.kwargs,allow_os_input=False)),config=AsyncConfig(deployment_contract=c.to_dict()))


def test_recorded_v2_h264_recipe_to_policy_codec_and_fake_actuator(tmp_path):
    import torch
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.dataset.window import LeGamerWindowDataset
    from legamer.core.codec import encode_chunk,decode_chunk
    from test_step3 import FakeClock,FakeBackend
    from test_action_v2_head import make_policy
    from test_action_v2_execution import setup
    from legamer.runtime.async_backends import SafeActuatorBackend
    c=DeploymentContract();clock=FakeClock();b=FakeBackend(clock)
    observer=BufferedInputObserver(123,b,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
    with CaptureSession(tmp_path,123,backend=b,clock=clock,observer=observer,action_format='action-v2',goal_text='press W',deployment_contract=c.to_dict(),segment_max_frames=100) as capture:
        origin=clock.t;capture.poll();clock.t=origin+60_000_000;observer.emit('move',value=(5.,.3));observer.emit('down','W');capture.poll()
        for at in (110,160,210):clock.t=origin+at*1000000;capture.poll()
    data=LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2',frame_stack=4)
    s=next(data[i] for i in range(len(data)) if data[i]['action_loss_mask'].any())
    assert s['goal_source']=='user' and s['goal_text'].startswith('[USER]')
    assert not any(s['state'].supported) and s['ownership_observed'] is False
    info=json.loads((tmp_path/'meta/info.json').read_text());assert info['video_profile']=='h264_yuv420p' and info['crf']==20
    p=make_policy().eval();p.bind_deployment_contract(c)
    with torch.no_grad():
        d=p.action.decoder;d.xy_head.weight.zero_();d.xy_head.bias.fill_(-20);d.xy_head.bias[40]=20;d.residual_head.weight.zero_();d.residual_head.bias.copy_(torch.tensor([5.,.3]));d.channel_head.weight.zero_();d.channel_head.bias.view(112,4).fill_(-20);d.channel_head.bias.view(112,4)[:,0]=20
        chunk=p.predict_chunk(s,commit_prefix=1)
    chunk=decode_chunk(encode_chunk(chunk));assert chunk.steps[0].dx==5.
    controller,*_=setup()
    try:
        a=object.__new__(SafeActuatorBackend);a.controller=controller;a.binding=controller.binding
        assert a.execute_step(chunk.steps[0],chunk,start_ms=0) and controller.tick() and controller.cursor[0]==85
    finally:controller.close()
    p.training_capabilities=c.capability_limits;p.successful_updates=1;payload=p.checkpoint_payload()
    restored=make_policy();restored.bind_deployment_contract(c);restored.load_policy_checkpoint(payload);assert restored.artifact_verified
    p.training_capabilities=(False,)+(True,)*111
    with pytest.raises(ValueError,match='equal deployment'):p.checkpoint_payload()
    p.training_capabilities=(False,)*112
    with pytest.raises(ValueError,match='equal deployment'):p.checkpoint_payload()
    forged=dict(payload,metadata=dict(payload['metadata'],training_capabilities=[False]+[True]*111))
    with pytest.raises(ValueError,match='equal deployment'):restored.load_policy_checkpoint(forged)
    wrong=replace(c,capture_target='monitor',view_transform='monitor-full-v1');restored.bind_deployment_contract(wrong);assert not restored.artifact_verified
    with pytest.raises(ValueError):restored.load_policy_checkpoint(payload)
    legacy=make_policy();legacy.training_capabilities=c.capability_limits;old=legacy.checkpoint_payload();old['metadata'].pop('deployment_contract');old['metadata'].pop('successful_updates')
    with pytest.raises(ValueError):p.load_policy_checkpoint(old)
    legacy.load_policy_checkpoint(old);assert not legacy.artifact_verified
    assert format_goal('[SELF] think')==('[SELF] think','self')
    assert format_goal('instruction','sys2')[0].startswith('[SYS2]')


@pytest.mark.parametrize('target',['window','monitor'])
def test_v2_tray_controller_and_cli_expose_same_recording_contract(tmp_path,target):
    from legamer.ui.state import SessionController
    from legamer.capture.input_observer import BufferedInputObserver
    from test_step3 import FakeClock,FakeBackend
    from legamer.dataset.window import LeGamerWindowDataset
    from test_step10b_tray_input_mic import MonitorFake
    clock=FakeClock();backend=MonitorFake(clock);observers=[]
    def factory(handle,backend,clock,*,enabled,monitor_mode,action_format):
        assert action_format=='action-v2'
        observer=BufferedInputObserver(handle,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format=action_format)
        observer.start=lambda:None;observers.append(observer);return observer
    ctrl=SessionController(tmp_path,backend=backend,monitor_backend=backend,clock_factory=lambda:clock,capture_input=True,observer_factory=factory,action_format='action-v2')
    if target=='window':ctrl.select_target(123)
    ctrl.start()
    try:
        origin=clock.t;ctrl.poll();clock.t=origin+60000000;observers[0].emit('down','W');ctrl.poll()
        for at in (110,160,210):clock.t=origin+at*1000000;ctrl.poll()
    finally:ctrl.stop()
    data=LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2',frame_stack=4)
    assert data.deployment_contract==DeploymentContract.for_capture('monitor')
    from legamer.dataset import ReplayEnv,list_episodes
    marker=json.loads(ReplayEnv(tmp_path,list_episodes(tmp_path)[0]).marker['capture_json'])
    assert marker.get('capture_target','window_client')==data.deployment_contract.capture_target
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    for script in ('record_window.py','legamer_tray.py'):
        result=subprocess.run([sys.executable,'-B',str(root/'scripts'/script),'--help'],capture_output=True,text=True)
        assert result.returncode==0 and '--action-format' in result.stdout


@pytest.mark.parametrize('axes', [None, [], [8192, 4096], [0, 256]])
def test_runtime_motion_configuration_matches_model_input(tmp_path, monkeypatch, axes):
    from dataclasses import asdict
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_backends import HNetPolicyBackend

    contract, capture, policy, actuator = specs(tmp_path)
    config = None if axes is None else {'axis_range': axes} if axes else {}

    def inspect_motion(*args, motion, **kwargs):
        if config is None:
            assert motion is None
        else:
            assert asdict(motion) == asdict(contract.motion)
        raise LookupError('reached model boundary')

    monkeypatch.setattr(HNetBCPolicy, 'from_checkpoint', inspect_motion)
    policy = replace(policy, kwargs=dict(policy.kwargs, motion=config))
    if axes == [0, 256]:
        with pytest.raises(ValueError):
            AsyncPipeline(capture, policy, actuator, config=AsyncConfig(deployment_contract=contract.to_dict()))
        with pytest.raises(ValueError):
            HNetPolicyBackend('fake', device='cpu', motion=config)
        return

    if axes:
        contract = replace(contract, motion=MotionSpec(axis_range=tuple(axes)))
    runtime = AsyncPipeline(capture, policy, actuator, config=AsyncConfig(deployment_contract=contract.to_dict()))
    try:
        with pytest.raises(LookupError, match='reached model boundary'):
            HNetPolicyBackend('fake', device='cpu', motion=runtime.specs['model'].kwargs['motion'])
    finally:
        runtime.stop()


def test_cuda_debug_diagnostic_preserves_caller_and_legacy_missing_state(monkeypatch):
    from legamer.runtime.async_backends import HNetPolicyBackend
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_pipeline import SharedLatest,_read_state
    import multiprocessing as mp,os
    def reject(*a,**kw):raise RuntimeError('stop before any CUDA use')
    monkeypatch.setattr(HNetBCPolicy,'from_checkpoint',reject);monkeypatch.setenv('CUDA_LAUNCH_BLOCKING','1')
    with pytest.warns(RuntimeWarning,match='CUDA_LAUNCH_BLOCKING=1'):
        with pytest.raises(RuntimeError,match='stop before'):HNetPolicyBackend('fake',device='cuda')
    assert os.environ['CUDA_LAUNCH_BLOCKING']=='1'
    slot=SharedLatest(65536,mp.get_context('spawn'))
    try:
        assert _read_state(slot) is None
        from dataclasses import asdict
        slot.write(json.dumps(dict(state=asdict(ActionStateV2()))).encode())
        with pytest.raises(ValueError,match='timestamped'):_read_state(slot)
    finally:slot.close(unlink=True)


def test_supported_authority_is_not_a_neural_input():
    import torch
    from test_action_v2_head import make_policy
    p=make_policy().eval();central=torch.randn(1,33,p.action.cfg.d_center)
    off=ActionStateV2();on=replace(off,supported=DeploymentContract().capability_limits)
    with torch.no_grad():
        d=p.action.decoder;d.channel_head.weight.zero_();bias=d.channel_head.bias.view(112,4);bias.fill_(-20);bias[:,0]=20
        from legamer.core.action_registry import CHANNELS_V2
        w=CHANNELS_V2.index('W');bias[w,0]=-20;bias[w,1]=30
        a=p.action(central,[p._state(off)]);b=p.action(central,[p._state(on)])
    for key in ('coarse_logits','residual','unclamped_motion','raw_channel_logits','hidden','wheel_logits','text_commit_gate'):
        assert torch.equal(a[key],b[key]),key
    assert not a['commands'].any() and b['commands'][0,0,w]==1


def test_actual_tiny_backend_artifact_load_and_source_curriculum(tmp_path):
    import torch
    import pickle
    from unittest.mock import patch
    from dataclasses import asdict
    from test_action_v2_head import make_policy,sample
    from legamer.runtime.async_backends import HNetPolicyBackend
    from legamer.adapters.trainer import apply_condition_dropout
    c=DeploymentContract();p=make_policy().eval();p.bind_deployment_contract(c);p.training_capabilities=c.capability_limits;p.successful_updates=1
    lm=tmp_path/'tiny-lm.pt';policy=tmp_path/'tiny-policy.pt'
    torch.save(dict(config=asdict(p.lm.cfg),model=p.lm.state_dict(),step=0),lm);torch.save(p.checkpoint_payload(),policy)
    backend=HNetPolicyBackend(lm,device='cpu',vision_config=asdict(p.vision.cfg),policy_checkpoint=policy,action_format='action-v2',deployment_contract=c.to_dict())
    try:
        assert backend.validated_artifact and backend.policy.artifact_verified
        s=sample();s['deployment_contract']=c.to_dict();s['goal_source']='user'
        with patch.object(DeploymentContract,'from_dict',wraps=DeploymentContract.from_dict) as parse:
            backend.prewarm(s)
            assert backend.predict_chunk(s,commit_prefix=1).action_format=='action-v2'
            assert not parse.called
        assert s['deployment_contract']==c.to_dict()
        wrong=c.to_dict();wrong['capability_limits']=[int(value) for value in c.capability_limits]
        assert wrong==s['deployment_contract']
        with pytest.raises(ValueError,match='capability limits'):
            backend.predict_chunk(dict(s,deployment_contract=wrong),commit_prefix=1)
        with pytest.raises(ValueError,match='deployment contract mismatch'):
            backend.prewarm(dict(s,deployment_contract=replace(c,recording_crf=21).to_dict()))
    finally:backend.close()
    assert apply_condition_dropout('legacy',drop_prob=0)=='[SYS2] legacy'
    assert apply_condition_dropout('[USER] move',drop_prob=0)=='[USER] move'
    assert apply_condition_dropout('[USER] move',stage='thinking',drop_prob=0)=='[SELF] move'
    raw=c.to_dict();raw['frame_size']=tuple(raw['frame_size']);raw['capability_limits']=tuple(raw['capability_limits']);raw['motion']['axis_range']=tuple(raw['motion']['axis_range'])
    config=AsyncConfig(deployment_contract=raw)
    assert config.deployment_contract==c.to_dict()
    restored=pickle.loads(pickle.dumps(config))
    assert restored.checked_deployment==c
    assert restored.deployment_contract==c.to_dict()


@pytest.mark.parametrize('case', ['warmup_format', 'expired', 'one_ns_before_expiry'])
def test_model_loop_keeps_warmup_format_and_live_expiry_boundaries(monkeypatch, case):
    from threading import Event
    from types import SimpleNamespace
    from legamer.core.codec import ActionState
    from legamer.runtime import async_pipeline as owned

    now = 1_000_000_000
    max_age = 60_000_000
    age = max_age - int(case == 'one_ns_before_expiry')
    state = ActionState() if case == 'warmup_format' else ActionStateV2()
    snapshot = ActuatorSnapshot(state, now - age)
    stop, ready = Event(), Event()
    calls = []

    def prewarm(sample):
        calls.append('prewarm')

    def predict(sample, **kwargs):
        calls.append('predict')
        assert sample['state_sampled_ns'] == now - age
        stop.set()

    backend = SimpleNamespace(action_format='action-v2', prewarm=prewarm, predict_chunk=predict)
    frames = SimpleNamespace(read=lambda *a, **kw: (1, dict(decision_ns=now, frame_capture_ns=(now,))))
    monkeypatch.setattr(owned, '_read_state', lambda _: snapshot)
    monkeypatch.setattr(owned, '_instruction', lambda *a: dict(goal_text='', goal_source=None, instruction_version=0))
    monkeypatch.setattr(owned, 'time', SimpleNamespace(monotonic_ns=lambda: now))
    args = (backend, AsyncConfig(width=8, height=8, deadman_ms=60), (frames, None, None, None),
            stop, ready, SimpleNamespace(put_nowait=lambda _: None), [0]*4)

    if case == 'warmup_format':
        with pytest.raises(ValueError, match='initial actuator typed format mismatch'):
            owned._model_loop(*args)
        assert calls == [] and not ready.is_set()
    elif case == 'expired':
        with pytest.raises(ValueError, match='stale actuator state'):
            owned._model_loop(*args)
        assert calls == ['prewarm'] and ready.is_set()
    else:
        owned._model_loop(*args)
        assert calls == ['prewarm', 'predict'] and ready.is_set()


def test_transient_state_contention_retries_without_fabricated_state(monkeypatch):
    import numpy as np,multiprocessing as mp
    from types import SimpleNamespace
    import legamer.runtime.async_pipeline as owned
    from legamer.runtime.instruction_slot import InstructionSlot
    from legamer.core.frame_stack import RecentFrameStack
    now=time.monotonic_ns();clip=RecentFrameStack(frame_size=(8,8)).push(np.zeros((3,8,8),dtype=np.uint8),capture_ns=now,available_ns=now,frame_seq=0)
    packet=dict(clip,frame_seq=0,capture_ts_ns=now,dt_ms=50,deployment_contract=None)
    class Slot:
        def read(self,*a,clip_cache=None):return (1,packet)
    class Backend:
        def prewarm(self,sample):pass
        def predict_chunk(self,sample,**kw):stop.set();self.called=True
    stop=owned.SharedSignal(mp.get_context('spawn'));ready=owned.SharedSignal(mp.get_context('spawn'));backend=Backend();backend.called=False
    snap=ActuatorSnapshot(ActionStateV2(),now);reads=iter((snap,None,snap))
    monkeypatch.setattr(owned,'_read_state',lambda slot:next(reads))
    class Events:
        def put_nowait(self,event):pass
    instruction=json.dumps(InstructionSlot().snapshot(now)).encode()
    slots=(Slot(),None,None,SimpleNamespace(read=lambda:(1,instruction)))
    owned._model_loop(backend,AsyncConfig(width=8,height=8),slots,stop,ready,Events(),[0]*4)
    assert backend.called
