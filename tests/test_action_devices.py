"""Torch-free wire, actual pen policy, safe host switching; never live input."""
import json,os
from dataclasses import replace
from pathlib import Path
import pytest
from legamer.core.action_devices import *
from legamer.device_actions import *

def test_vendor_identical_and_legacy_wire_roundtrip():
    from legamer.core.codec import encode_chunk,decode_chunk
    from legamer.core.action_v2 import ActionStepV2
    import legamer.core.action_devices as local
    root=Path(os.environ['LEGAMER_HNETS_SOURCE'])
    assert Path(local.__file__).read_bytes()==(root/'hnets/action_devices.py').read_bytes()
    c=ActionChunkV2('k',(ActionStepV2('0',0),),1)
    assert decode_chunk(encode_chunk(c))==c
    old=encode_chunk(c)
    p=PenActionChunk(**dict(vars(c),schema='kbm-pen-v1',pen_steps=(PenValues(.6,pen_in_contact=True,pen_in_range=True),),pen_capabilities=PEN_ENABLED))
    assert decode_chunk(encode_chunk(p))==p and encode_chunk(p.kbm_chunk())==old
    bad=json.loads(encode_chunk(p));bad['pen'][0]['pen_pressure']=2
    with pytest.raises(ValueError):decode_chunk(json.dumps(bad))

def test_native_stubs_and_desktop_pen_refused_before_driver():
    from test_action_v2_execution import setup
    from legamer.core.action_v2 import ActionStepV2
    for device in ('gamepad','vr_6dof'):
        pair=stub_pair(device);assert ActionPairRegistry().validate(pair) is pair
        with pytest.raises(PermissionError):ActionPairRegistry().validate(pair,native=True)
        with pytest.raises(PermissionError):pair.executor.execute(pair.executor.neutral)
    c,b,t,d,m=setup()
    try:
        executor=DesktopExecutor(c)
        p=PenActionChunk('p',(ActionStepV2('0',0),),1,pen_steps=(PenValues(),),pen_capabilities=PEN_ENABLED)
        with pytest.raises(PermissionError):executor.execute(p)
        assert not d.calls and executor.release_all().success
    finally:c.close()

def test_hotswap_host_gate_cleanup_reset_central_epoch_and_cooldown():
    authority=object();central={'sentinel':object()};now=[1000];pairs={d:stub_pair(d) for d in ('gamepad','vr_6dof')}
    c=ActionSwitchCoordinator(pairs.__getitem__,host_authority=authority,allowed_targets=pairs,cooldown_ms=50,clock=lambda:now[0],central_owner=central)
    with pytest.raises(PermissionError):c.system1_signal(2)
    with pytest.raises(PermissionError):c.system2_switch('gamepad',authority=object())
    epoch=c.system2_switch('gamepad',authority=authority)
    pairs['gamepad'].executor.last=GamepadValues((1.,0.,0.,0.));pairs['vr_6dof'].adapter.state='old'
    c.arm_system1(True,authority=authority)
    with pytest.raises(PermissionError,match='cooldown'):c.system1_signal(3)
    assert c.device=='gamepad' and not pairs['gamepad'].executor.is_quiescent()
    now[0]+=50;new=c.system1_signal(3)
    assert new>epoch and pairs['gamepad'].executor.last==GamepadValues() and pairs['vr_6dof'].adapter.state is None
    assert c.central_owner is central and c.state=='active'
    with pytest.raises(PermissionError,match='stale'):c.dispatch(None,epoch=epoch)
    with pytest.raises(NotImplementedError):c.decode(None,epoch=new)
    assert c.state=='stopped'

def test_hotswap_failed_release_and_incoming_validation_stay_stopped():
    from types import SimpleNamespace
    key=object();old=stub_pair('gamepad');new=stub_pair('vr_6dof')
    c=ActionSwitchCoordinator(lambda d:old if d=='gamepad' else new,host_authority=key,allowed_targets=('gamepad','vr_6dof'),cooldown_ms=0)
    e=c.system2_switch('gamepad',authority=key)
    old.executor.release_all=lambda:ReleaseReceipt(False,('left-stick',))
    with pytest.raises(RuntimeError,match='cleanup'):c.system2_switch('vr_6dof',authority=key)
    assert c.device=='gamepad' and c.state=='stopped'
    with pytest.raises(PermissionError):c.dispatch(None,epoch=e)
    old.executor.release_all=lambda:ReleaseReceipt(True)
    new.executor.schema_id='mismatch'
    with pytest.raises(ValueError,match='schema'):c.system2_switch('vr_6dof',authority=key)
    assert c.state=='stopped' and c.device=='gamepad'

def pen_policy():
    from test_align3 import make_policy
    from legamer.adapters.hnets import HNetBCPolicy
    p=make_policy()
    return HNetBCPolicy(p.lm,architecture='unified_platon',action_format='action-v2',vision_cfg=p.vision.cfg,realtime_accel='off',pen_enabled=True)

def test_real_policy_pen_loss_prediction_checkpoint_and_mouse_rejection():
    import torch
    from test_align3 import sample,make_policy
    p=pen_policy();s=sample();v=PenValues(.7,.2,-.1,.3,True,True)
    s.update(pen_state=v.to_dict(),pen_observation_mask=PEN_ENABLED,pen_target_steps=(v.to_dict(),)*4,pen_label_mask=(PEN_ENABLED,)*4)
    out=p.loss(s);out['loss'].backward()
    assert p.action.pen_head.weight.grad.abs().sum()>0
    assert all(x.grad is None for x in p.lm.parameters())
    p.training_capabilities=(True,)*112;payload=p.checkpoint_payload();q=pen_policy();q.load_policy_checkpoint(payload)
    with pytest.raises(ValueError,match='mismatch'):make_policy().load_policy_checkpoint(payload)
    p.eval();q.eval()
    with torch.no_grad():a=p.predict_chunk(s);b=q.predict_chunk(s)
    assert isinstance(a,PenActionChunk) and len(a.pen_steps)==4 and a==b
    with pytest.raises(ValueError,match='pen_enabled'):make_policy().features(s)

def test_actual_desktop_pair_reset_preserves_center_state():
    import torch
    from test_align3 import make_policy,sample
    from test_action_v2_execution import setup
    from legamer.adapters.hnets import HNetBCPolicy
    from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,StageSpec,CenterSpec
    from hnets.vision_hit import VisionHiTConfig
    lm=HierarchicalHNetLM(HierarchicalHNetConfig(stages=(StageSpec(64,head_dim=32),StageSpec(128,head_dim=32)),center=CenterSpec(1024,head_dim=32,lattice_dim=16)))
    vision=VisionHiTConfig(img_size=32,patch_size=8,t_patch=4,d_lv1=64,d_lv2=128,d_lv3=1024,heads_lv1=2,heads_lv2=4,heads_lv3=8,window_size=2,num_slots=32,grouping_mode='fixed',ffn_mult=2)
    p=HNetBCPolicy(lm,architecture='unified_platon',action_format='action-v2',vision_cfg=vision,realtime_accel='off').eval()
    with torch.no_grad():p.predict_chunk(sample())
    center=p._state_bundle['center'];lm=p.lm;old_hand=p._state_bundle['action'];c,b,t,d,m=setup()
    try:
        pair=desktop_pair(p,c);authority=object()
        coordinator=ActionSwitchCoordinator(lambda target:pair,host_authority=authority,allowed_targets=('desktop',),central_owner=p.session)
        coordinator.system2_switch('desktop',authority=authority)
        assert p._state_bundle['center'] is center and p.lm is lm and p._state_bundle['action'] is not old_hand
        assert p._state_bundle['action_remaining']==0
    finally:c.close()


def test_dataset_pen_observation_is_causal_and_masks_padded_labels(tmp_path):
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.dataset.recorder import digest
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.dataset.window import LeGamerWindowDataset
    from test_step3 import FakeClock,FakeBackend
    clock=FakeClock();backend=FakeBackend(clock)
    observer=BufferedInputObserver(123,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
    with CaptureSession(tmp_path,123,backend=backend,clock=clock,observer=observer,action_format='action-v2') as capture:
        origin=clock.t;capture.poll()
        for at in (60,110,160,210):clock.t=origin+at*1_000_000;capture.poll()

    def write_signals(path, table):
        pq.write_table(table, path)
        marker_path=tmp_path/'meta'/'episodes'/path.name
        marker=pq.read_table(marker_path)
        col=marker.schema.get_field_index('assets_json')
        assets=json.loads(marker.column(col)[0].as_py())
        assets[f'signals/{path.name}']=digest(path)
        pq.write_table(marker.set_column(col,marker.schema.field(col),pa.array([json.dumps(assets)])),marker_path)

    value=PenValues(.5,pen_in_contact=True,pen_in_range=True).to_dict()
    for path in (tmp_path/'signals').glob('*.parquet'):
        table = pq.read_table(path)
        pen_json = pa.array([json.dumps(value)] * len(table))
        pen_mask = pa.array([list(PEN_ENABLED)] * len(table))
        for name, column in (
            ('pen_state_json', pen_json), ('pen_state_available_ns', table['decision_ns']),
            ('pen_observation_mask', pen_mask), ('pen_target_json', pen_json), ('pen_label_mask', pen_mask),
        ):
            table = table.append_column(name, column)
        write_signals(path, table)
    data=LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2')
    sample=data[len(data)-1]
    assert sample['pen_state']==value and sample['pen_observation_mask']==PEN_ENABLED
    assert all(not any(mask) for mask,valid in zip(sample['pen_label_mask'],sample['action_loss_mask']) if not valid)
    eid,tick=data.index[0]
    path=tmp_path/'signals'/f'{eid}.parquet'
    table=pq.read_table(path)
    col=table.schema.get_field_index('pen_state_available_ns')
    times=table.column(col).to_pylist()
    times[tick]+=1
    write_signals(path,table.set_column(col,table.schema.field(col),pa.array(times)))
    data=LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2')
    with pytest.raises(ValueError,match='noncausal'):data[0]


def test_reset_failure_and_unlisted_target_do_not_reactivate_dispatch():
    key=object();pair=stub_pair('gamepad')
    c=ActionSwitchCoordinator(lambda target:pair,host_authority=key,allowed_targets=('gamepad',),cooldown_ms=0)
    with pytest.raises(PermissionError,match='whitelist'):c.system2_switch('desktop',authority=key)
    def fail():raise RuntimeError('reset failed')
    pair.adapter.reset=fail
    with pytest.raises(RuntimeError,match='reset failed'):c.system2_switch('gamepad',authority=key)
    assert c.state=='stopped' and c.device is None


def test_unsupported_pen_architecture_rejected_before_checkpoint_or_cuda():
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_backends import HNetPolicyBackend
    for load in (HNetBCPolicy.from_checkpoint,HNetPolicyBackend):
        with pytest.raises(ValueError,match='unified_platon'):load('missing.pt',pen_enabled=True)


def test_device_core_import_is_torch_free():
    import subprocess,sys
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.core.codec,legamer.core.action_devices,legamer.device_actions;assert 'torch' not in sys.modules and 'hnets' not in sys.modules"
    subprocess.run([sys.executable,'-B','-c',code,str(Path(__file__).resolve().parents[1]/'src')],check=True)


def test_desktop_handover_releases_actual_fake_owned_key():
    from types import SimpleNamespace
    from test_action_v2_execution import setup,cmds,chunk
    from legamer.core.action_v2 import ActionStepV2
    c,b,t,d,m=setup()
    try:
        spec=SPECS['desktop']
        adapter=SimpleNamespace(schema_id=spec.schema_id,central_dim=1024,reset=lambda:None)
        desktop=ActionPair(adapter,DesktopExecutor(c),DeviceArtifact('desktop',spec.schema_id,spec.schema_hash,(True,)*112+NO_PEN))
        gamepad=stub_pair('gamepad');key=object()
        coordinator=ActionSwitchCoordinator(lambda target:desktop if target=='desktop' else gamepad,host_authority=key,allowed_targets=('desktop','gamepad'),cooldown_ms=0)
        coordinator.system2_switch('desktop',authority=key)
        assert c.submit(chunk(m,ActionStepV2('hold',0,commands=cmds('F5',1)))) and c.tick()
        assert 'F5' in d.owned
        coordinator.system2_switch('gamepad',authority=key)
        assert not d.owned and not c.pending_cleanup and coordinator.device=='gamepad'
    finally:c.close()


@pytest.mark.parametrize('armed',[False,True])
def test_pen_async_child_refuses_before_ready_in_every_mode(armed):
    import threading,queue
    from types import SimpleNamespace
    from legamer.runtime.async_pipeline import _child
    closed=[];events=queue.Queue();stop=threading.Event();policy_ready=threading.Event()
    backend=SimpleNamespace(policy=SimpleNamespace(pen_enabled=True),close=lambda:closed.append(True))
    spec=SimpleNamespace(create=lambda **kwargs:backend)
    _child('model',spec,None,(),stop,threading.Event(),threading.Event(),events,{},policy_ready=policy_ready,armed=armed)
    rows=list(events.queue)
    assert stop.is_set() and not policy_ready.is_set() and closed==[True]
    assert any(row['kind']=='error' and row['error']=='PermissionError' and 'pen execution' in row['message'] for row in rows)
