"""Real policy/dataset/IPC/actuator v2 route; CPU and fake input only."""
from dataclasses import replace
from unittest.mock import patch
import numpy as np
import pytest


def test_core_import_guards_remain_meaningful_after_explicit_model_import():
    import torch
    from test_import_torch_free import test_core_packages_are_torch_free
    from test_step1 import test_every_module_imports_without_torch
    assert torch is not None
    test_core_packages_are_torch_free();test_every_module_imports_without_torch()


def make_policy():
    from test_unified_haru import policy
    from legamer.adapters.hnets import HNetBCPolicy
    p=policy()
    return HNetBCPolicy(p.lm,architecture='unified_haru',vision_cfg=p.vision.cfg,action_format='action-v2')


def sample():
    from test_unified_haru import sample as old
    from legamer.core.action_v2 import ActionStateV2,ActionStepV2,MotionSpec
    s=old();s['state']=ActionStateV2()
    s.update(action_format='action-v2',ownership_observed=False,motion=MotionSpec(),
        target_steps=tuple(ActionStepV2(str(i),i*50,5.,.3) for i in range(4)),
        action_loss_mask=np.ones(4,dtype=bool),channel_label_mask=((True,)*112,)*4)
    s['training_capabilities']=(True,)*112 # declared fake deployment, not recorder capabilities
    return s


def test_real_unified_v2_one_center_shared_context_and_observation_loss():
    import torch
    p=make_policy();s=sample()
    import hnets.multimodal_session as owned
    from legamer.core.action_v2 import ActionStateV2
    with patch.object(owned,'_stream_center',wraps=owned._stream_center) as center:
        out=p.loss(s)
    out['loss'].backward()
    assert center.call_count==1 and out['central_hidden'].shape==(1,33,64)
    assert out['observed_targets']==448 and not out['commands'].any()
    assert p.action.decoder.residual_head.weight.grad.abs().sum()>0
    assert p.vision.patch_embed.proj.weight.grad.abs().sum()>0 and p.goal_projection.weight.grad.abs().sum()>0
    assert all(x.grad is None for x in p.lm.parameters())
    from legamer.core.codec import ActionState
    with pytest.raises(ValueError,match='format mismatch'):p._state(ActionState())
    from test_unified_haru import policy
    with pytest.raises(ValueError,match='format mismatch'):policy()._state(ActionStateV2())


def test_production_backend_v2_typed_ipc_and_actual_carry(monkeypatch):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_backends import HNetPolicyBackend,SafeActuatorBackend
    from legamer.core.codec import encode_chunk,decode_chunk
    from legamer.core.action_v2 import ActionChunkV2,ActionStepV2
    from test_action_v2_execution import setup
    p=make_policy().eval();s=sample()
    with torch.no_grad():
        d=p.action.decoder;d.xy_head.weight.zero_();d.xy_head.bias.fill_(-20);d.xy_head.bias[40]=20
        d.residual_head.weight.zero_();d.residual_head.bias.copy_(torch.tensor([5.,.3]))
        d.channel_head.weight.zero_();d.channel_head.bias.view(112,4).fill_(-20);d.channel_head.bias.view(112,4)[:,0]=20
    calls=[]
    def load(cls,path,**kw):calls.append(kw);return p
    monkeypatch.setattr(HNetBCPolicy,'from_checkpoint',classmethod(load))
    backend=HNetPolicyBackend('read-only-boundary',device='cpu',action_format='action-v2')
    backend.prewarm(s);chunk=backend.predict_chunk(s,commit_prefix=1)
    assert calls[0]['action_format']=='action-v2' and type(chunk) is ActionChunkV2
    assert type(chunk.steps[0]) is ActionStepV2 and chunk.steps[0].dx==5. and chunk.steps[0].dy==pytest.approx(.3)
    decoded=decode_chunk(encode_chunk(chunk));assert decoded==chunk
    c,b,t,d,m=setup()
    try:
        actuator=object.__new__(SafeActuatorBackend);actuator.controller=c;actuator.binding=c.binding
        assert actuator.execute_step(decoded.steps[0],decoded,start_ms=0) and c.tick()
        assert c.cursor[0]==85 and c.carry[1]==pytest.approx(.3)
        c.stop();assert c.carry==(0.,0.)
    finally:c.close();backend.close()


def test_explicit_fps_policy_preserves_signed_profile_and_requires_manifest():
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.core.action_v2 import ActionStateV2,MotionSpec
    p=make_policy()
    with pytest.raises(ValueError,match='explicit raw-count'):HNetBCPolicy(p.lm,architecture='unified_haru',vision_cfg=p.vision.cfg,action_format='action-v2',action_profile='game_raw_counts')
    motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:fake')
    fps=HNetBCPolicy(p.lm,architecture='unified_haru',vision_cfg=p.vision.cfg,action_format='action-v2',action_profile='game_raw_counts',motion=motion)
    state=fps._state(ActionStateV2(profile='game_raw_counts',cursor_position_valid=False))
    assert state.profile=='game_raw_counts' and not state.cursor_position_valid
    import torch
    fps.eval()
    with torch.no_grad():
        image=torch.as_tensor(sample()['images'],dtype=torch.float32).permute(1,0,2,3).unsqueeze(0)/255
        packet,_=fps.vision.encode_stream_step(image,None,frame_id=0,use_cuda_graph=False)
        decoded=fps.session.step_parallel(packet,state,fps.session.stamp(0),action_motion=fps.motion)
    assert decoded['hidden'].shape==(1,33,64)
    assert decoded['action']['chunks'][0].motion.motion_profile=='GAME_RAW_COUNTS'
    s=sample();s['state']=ActionStateV2()
    del s['training_capabilities']
    with pytest.raises(ValueError,match='independent deployment'):p.loss(s)


@pytest.mark.parametrize('motion_change',[
    {'coordinate_transform_id':'client-physical:different'},
    {'axis_range':(128.,256.)},
    {'motion_profile':'GAME_RAW_COUNTS','motion_unit':'raw_count','coordinate_transform_id':'raw-counts:test'},
])
def test_motion_rejected_before_session_mutation(motion_change):
    from legamer.core.action_v2 import MotionSpec
    p=make_policy();s=sample();before=(p.session.revision,p.session.center_state,p.reset_count)
    s['motion']=replace(MotionSpec(),**motion_change)
    with pytest.raises(ValueError,match='MotionSpec mismatch'):p.loss(s)
    assert (p.session.revision,p.session.center_state,p.reset_count)==before


def test_v2_checkpoint_envelope_roundtrip_cross_format_and_motion(tmp_path):
    import torch
    from test_unified_haru import policy
    p=make_policy();p.training_capabilities=(True,)*63+(False,)*49
    payload=p.checkpoint_payload();file=tmp_path/'v2.pt';torch.save(payload,file)
    assert payload['format']=='legamer-policy-v2' and not any(k.startswith('lm.') for k in payload['learned'])
    restored=make_policy();restored.load_policy_checkpoint(torch.load(file,weights_only=True))
    assert restored.training_capabilities==p.training_capabilities
    assert all(torch.equal(v,restored.learned_state_dict()[k]) for k,v in p.learned_state_dict().items())
    old=policy();raw=old.checkpoint_payload();old.load_policy_checkpoint(raw)
    with pytest.raises(ValueError,match='v1 raw'):old.load_policy_checkpoint(payload)
    with pytest.raises(ValueError,match='v2 policy checkpoint envelope'):p.load_policy_checkpoint(raw)
    changed=dict(payload,metadata=dict(payload['metadata'],motion=dict(payload['metadata']['motion'],coordinate_transform_id='client-physical:wrong')))
    before=p.session.revision
    with pytest.raises(ValueError,match='MotionSpec'):p.load_policy_checkpoint(changed)
    assert p.session.revision==before
    from legamer.adapters.dialogue_trainer import load_joint_checkpoint
    joint=tmp_path/'joint.pt';torch.save(dict(format='legamer-joint-dialogue-v1',learned=raw),joint)
    with pytest.raises(ValueError,match='action format'):load_joint_checkpoint(p,joint)
    from legamer.adapters.rl_finetune import finetune_bc_policy_rl
    with pytest.raises(ValueError,match='v2 RL actor score'):finetune_bc_policy_rl(p,tmp_path,out_dir=tmp_path/'unsupported')


@pytest.mark.parametrize('mode',['v1','haru-v2','platon'])
def test_checkpoint_tensors_are_validated_before_any_weights_are_loaded(mode):
    import torch

    if mode=='v1':
        from test_unified_haru import policy as factory
    elif mode=='platon':
        from test_align3 import make_policy as factory
    else:
        factory=make_policy
    policy=factory()
    policy.training_capabilities=(True,)*112
    tensors=policy.learned_state_dict()
    first,target=[key for key,value in tensors.items() if value.is_floating_point() and value.numel()>1][:2]
    old_first=tensors[first].clone()
    old_lm=next(policy.lm.parameters()).detach().clone()
    reset_count=policy.reset_count
    changed=dict(tensors)
    changed[first]=old_first+1
    frozen_key=next(key for key in policy.state_dict() if key.endswith('lm.embed.weight'))
    assert frozen_key not in tensors
    bad=[
        dict(changed,**{frozen_key:old_lm}),
        {key:value for key,value in changed.items() if key!=target},
        dict(changed,**{target:tensors[target].flatten()[:0]}),
        dict(changed,**{target:torch.full_like(tensors[target],float('nan'))}),
    ]
    wrong_dtype=dict(changed,**{target:tensors[target].double()})
    if mode!='v1':
        bad.append(wrong_dtype)
    for weights in bad:
        with pytest.raises(ValueError,match='checkpoint .*mismatch'):
            policy.load_policy_checkpoint(policy.checkpoint_payload(weights))
        assert torch.equal(policy.state_dict()[first],old_first)
        assert torch.equal(next(policy.lm.parameters()),old_lm)
        assert policy.reset_count==reset_count

    policy.load_policy_checkpoint(policy.checkpoint_payload(wrong_dtype if mode=='v1' else changed))
    assert torch.equal(policy.state_dict()[first],old_first+1)
    assert torch.equal(next(policy.lm.parameters()),old_lm)
    assert policy.reset_count>reset_count


def test_record_to_mixed_trainer_v2_observation_caps_stay_separate(tmp_path):
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.dataset.mixed import filter_idle_ticks,is_active_action
    from legamer.core.action_v2 import ActionStepV2
    from test_step3 import FakeClock,FakeBackend
    clock=FakeClock();backend=FakeBackend(clock)
    observer=BufferedInputObserver(123,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
    with CaptureSession(tmp_path,123,backend=backend,clock=clock,observer=observer,segment_max_frames=100,action_format='action-v2') as capture:
        origin=clock.t;capture.poll();clock.t=origin+60_000_000;observer.emit('down','F5');observer.emit('move',value=(5.,.3));capture.poll()
        clock.t=origin+110_000_000;observer.emit('up','F5');capture.poll()
        clock.t=origin+160_000_000;capture.poll();clock.t=origin+210_000_000;capture.poll()
    p=make_policy()
    with pytest.raises(ValueError,match='explicit training-deployment'):MixedGameTrainer(p,tmp_path)
    trainer=MixedGameTrainer(p,tmp_path,keep_idle_ratio=1.,recon_weight=0.,drop_prob=0.,training_capabilities=(True,)*112)
    assert trainer.action_format=='action-v2' and trainer.mixed.action_format=='action-v2'
    ds=next(iter(trainer.datasets.values()));s=next(ds[i] for i in range(len(ds)) if any(ok and z.dx==5. for ok,z in zip(ds[i]['action_loss_mask'],ds[i]['target_steps'])))
    assert s['ownership_observed'] is False and not any(s['state'].owned) and not any(s['state'].supported)
    assert any(row[63] for row in s['channel_label_mask']) and all(x is None for x in s['actuator_capabilities'])
    s['training_capabilities']=trainer.training_capabilities
    out=p.loss(s);out['loss'].backward()
    assert out['observed_targets']>0 and p.action.decoder.channel_head.weight.grad.abs().sum()>0
    assert not is_active_action(ActionStepV2('idle',0))
    import torch
    checkpoint=trainer.save_checkpoint(tmp_path/'v2-policy.pt')
    assert torch.load(checkpoint,weights_only=True)['format']=='legamer-policy-v2'
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.core.action_v2 import MotionSpec
    other=HNetBCPolicy(p.lm,architecture='unified_haru',vision_cfg=p.vision.cfg,action_format='action-v2',motion=MotionSpec(coordinate_transform_id='client-physical:other'))
    with pytest.raises(ValueError,match='dataset/policy MotionSpec'):MixedGameTrainer(other,tmp_path,training_capabilities=(True,)*112)
    with pytest.raises(ValueError,match='fixed.*axis range'):HNetBCPolicy(p.lm,architecture='unified_haru',vision_cfg=p.vision.cfg,action_format='action-v2',motion=MotionSpec(axis_range=(128.,256.)))
