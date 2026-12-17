"""First-class direct temporal vision and full-context S16 policy boundary."""
import numpy as np
import pytest
from unittest.mock import patch
from legamer.core.action import ActionState, ActionStep, MotionSpec


def policy():
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,CenterSpec,StageSpec
    from hnets.vision_hit import VisionHiTConfig
    from legamer.adapters.hnets import HNetBCPolicy
    torch.set_num_threads(1);torch.manual_seed(110)
    lm=HierarchicalHNetLM(HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gate_rank=16),),center=CenterSpec(dim=64,pattern='GA',head_dim=16,lattice_dim=16,gate_rank=16),n_depth_regs=2,attnres_dyn_rank=8))
    cfg=VisionHiTConfig(t_patch=4,d_lv1=32,d_lv2=48,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,patch_size=32,window_size=2,num_slots=32,n_registers=4,ffn_mult=2.)
    return HNetBCPolicy(lm,architecture='unified_haru',vision_cfg=cfg)


def sample():
    return dict(images=np.random.default_rng(3).integers(0,256,(4,3,256,256),dtype=np.uint8),frame_stack=4,frame_ids=('0','1','2','3'),frame_available_ns=(0,0,0,0),frame_target_versions=('v',)*4,target_version='v',episode_id='ep',goal_text='move left',decision_ns=0,state=ActionState(supported=(True,)*112),
                motion=MotionSpec(),channel_label_mask=((True,)*112,)*4,training_capabilities=(True,)*112)


def test_unified_direct_vision_one_center_and_full_s16_backward():
    import torch
    from legamer.adapters.trainer import compute_joint_step_loss
    p=policy();s=sample();
    import hnets.multimodal_session as owned
    s.update(talk_target_ids=[111,107],target_steps=tuple(ActionStep(str(i),i*50) for i in range(4)),action_loss_mask=np.ones(4,dtype=bool))
    seen=[];hook=p.action.decoder.register_forward_pre_hook(lambda m,a:seen.append(tuple(a[0].shape)))
    with patch.object(owned,'_stream_center',wraps=owned._stream_center) as center:
        out=compute_joint_step_loss(p,s,recon_weight=0.)
        assert center.call_count==1
    out['loss'].backward();hook.remove()
    assert seen==[(1,33,64)] and p.fusion is None and p.session.platon_fusion is None
    assert not any(isinstance(m,torch.nn.GRUCell) for m in p.modules())
    assert p.vision_adapter.slot_order=='row_major' and p.frame_stack==4
    assert p.vision.patch_embed.proj.weight.grad.abs().sum()>0
    assert p.vision_adapter.vis_proj.weight.grad.abs().sum()>0
    assert any(x.grad is not None and x.grad.abs().sum()>0 for x in p.action.decoder.parameters())
    assert p.vision_adapter.text_w2.weight.grad.abs().sum()>0 and p.goal_projection.weight.grad.abs().sum()>0
    assert out['talk_loss'].isfinite() and all(x.grad is None for x in p.lm.parameters())


def test_async_factory_selects_unified_and_real_policy_prewarm(monkeypatch):
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_backends import HNetPolicyBackend
    p=policy().eval();p.generate_talk=True;calls=[]
    def load(cls,path,**kw):calls.append(kw);p.max_talk_bytes=kw['max_talk_bytes'];return p
    monkeypatch.setattr(HNetBCPolicy,'from_checkpoint',classmethod(load))
    backend=HNetPolicyBackend('read-only-test-boundary',device='cpu',generate_talk=True,max_talk_bytes=3)
    s=sample();backend.prewarm(s)
    assert calls[0]['architecture']=='unified_haru' and p.session.revision==0
    chunk=backend.predict_chunk(s,commit_prefix=4)
    assert len(chunk.steps)==4 and p.session.revision==1 and p._last_shared_hidden.shape==(1,33,64)
    assert backend.last_talk is None
    hidden=p._last_shared_hidden;revision=p.session.revision
    backend.after_plan_publish()
    assert p._last_shared_hidden is hidden and p.session.revision==revision
    assert len(backend.last_talk['ids'])==3 and isinstance(backend.last_talk['text'],str)
    backend.close()


def test_goal_intervention_changes_shared_action_state_token():
    import torch
    p=policy().eval();s=sample()
    with torch.no_grad():
        a,_=p.features(s);p.reset_memory();b,_=p.features(dict(s,goal_text='move right'))
    assert torch.equal(a[:,:32],b[:,:32]) and not torch.equal(a[:,-1:],b[:,-1:])


from test_temporal_runtime import FakeCapture,FakePolicy,FakeActuator

class ReadyActuator(FakeActuator):
    def __init__(self,audit,ready,held):
        super().__init__(audit,held=held);ready.set()

class HeldTalkPolicy(FakePolicy):
    def __init__(self,actuator_ready,talk_started,talk_finish):
        super().__init__(delay=.04);self.actuator_ready=actuator_ready;self.talk_started=talk_started;self.talk_finish=talk_finish;self.last_talk=None
    def prewarm(self,sample):
        assert self.actuator_ready.wait(5)
        super().prewarm(sample)
    def after_plan_publish(self):
        self.talk_started.set();assert self.talk_finish.wait(1)
        self.last_talk=dict(ids=[65],text='A')


@pytest.mark.parametrize('stop_during_talk',[False,True])
def test_real_spawn_publishes_action_before_blocked_talk(tmp_path,stop_during_talk):
    import time,multiprocessing as mp
    from legamer.runtime.async_pipeline import AsyncPipeline,AsyncConfig,BackendSpec
    from test_temporal_runtime import _start_ready,_assert_clean
    context=mp.get_context('spawn');act_ready=context.Event();held=context.Event();started=context.Event();finish=context.Event();audit=tmp_path/'audit.json'
    runtime=AsyncPipeline(BackendSpec(FakeCapture),BackendSpec(HeldTalkPolicy,dict(actuator_ready=act_ready,talk_started=started,talk_finish=finish)),BackendSpec(ReadyActuator,dict(audit=str(audit),ready=act_ready,held=held)),config=AsyncConfig(width=8,height=8,horizon=8,join_timeout_s=2.))
    try:
        _start_ready(runtime);assert started.wait(5)
        assert held.wait(.25),'action was withheld until talk completed'
        assert not finish.is_set() and runtime.counters[1]==1
        if stop_during_talk:runtime.stop_event.set()
        finish.set();result=runtime.stop() if stop_during_talk else runtime.wait(.5)
        state=_assert_clean(runtime,result,audit)
        talks=[e for e in result['events'] if e['kind']=='talk'];steps=[e for e in result['events'] if e['kind']=='step']
        if stop_during_talk:assert not talks and result['inferences']==1
        else:
            # The held/finish barrier proves causality; coarse Windows clocks may tie.
            assert talks and steps and steps[0]['at_ns']<=talks[0]['at_ns']
        assert not any(e['kind']=='deadman' for e in result['events'])
        assert any(r['kind']=='down' and r['channel']=='LMB' for r in state['calls'])
    finally:finish.set();runtime.stop()
