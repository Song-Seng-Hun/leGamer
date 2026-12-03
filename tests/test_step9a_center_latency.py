"""Step9A risks: prefix truncation changes action/safety; graph used with gradients."""
import runpy
from pathlib import Path
from dataclasses import replace
import pytest

def test_first_action_matches_native_prefix_with_held_pending_and_supported_masks():
    import torch
    import legamer.adapters.hnets  # Initializes the explicit local source boundary.
    from hnets.action_hnet import ActionHNet,ActionHNetConfig,ActionTrajectoryDecoder
    from hnets.action_codec import ActionState
    from legamer.adapters.center_inference import first_action,_FirstDecoder
    torch.manual_seed(19)
    action=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32,horizon=4)).eval()
    for i in (0,1,2):
        supported=(True,)*63
        held=tuple(j in (i,i+1) for j in range(63));pending=tuple(j==i+1 for j in range(63))
        st=ActionState(supported=supported,held=held,owned=held,pending_tap=pending)
        h=torch.randn(1,1,64)
        with torch.no_grad():
            full=action.generate_action_chunk(h,[st],commit_prefix=1)['chunks'][0].steps[0]
            fast=first_action(action,h,st)
            assert fast==full
            # The future autoregressive steps cannot affect t0 logits or state.
            out=action(h,[st]);short=ActionTrajectoryDecoder.forward(_FirstDecoder(action.decoder),h,action.state_encoder([st]),[st])
            for name in ('dx_logits','dy_logits','channel_logits','commands','cursor_after','feasible'):
                assert torch.equal(out[name][:,:1],short[name])
            saved=action.decoder.step_embedding.weight[1:].clone()
            action.decoder.step_embedding.weight[1:].add_(100.)
            assert first_action(action,h,st)==fast
            action.decoder.step_embedding.weight[1:].copy_(saved)
    assert action.cfg.horizon==4 and action.decoder.cfg.horizon==4

def test_policy_first_action_opt_in_preserves_defaults_and_evicted_session():
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    a,s=setup(budget=8);b,_=setup(budget=8);b.load_state_dict(a.state_dict());a.eval();b.eval();b.first_action_only=True
    assert not a.first_action_only and not a.session.center_cuda_graph
    with torch.no_grad():
        for i in range(5):
            sample=dict(s,decision_ns=i*50_000_000,frame_ids=(None,None,None,f'f{i}'))
            assert a.predict(sample)==b.predict(sample)
            assert torch.equal(a.session.last_hidden,b.session.last_hidden)
            assert a.session.center_state['count']==b.session.center_state['count']<=8
            assert a.session.center_state['total_count']==b.session.center_state['total_count']
        assert a.session.center_state['total_count']>8
    assert all(p.dtype==torch.float32 for n,p in b.lm.named_parameters() if 'lattice' in n)

def test_cuda_graph_explicitly_refuses_cpu_and_autograd():
    import torch
    from legamer.adapters.center_inference import GraphCenter
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    p,_=setup();runner=GraphCenter(256);x=torch.randn(1,1,64)
    with torch.no_grad(),pytest.raises(RuntimeError,match='CUDA, eval and no_grad'):
        runner(p.session.center,x,None,torch.tensor([[0]]),1.)
    assert not runner.blocks

def test_first_action_preserves_native_later_text_commit_validation():
    import torch
    import legamer.adapters.hnets
    from hnets.action_hnet import ActionHNet,ActionHNetConfig
    from hnets.action_codec import ActionState
    from legamer.adapters.center_inference import first_action
    action=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32))
    state=ActionState(supported=(False,)*63,text_ready=True,text_focus=True)
    hidden=torch.randn(1,1,64)
    for call in (lambda:action.generate_action_chunk(hidden,[state],commit_prefix=1),lambda:first_action(action,hidden,state)):
        count=[0]
        def later_text(module,args,out):
            tick=count[0];count[0]+=1;return torch.full_like(out,-1 if tick==0 else 1)
        hook=action.decoder.text_head.register_forward_hook(later_text)
        try:
            with torch.no_grad(),pytest.raises(ValueError,match='TEXT_COMMIT selected without prepared payload'):call()
        finally:hook.remove()
