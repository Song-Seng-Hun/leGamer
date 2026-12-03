"""Native real-time routing, training and safety regressions."""
import runpy
from pathlib import Path
import pytest

def setup(budget=32):
    return runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy'](budget=budget)

def test_auto_cpu_matches_off_and_native_rolling_survives_eviction():
    import torch
    a,s=setup(8);b,_=setup(8);b.load_state_dict(a.state_dict());a.eval();b.eval();b.realtime_accel='off'
    assert a.realtime_accel=='auto' and a.session.rolling_window
    with torch.no_grad():
        for i in range(5):
            sample=dict(s,decision_ns=i*50_000_000,frame_ids=(None,None,None,f'f{i}'))
            assert a.predict(sample)==b.predict(sample)
            assert torch.equal(a.session.last_hidden,b.session.last_hidden)
            assert a.session.center_state['count']==b.session.center_state['count']<=8
        assert a.session.center_state['total_count']>8
    assert a.session.graph_runner is None and not a.session.accel_active
    assert all(v.dtype==torch.float32 for n,v in a.lm.named_parameters() if 'lattice' in n)

def test_auto_training_and_eval_grad_keep_vision_autograd():
    import torch
    for mode in (True,False):
        p,s=setup();p.train(mode)
        with p.memory_chunk():
            p.features(s);h,_=p.features(dict(s,decision_ns=50_000_000,frame_ids=(None,None,'f0','f1')))
            h.square().mean().backward()
        assert not p.session.accel_active and p.session.graph_runner is None
        assert any(v.grad is not None and v.grad.abs().sum()>0 for v in p.vision.parameters())
        assert not any(v.grad is not None for v in p.lm.parameters())

def test_native_prefix_keeps_future_text_payload_validation():
    import torch
    import legamer.adapters.hnets
    from hnets.action_hnet import ActionHNet,ActionHNetConfig
    from hnets.action_codec import ActionState
    action=ActionHNet(ActionHNetConfig(d_center=64,hidden_dim=32))
    state=ActionState(supported=(False,)*63,text_ready=True,text_focus=True)
    hidden=torch.randn(1,1,64)
    for prefix in (False,True):
        count=[0]
        def later_text(module,args,out):
            tick=count[0];count[0]+=1;return torch.full_like(out,-1 if tick==0 else 1)
        hook=action.decoder.text_head.register_forward_hook(later_text)
        try:
            with torch.no_grad(),pytest.raises(ValueError,match='TEXT_COMMIT selected without prepared payload'):
                action.generate_action_chunk(hidden,[state],commit_prefix=1,first_step_only=prefix)
        finally:hook.remove()

def test_mode_and_device_boundaries_clear_session():
    import torch
    p,s=setup();p.eval()
    with torch.no_grad():p.predict(s)
    assert p.session.center_state is not None
    p.train();assert p.session.center_state is None
    p.eval()
    with torch.no_grad():p.predict(s)
    p.to('cpu');assert p.session.center_state is None and p.session.graph_runner is None
    p.reset_memory();assert p.session.center_state is None


@pytest.mark.skipif(__import__('os').environ.get('LEGAMER_GPU_TEST')!='1',reason='explicit RTX2060 test only')
def test_cuda_checkpoint_replay_and_auto_route_boundaries():
    import torch
    rows=[]
    for enabled in (False,True):
        p,s=setup(8);p.cuda().train();p.session.checkpoint_center=enabled
        with p.memory_chunk(),torch.autocast('cuda',dtype=torch.float16):
            p.features(s);h,_=p.features(dict(s,decision_ns=50_000_000,frame_ids=(None,None,'f0','f1')))
            before=(p.session.revision,p.session.center_state,p.session.last_hidden,list(p.session.tape))
            h.float().square().mean().backward()
            assert p.session.revision==before[0] and p.session.center_state is before[1]
            assert p.session.last_hidden is before[2] and p.session.tape==before[3]
        rows.append((h.detach().cpu(),{n:v.grad.cpu() for n,v in p.named_parameters() if v.grad is not None}))
        assert not p.session.accel_active
    assert torch.equal(rows[0][0],rows[1][0]) and rows[0][1].keys()==rows[1][1].keys()
    for name in rows[0][1]:
        assert torch.isfinite(rows[1][1][name]).all()
        assert torch.allclose(rows[0][1][name],rows[1][1][name],atol=1e-5,rtol=1e-4)
    p.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):p.predict(s)
    from hnets.stream_accel import CenterGraphRunner
    runner=p.session.graph_runner
    assert isinstance(runner,CenterGraphRunner) and runner.entries
    p.reset_memory();assert not runner.entries
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):p.predict(s)
    p.to('cuda');assert not runner.entries and p.session.center_state is None
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):p.predict(s)
    p.train();assert not runner.entries and p.session.center_state is None
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):p.predict(s)
    assert p.session.graph_runner is None
