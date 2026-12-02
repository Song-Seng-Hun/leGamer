"""Regression for the actual adapter-owned decoder condition boundary."""
import runpy
from pathlib import Path

def test_condition_rejects_learned_common_mode_growth_without_clipping_gradient():
    import torch
    from legamer.adapters.hnets import NormalizedCondition
    torch.manual_seed(601);torch.set_num_threads(1)
    layer=NormalizedCondition(128,64)
    with torch.no_grad():layer.weight.copy_(torch.randn_like(layer.weight)*.01+.1)
    x=torch.randn(8,128)*.1+2
    assert (torch.nn.functional.linear(x,layer.weight,layer.bias).abs()>5).float().mean()>.9
    opt=torch.optim.AdamW(layer.parameters(),lr=.01)
    layer.calibrate(x)
    assert torch.allclose(layer.feature_mean,x.mean(0))
    for _ in range(8):
        opt.zero_grad();z=layer(x)
        assert (z.abs()>5).float().mean()<.1 and torch.isfinite(z).all()
        torch.nn.functional.cross_entropy(z.tanh(),torch.arange(8)).backward()
        assert layer.weight.grad.abs().sum()>0 and torch.isfinite(layer.weight.grad).all()
        opt.step()
    assert layer(x).square().mean()<2.25

def test_actual_action_path_keeps_goal_and_state_logit_differences():
    import torch
    from dataclasses import replace
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    p,s=setup();p.eval();values=[]
    def hook(module,inputs,output):values.append(output.detach())
    handle=p.action.decoder.condition.register_forward_hook(hook)
    with torch.no_grad():
        h,state=p.features(s);red=p.action(h,[state])['dx_logits'][:,0]
        p.reset_memory();h,blue_state=p.features(dict(s,goal_text='Click blue.'));blue=p.action(h,[blue_state])['dx_logits'][:,0]
        shifted=p.action(h,[replace(blue_state,cursor_uv=(.2,.8))])['dx_logits'][:,0]
    handle.remove()
    assert (red-blue).abs().max()>1e-5 and (blue-shifted).abs().max()>1e-5
    assert all((z.abs()>5).float().mean()<.1 for z in values)

def test_training_demonstrations_start_at_actual_gate_state_and_keep_labels_separate():
    import numpy as np
    from legamer.envs.synthetic_ui import SyntheticUIEnv
    gate=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_saturation_gate.py'))
    env=SyntheticUIEnv();env.reset(400,'train','click');obs=env.observe()
    first={}
    for sample,target in gate['goal_demonstrations'](400):
        assert 'target_bbox' not in sample and 'target_widget_id' not in sample
        assert all(t<=sample['decision_ns'] for fid,t in zip(sample['frame_ids'],sample['frame_available_ns']) if fid is not None)
        if sample['episode_id'] not in first:first[sample['episode_id']]=sample
    assert len(first)==len(env._widgets)
    assert all(s['state'].cursor_uv==obs.cursor_uv and np.array_equal(s['images'][-1],obs.image) for s in first.values())
    assert len({s['goal_text'] for s in first.values()})==len(env._widgets)

