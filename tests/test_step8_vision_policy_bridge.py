import runpy
from pathlib import Path
import numpy as np
import pytest


def setup(mem=0):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    old=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    fixture,s=old(mem,budget=64)
    p=HNetBCPolicy(fixture.lm,num_mem_tokens=mem,max_center_tokens=64,vision_backend='conv_precision')
    s=dict(s,images=np.random.default_rng(71).integers(0,256,(4,3,256,256),dtype=np.uint8))
    return p,s


def test_real_policy_compacts_frames_and_retains_bounded_kv():
    import torch
    p,s=setup();p.eval();packets=[]
    handle=p.vision.register_forward_hook(lambda m,a,o:packets.append(o))
    with torch.no_grad():
        for i in range(16):
            p.features(dict(s,decision_ns=i*50_000_000,frame_ids=(None,None,None,f'f{i}')))
            assert p.session.center_state['count']<=64
    handle.remove()
    assert all(z.tokens.shape==(1,4,64) and z.valid.all() for z in packets)
    assert p.session.center_state['total_count']>64


def test_full_action_path_uses_images_goal_and_has_early_gradients():
    import torch
    p,s=setup();p.train();outputs=[]
    h,state=p.features(s);a=p.action(h,[state])['dx_logits'][:,0];outputs.append(a)
    a.square().mean().backward()
    for weight in [p.vision.encoder[0].weight,p.vision.film.affine.weight,p.vision.query.weight]:
        assert weight.grad is not None and weight.grad.isfinite().all() and weight.grad.abs().sum()>0
    assert all(v.grad is None and not v.requires_grad for v in p.lm.parameters())
    assert not p.lm.training and next(p.lm.parameters()).dtype==torch.float32
    p.eval()
    with torch.no_grad():
        p.reset_memory();h,st=p.features(dict(s,images=np.zeros_like(s['images'])));blank=p.action(h,[st])['dx_logits'][:,0]
        p.reset_memory();h,st=p.features(dict(s,goal_text='Click blue.'));blue=p.action(h,[st])['dx_logits'][:,0]
    assert (a.detach()-blank).abs().max()>1e-6
    assert (a.detach()-blue).abs().max()>1e-6


@pytest.mark.parametrize('key,value,reason',[('episode_id','new','episode_start'),('target_version','new','window_change'),('control_source','user_takeover','user_takeover'),('input_epoch',2,'discontinuity')])
def test_precision_backend_resets_episode_local_state(key,value,reason):
    import torch
    p,s=setup(8);p.eval()
    with torch.no_grad():
        p.features(s)
        changed=dict(s,**{key:value},decision_ns=50_000_000,frame_ids=(None,None,None,'new'),frame_available_ns=(-1,-1,-1,50_000_000))
        p.features(changed)
        assert p.reset_history[-1]==reason and 'f0' not in p._seen
        p.reset_memory();one=p.features(s)[0].clone()
        p.features(dict(s,decision_ns=100_000_000));p.reset_memory();two=p.features(s)[0]
        assert torch.allclose(one,two,atol=1e-6)


def test_heldout_entry_refuses_each_missed_hard_gate():
    import copy
    module=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_step8_memory_ab.py'))
    check=module['require_gate']
    valid={'status':'gate_pass','memory_checks':[{'goals':{'clean':14,'total':14},'memory':{'clean':6,'total':8},'saturation':{'abs_gt5_pct':0.},'diagnostics':{'blank_action_logit_rms':.1}}]}
    check(valid)
    for category,key,value in [('goals','clean',13),('memory','clean',5),('saturation','abs_gt5_pct',5.),('diagnostics','blank_action_logit_rms',0.)]:
        bad=copy.deepcopy(valid);bad['memory_checks'][-1][category][key]=value
        with pytest.raises(ValueError,match='heldout refused'):check(bad)
    with pytest.raises(ValueError,match='heldout refused'):check({'status':'goal_gate_failed'})


def test_amp_overflow_is_recorded_without_parameter_update_and_recovers():
    import torch
    module=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_step8_policy_bridge.py'))
    step=module['safe_step_optimizer'];m=torch.nn.Linear(2,1);opt=torch.optim.SGD(m.parameters(),lr=.1)
    scaler=torch.amp.GradScaler('cpu',init_scale=128);x=torch.ones(1,2)
    before={k:v.clone() for k,v in m.state_dict().items()}
    hook=m.weight.register_hook(lambda g:g*float('inf'))
    scaler.scale(m(x).sum()).backward();assert step(m,opt,scaler)==1
    hook.remove()
    assert all(torch.equal(v,m.state_dict()[k]) for k,v in before.items())
    assert scaler.get_scale()==64
    opt.zero_grad();scaler.scale(m(x).sum()).backward();assert step(m,opt,scaler)==0
    assert all(torch.isfinite(v).all() for v in m.parameters())
    assert not torch.equal(before['weight'],m.weight)
