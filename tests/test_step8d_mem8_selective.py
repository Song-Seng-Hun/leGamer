"""Selective mode risks: slot synchronization, saturated writes, hard addresses.
Post-center causality/lifecycle and three-backend compatibility remain required.
"""
import runpy,copy,sys,subprocess,importlib.util
from pathlib import Path
import pytest,numpy as np

def setup(mem=8):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    fixture,s=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']()
    torch.manual_seed(118)
    p=HNetBCPolicy(fixture.lm,vision_backend='hit_precision',num_mem_tokens=mem,mem_placement='post_center',mem_write_mode='selective').eval()
    s=dict(s,images=np.random.default_rng(8).integers(0,256,(4,3,256,256),dtype=np.uint8));return p,s
def sequence(s):return [dict(s,decision_ns=i*50_000_000,frame_ids=(None,None,None,f'f{i}')) for i in range(3)]

def test_selective_zero_gate_and_open_gate_cached_live_exact():
    import torch
    a,s=setup(0);b,_=setup();load=b.load_state_dict(a.state_dict(),strict=False)
    assert not load.unexpected_keys and all(k.startswith('memory.') for k in load.missing_keys)
    base=[]
    with torch.no_grad():
        for sample in sequence(s):
            h,st=a.features(sample);g,gt=b.features(sample);base.append(h)
            assert torch.equal(h,g)
            x=a.action(h,[st]);y=b.action(g,[gt]);assert torch.equal(x['dx_logits'],y['dx_logits']) and torch.equal(x['channel_logits'],y['channel_logits'])
        b.memory.read_scale.fill_(.2);b.reset_memory();live=[b.features(sample)[0] for sample in sequence(s)];b.reset_memory()
        for h,g in zip(base,live):assert torch.equal(b.read_write_memory(h),g)

def test_selective_slots_stay_distinct_without_saturation_or_hard_initial_attention():
    import torch
    p,s=setup();m=p.memory;address=m.slot_address.detach().clone();state=m.reset_state();weights=[];pre=[]
    original=m._slot_weights
    m._slot_weights=lambda *a,**k:(weights.append(original(*a,**k)) or weights[-1])
    handle=m.write_norm.register_forward_hook(lambda mod,args,out:pre.append(out.detach()))
    h=torch.randn(1,1,64)
    with torch.no_grad():
        for i in range(16):
            m.read(h,state);state=m.write(h,state)
            if i in (3,15):
                u=torch.nn.functional.normalize(state[0],dim=-1);c=u@u.T;mask=~torch.eye(8,dtype=torch.bool)
                assert c[mask].abs().mean()<.95 and state.std(1,unbiased=False).mean()>1e-4
    assert all(w.max()<.9 for w in weights[:2])
    x=torch.cat([v.flatten() for v in pre]);assert (x.abs()>5).float().mean()<.05
    assert torch.equal(address,m.slot_address)
    handle.remove()

def test_selective_current_write_only_changes_next_read():
    import torch
    a,s=setup();b,_=setup();b.load_state_dict(a.state_dict())
    with torch.no_grad():a.memory.read_scale.fill_(.2);b.memory.read_scale.fill_(.2)
    a.reset_memory();b.reset_memory();old=b.memory.write;b.memory.write=lambda h,st:old(h,st)+torch.linspace(-3,2,64)[None,None]
    h=torch.randn(1,1,64)
    assert torch.equal(a.read_write_memory(h),b.read_write_memory(h))
    assert not torch.equal(a.read_write_memory(h),b.read_write_memory(h))

@pytest.mark.parametrize('key,value,reason',[('episode_id','new','episode_start'),('target_version','new','window_change'),('control_source','user_takeover','user_takeover'),('input_epoch',2,'discontinuity')])
def test_selective_lifecycle_starts_with_fresh_slots(key,value,reason):
    import torch
    p,s=setup();states=[];old=p.memory.read
    p.memory.read=lambda h,st:(states.append(st.detach().clone()) or old(h,st))
    with torch.no_grad():
        p.features(s);p.features(dict(s,**{key:value},decision_ns=50_000_000,frame_ids=(None,None,None,'new'),frame_available_ns=(-1,-1,-1,50_000_000)))
    assert p.reset_history[-1]==reason and 'f0' not in p._seen and torch.equal(states[-1],p.memory.initial[None])

def test_selective_goal_gradient_reaches_addresses_and_write_path():
    import torch
    p,s=setup();p.requires_grad_(False);p.memory.requires_grad_(True);p.action.decoder.requires_grad_(True)
    with torch.no_grad():p.memory.read_scale.fill_(.1)
    p.reset_memory();st=p._state(s['state']);loss=0
    for _ in range(4):loss=loss+p.action(p.read_write_memory(torch.randn(1,1,64)),[st])['dx_logits'].square().mean()
    loss.backward()
    for v in (p.memory.slot_address,p.memory.write_query.weight,p.memory.write_key.weight,p.memory.down.weight,p.memory.up.weight,p.memory.gate.weight,p.memory.read_scale,p.action.decoder.condition.weight):
        assert v.grad is not None and v.grad.isfinite().all() and v.grad.abs().sum()>0

@pytest.mark.parametrize('backend',['hit','conv_precision','hit_precision'])
@pytest.mark.parametrize('placement',['pre_center','post_center'])
def test_broadcast_matches_committed_step8c(backend,placement,tmp_path):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    repo=Path(__file__).resolve().parents[1];path=tmp_path/'baseline.py';path.write_bytes(subprocess.check_output(['git','-C',str(repo),'show','91c1f3d:src/legamer/adapters/hnets.py']))
    spec=importlib.util.spec_from_file_location('step8d_legacy',path);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    fixture,s=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']()
    torch.manual_seed(27);a=old.HNetBCPolicy(copy.deepcopy(fixture.lm),vision_backend=backend,mem_placement=placement,num_mem_tokens=8).eval()
    torch.manual_seed(27);b=HNetBCPolicy(copy.deepcopy(fixture.lm),vision_backend=backend,mem_placement=placement,num_mem_tokens=8).eval()
    x=a.state_dict();y=b.state_dict();assert set(x)==set(y) and all(torch.equal(v,y[k]) for k,v in x.items())
    with torch.no_grad():
        for sample in sequence(s):
            h,st=a.features(sample);g,gt=b.features(sample);assert torch.equal(h,g)
            z=a.action(h,[st]);v=b.action(g,[gt]);assert torch.equal(z['dx_logits'],v['dx_logits']) and torch.equal(z['channel_logits'],v['channel_logits'])

def test_selective_retention_guard_refuses_missing_or_failed_arm():
    d=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_step8d_mem8_selective.py'))
    valid={k:dict(clean=14,total=14) for k in ('A_hit','B_hit','C_hit_sel')};d['require_retention'](valid)
    for invalid in ({'A_hit':valid['A_hit']},valid|{'C_hit_sel':dict(clean=13,total=14)}):
        with pytest.raises(RuntimeError):d['require_retention'](invalid)
