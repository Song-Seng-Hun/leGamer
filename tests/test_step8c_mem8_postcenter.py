"""Post-center risks absent from Step8B: initial shift, current-write leakage,
episode cache divergence, lost memory gradients and three-backend compatibility.
"""
import copy,runpy
from pathlib import Path
import pytest
import numpy as np

def setup(mem=8):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    p,s=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']()
    torch.manual_seed(108)
    p=HNetBCPolicy(p.lm,vision_backend='hit_precision',num_mem_tokens=mem,mem_placement='post_center',max_center_tokens=32).eval()
    s=dict(s,images=np.random.default_rng(1).integers(0,256,(4,3,256,256),dtype=np.uint8))
    return p,s

def sequence(s):
    return [dict(s,decision_ns=i*50_000_000,frame_ids=(None,None,None,f'f{i}')) for i in range(3)]

def test_zero_gate_live_vs_cached_sequence_parity():
    import torch
    a,s=setup(0);b,_=setup(8);loaded=b.load_state_dict(a.state_dict(),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith('memory.') for k in loaded.missing_keys)
    assert b.memory.read_scale.item()==0
    base=[]
    with torch.no_grad():
        for sample in sequence(s):
            h,st=a.features(sample);z,zt=b.features(sample);base.append((h,st))
            assert torch.equal(h,z)
            za=a.action(h,[st]);zb=b.action(z,[zt]);assert torch.equal(za['dx_logits'],zb['dx_logits']) and torch.equal(za['channel_logits'],zb['channel_logits'])
        b.memory.read_scale.fill_(.2);b.reset_memory();live=[]
        for sample in sequence(s):live.append(b.features(sample)[0])
        b.reset_memory()
        for (h,st),expected in zip(base,live):assert torch.equal(b.read_write_memory(h),expected)

def test_current_write_changes_only_later_read():
    import torch
    a,s=setup();b,_=setup();b.load_state_dict(a.state_dict())
    with torch.no_grad():a.memory.read_scale.fill_(.3);b.memory.read_scale.fill_(.3)
    a.reset_memory();b.reset_memory();original=b.memory.write
    b.memory.write=lambda h,st:original(h,st)+torch.linspace(-3,2,h.size(-1))[None,None]
    x=torch.randn(1,1,64)
    assert torch.equal(a.read_write_memory(x),b.read_write_memory(x))
    assert not torch.equal(a.read_write_memory(x),b.read_write_memory(x))

@pytest.mark.parametrize('key,value,reason',[('episode_id','new','episode_start'),('target_version','new','window_change'),('control_source','user_takeover','user_takeover'),('input_epoch',2,'discontinuity')])
def test_postcenter_reset_reads_fresh_slots_and_clears_old_tape(key,value,reason):
    import torch
    p,s=setup();states=[];old=p.memory.read
    p.memory.read=lambda h,st:(states.append(st.detach().clone()) or old(h,st))
    with torch.no_grad():
        p.features(s);p.features(dict(s,**{key:value},decision_ns=50_000_000,frame_ids=(None,None,None,'new'),frame_available_ns=(-1,-1,-1,50_000_000)))
    assert p.reset_history[-1]==reason and 'f0' not in p._seen
    assert torch.equal(states[-1],p.memory.initial[None])
    assert p.session.center_state['count']<=32

def test_multi_turn_goal_loss_trains_memory_write_after_gate_opens():
    import torch
    p,s=setup();p.requires_grad_(False);p.memory.requires_grad_(True);p.action.decoder.requires_grad_(True)
    x=[torch.randn(1,1,64) for _ in range(3)];st=p._state(s['state'])
    p.reset_memory();loss=sum(p.action(p.read_write_memory(h),[st])['dx_logits'].square().mean() for h in x)
    loss.backward();assert torch.isfinite(p.memory.read_scale.grad) and p.memory.read_scale.grad.abs()>0
    p.zero_grad(set_to_none=True)
    with torch.no_grad():p.memory.read_scale.fill_(.1)
    p.reset_memory();loss=sum(p.action(p.read_write_memory(h),[st])['dx_logits'].square().mean() for h in x);loss.backward()
    for v in (p.memory.read_scale,p.memory.up.weight,p.memory.down.weight,p.action.decoder.condition.weight):
        assert v.grad is not None and torch.isfinite(v.grad).all() and v.grad.abs().sum()>0

def test_postcenter_retention_guard_requires_every_arm():
    driver=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_step8c_mem8_postcenter.py'))
    valid={k:dict(clean=14,total=14) for k in ('A_hit','B_hit','C_hit_post')};driver['require_retention'](valid)
    for invalid in ({'A_hit':valid['A_hit']},valid|{'C_hit_post':dict(clean=13,total=14)}):
        with pytest.raises(RuntimeError):driver['require_retention'](invalid)


@pytest.mark.parametrize('backend',['hit','conv_precision','hit_precision'])
def test_precenter_matches_committed_step8b_exactly(backend,tmp_path):
    # Existing Step8B parity predates placement; pin its committed implementation.
    import subprocess,importlib.util,sys,torch
    from legamer.adapters.hnets import HNetBCPolicy
    repo=Path(__file__).resolve().parents[1]
    path=tmp_path/'step8b_baseline.py';path.write_bytes(subprocess.check_output(['git','-C',str(repo),'show','37774ac:src/legamer/adapters/hnets.py']))
    spec=importlib.util.spec_from_file_location('step8c_legacy_baseline',path);old=importlib.util.module_from_spec(spec);sys.modules[spec.name]=old;spec.loader.exec_module(old)
    fixture,s=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']()
    torch.manual_seed(19);a=old.HNetBCPolicy(copy.deepcopy(fixture.lm),vision_backend=backend,num_mem_tokens=8).eval()
    torch.manual_seed(19);b=HNetBCPolicy(copy.deepcopy(fixture.lm),vision_backend=backend,num_mem_tokens=8).eval()
    sa=a.state_dict();sb=b.state_dict();assert set(sa)==set(sb) and all(torch.equal(v,sb[k]) for k,v in sa.items())
    with torch.no_grad():
        for sample in sequence(s):
            h,st=a.features(sample);g,gt=b.features(sample);assert torch.equal(h,g)
            za=a.action(h,[st]);zb=b.action(g,[gt]);assert torch.equal(za['dx_logits'],zb['dx_logits']) and torch.equal(za['channel_logits'],zb['channel_logits'])



def test_train_memory_sanity_honors_stateless_control(monkeypatch):
    # Regression: the common sanity evaluator preserves state by default.
    from types import SimpleNamespace
    driver=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_step8c_mem8_postcenter.py'))
    class Toy:
        def __init__(self):self.session=SimpleNamespace(center_state={});self.n=0
        def reset_memory(self,reason):self.n=0;self.session.center_state={}
        def predict(self,s):
            out=self.n;self.n+=1;self.session.center_state={'count':self.n};return out
    monkeypatch.setattr(driver['gate'],'memories',lambda p:dict(outputs=[p.predict(None) for _ in range(3)]))
    a=Toy();b=Toy();r=driver['train_memory'](a,'A_hit');q=driver['train_memory'](b,'B_hit')
    assert r['outputs']==[0,0,0] and r['center_count_before_predict_max']==0
    assert q['outputs']==[0,1,2]

