"""Joint-step risks: task gradients overwritten, wrong group/anchor, state mixing.
Checks use real optimizer math plus cached batch-vs-sequential gradients.
"""
import runpy
from pathlib import Path
import pytest

def module():return runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_step8e_joint_stability.py'))

def test_one_step_equals_combined_memory_and_goal_gradient():
    import torch
    d=module()
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.action=torch.nn.Module();self.action.decoder=torch.nn.Linear(1,1,bias=False);self.memory=torch.nn.Module()
    class CountingSGD(torch.optim.SGD):
        def __init__(self,params):super().__init__(params,lr=.1);self.steps=0;self.zeros=0
        def zero_grad(self,*a,**k):self.zeros+=1;return super().zero_grad(*a,**k)
        def step(self,*a,**k):self.steps+=1;return super().step(*a,**k)
    p=Policy()
    with torch.no_grad():p.action.decoder.weight.fill_(.25)
    anchor=d['decoder_anchor'](p);opt=CountingSGD(p.parameters());calls=[]
    def loss_fn(policy,items,goal):
        calls.append(goal);target=-1. if goal else 2.;return (policy.action.decoder.weight-target).square().mean()
    d['joint_update'](p,opt,[0]*4,[0]*4,anchor,loss_fn=loss_fn)
    assert opt.steps==1 and opt.zeros==1 and calls==[False,True]
    assert torch.allclose(p.action.decoder.weight,torch.tensor([[.3]]),atol=1e-7,rtol=0)

def test_lr_groups_cosine_decoder_anchor_excludes_memory_and_updates_are_finite():
    import torch
    d=module()
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.action=torch.nn.Module();self.action.decoder=torch.nn.Linear(1,1,bias=False);self.memory=torch.nn.Linear(1,1,bias=False)
    p=Policy()
    with torch.no_grad():p.action.decoder.weight.fill_(.25);p.memory.weight.fill_(.1)
    anchor=d['decoder_anchor'](p);opt=d['make_optimizer'](p)
    assert [x['name'] for x in opt.param_groups]==['decoder','memory']
    d['set_learning_rates'](opt,0,64);assert [x['lr'] for x in opt.param_groups]==pytest.approx([2e-4,1e-3])
    d['set_learning_rates'](opt,63,64);assert [x['lr'] for x in opt.param_groups]==pytest.approx([5e-5,2e-4])
    with torch.no_grad():p.action.decoder.weight.add_(.1);p.memory.weight.add_(.2)
    d['anchor_loss'](p,anchor).backward();assert p.action.decoder.weight.grad.abs().sum()>0 and p.memory.weight.grad is None
    old=[v.detach().clone() for v in p.parameters()]
    def loss_fn(policy,items,goal):return (policy.action.decoder.weight+policy.memory.weight-(1. if goal else -2.)).square().mean()
    d['joint_update'](p,opt,[0]*4,[0]*4,anchor,loss_fn=loss_fn)
    assert all(v.isfinite().all() and not torch.equal(v,was) for v,was in zip(p.parameters(),old))

def test_variable_length_joint_sequence_matches_independent_episode_gradients():
    import torch
    d=module();setup=runpy.run_path(str(Path(__file__).with_name('test_step8d_mem8_selective.py')))['setup']
    a,s=setup();b,_=setup();b.load_state_dict(a.state_dict());torch.manual_seed(38)
    for p in (a,b):
        p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.memory.requires_grad_(True)
        with torch.no_grad():p.memory.read_scale.fill_(.1)
    st=a._state(s['state']);items=[]
    for i,n in enumerate((2,3,1,4)):
        rows=[(torch.randn(1,1,64),st,(int(torch.randint(33,(1,))),16,3 if t==n-1 else 0),'choice' if t==n-1 else 'wait') for t in range(n)]
        items.append((rows,i%2==1))
    batch=d['sequence_loss'](a,items,False);batch.backward();reference=0
    for rows,stateless in items:
        b.reset_memory();loss=0
        for h,state,target,phase in rows:
            if stateless:b.mem_state=b.memory.reset_state()
            hidden=b.read_write_memory(h);t=torch.tensor([target]);weight=1. if phase=='choice' else .25
            loss=loss+d['row_losses'](b.action,hidden,[state],t).sum()*weight/len(rows)
        reference=reference+loss/len(items)
    reference.backward();assert torch.allclose(batch,reference,atol=2e-6,rtol=2e-6)
    bp=dict(b.named_parameters())
    for name,v in a.named_parameters():
        if not v.requires_grad:continue
        w=bp[name];assert (v.grad is None)==(w.grad is None),name
        if v.grad is not None:assert torch.allclose(v.grad,w.grad,atol=2e-6,rtol=2e-5),name

def test_joint_retention_guard_and_train_memory_modes(monkeypatch):
    from types import SimpleNamespace
    d=module();valid={a:dict(clean=14,total=14) for a in ('A_hit','B_hit','C_hit_sel')};d['require_retention'](valid)
    for bad in ({'A_hit':valid['A_hit']},valid|{'C_hit_sel':dict(clean=13,total=14)}):
        with pytest.raises(RuntimeError):d['require_retention'](bad)
    class Toy:
        def __init__(self):self.n=0;self.session=SimpleNamespace(center_state={})
        def reset_memory(self,reason):self.n=0;self.session.center_state={}
        def predict(self,s):v=self.n;self.n+=1;self.session.center_state={'count':self.n};return v
    monkeypatch.setattr(d['base'].gate,'memories',lambda p:dict(outputs=[p.predict(None) for _ in range(3)]))
    assert d['train_memory'](Toy(),'A_hit')['outputs']==[0,0,0]
    for arm in ('B_hit','C_hit_sel'):assert d['train_memory'](Toy(),arm)['outputs']==[0,1,2]
