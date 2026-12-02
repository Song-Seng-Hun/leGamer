import runpy
from pathlib import Path
import pytest
import numpy as np


def setup(mem=0):
    import torch
    torch.set_num_threads(1);torch.manual_seed(91)
    from legamer.adapters.hnets import HNetBCPolicy
    base,s=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']()
    p=HNetBCPolicy(base.lm,vision_backend='hit_precision',num_mem_tokens=mem,max_center_tokens=64)
    s=dict(s,images=np.random.default_rng(9).integers(0,256,(4,3,256,256),dtype=np.uint8))
    return p,s


def test_hit_packet_grid_gradient_and_goal_image_sensitivity():
    import torch
    p,s=setup();packets=[];hook=p.vision.register_forward_hook(lambda m,a,z:packets.append(z))
    p.train();h,st=p.features(s);z=p.action(h,[st])['dx_logits'][:,0];z.square().mean().backward()
    assert packets[0].tokens.shape==(1,4,64) and packets[0].attn_weights.shape[-1]==256
    assert sum(v.numel() for v in p.vision.priors.parameters())==57
    for v in [p.vision.encoder.patch_embed.proj.weight,next(p.vision.encoder.lv1_stage.parameters()),p.vision.priors.project.weight,p.vision.priors.sobel.weight,p.vision.film.affine.weight]:
        assert v.grad is not None and v.grad.isfinite().all() and v.grad.abs().sum()>0
    assert not any(v.grad is not None for v in p.lm.parameters())
    hook.remove();p.eval()
    with torch.no_grad():
        p.reset_memory();a=p.action(*_features(p,s))['dx_logits'][:,0]
        p.reset_memory();b=p.action(*_features(p,dict(s,images=np.zeros_like(s['images']))))['dx_logits'][:,0]
        p.reset_memory();c=p.action(*_features(p,dict(s,goal_text='Click blue.')))['dx_logits'][:,0]
    assert (a-b).abs().max()>1e-6 and (a-c).abs().max()>1e-6


def _features(p,s):
    h,st=p.features(s);return h,[st]


@pytest.mark.parametrize('key,value,reason',[('episode_id','new','episode_start'),('target_version','new','window_change'),('control_source','user_takeover','user_takeover'),('input_epoch',2,'discontinuity')])
def test_hit_lifecycle_and_bounded_cache(key,value,reason):
    import torch
    p,s=setup(8);p.eval()
    with torch.no_grad():
        p.features(s)
        changed=dict(s,**{key:value},decision_ns=50_000_000,frame_ids=(None,None,None,'new'),frame_available_ns=(-1,-1,-1,50_000_000))
        p.features(changed);assert p.reset_history[-1]==reason and 'f0' not in p._seen
        p.reset_memory()
        for i in range(16):
            p.features(dict(s,decision_ns=i*50_000_000,frame_ids=(None,None,None,f'f{i}')))
            assert p.session.center_state['count']<=64
        assert p.session.center_state['total_count']>64


def test_rehearsal_interleaves_and_retention_refuses_missing_or_failed_arm():
    import runpy
    driver=runpy.run_path(str(Path(__file__).resolve().parents[1]/'scripts/eval_step8b_hit_rehearsal.py'))
    events=[]
    driver['interleave']([10,20],lambda i,c:events.append(('memory',i,c)),lambda i:events.append(('goal',i)))
    assert events==[('memory',0,10),('goal',0),('memory',1,20),('goal',1)]
    valid={arm:dict(clean=14,total=14) for arm in ('A_hit','B_hit','C_hit')}
    driver['require_retention'](valid)
    with pytest.raises(RuntimeError,match='heldout refused'):
        driver['require_retention']({k:v for k,v in valid.items() if k!='C_hit'})
    valid['C_hit']=dict(clean=13,total=14)
    with pytest.raises(RuntimeError,match='heldout refused'):
        driver['require_retention'](valid)

