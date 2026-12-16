"""Step9B: learned hierarchy, padding, aspect and reconstruction ownership."""
import os,runpy
from pathlib import Path
import pytest

def eye():
    import torch
    torch.set_num_threads(1)
    import legamer.adapters.hnets
    from legamer.adapters.hnets import LearnedHiTPrecisionBridge
    return LearnedHiTPrecisionBridge(64)

@pytest.mark.parametrize('hw',[(256,256),(432,768),(255,333)])
def test_learned_eye_aspect_four_tokens_and_no_inference_decoder(hw):
    import torch
    m=eye().eval();calls=[]
    hook=m.reconstruction_decoder.register_forward_hook(lambda *args:calls.append(1))
    with torch.no_grad():
        result=m(torch.rand(1,3,*hw),torch.zeros(1,64),(.7,.2),torch.zeros(1,64))
    hook.remove()
    assert result.tokens.shape==(1,4,64) and result.valid.all() and not calls
    assert result.attn_weights.size(-1)==((hw[0]+m.spatial_stride-1)//m.spatial_stride)*((hw[1]+m.spatial_stride-1)//m.spatial_stride)
    assert torch.isfinite(result.tokens).all() and result.slot_coords.min()>=0 and result.slot_coords.max()<=1


def test_precision_bridge_reuses_inference_grid_with_fresh_training_outputs():
    import torch
    from legamer.adapters.hnets import ConvVisionBridge

    torch.set_num_threads(1)
    model = ConvVisionBridge(64)
    args = (torch.rand(1, 3, 64, 96), torch.zeros(1, 64), (.7, .2), torch.zeros(1, 64))
    with torch.inference_mode():
        _, _, coords, _, spacing = model.forward_details(*args)
        expected_coords, expected_spacing = coords.clone(), spacing.clone()
        coords.zero_()
        spacing.zero_()
    cached = model._spatial_grid
    packet, _, coords, _, spacing = model.forward_details(*args)
    assert model._spatial_grid is cached
    assert torch.equal(coords, expected_coords) and torch.equal(spacing, expected_spacing)
    packet.tokens[0, 1, 0].backward()
    assert model.key.weight.grad is not None

    with torch.no_grad():
        _, _, wide, _, wide_spacing = model.forward_details(torch.rand(1, 3, 64, 128), *args[1:])
    assert wide.shape[-2] == 128 and wide_spacing[0] != spacing[0]
    assert model._spatial_grid is not cached
    model.to(dtype=torch.float64)
    assert model._spatial_grid is None


def test_ragged_window_ignores_invalid_content_and_matches_native_on_even_grid():
    import torch
    m=eye()
    from legamer.adapters.hnets import padded_window
    stage=m.encoder.lv1_stage
    x=torch.randn(1,5*8,64)
    with torch.no_grad():a=padded_window(stage,x,(5,8))
    def poison(module,args):return (torch.where(args[1][...,None],args[0],args[0].new_full((),10000)),args[1])
    hook=stage.block.register_forward_pre_hook(poison)
    with torch.no_grad():b=padded_window(stage,x,(5,8))
    hook.remove()
    assert torch.equal(a,b)
    x=torch.randn(1,6*8,64)
    with torch.no_grad():assert torch.equal(padded_window(stage,x,(6,8)),stage(x,(6,8)))

def test_reconstruction_has_deep_only_gradient_to_both_reductions():
    import torch
    m=eye().train()
    result=m.reconstruction_loss(torch.rand(1,3,64,96))
    assert result['rgb'].shape==(1,3,64,96)
    result['loss'].backward()
    for stage in m.reduction.stages:
        for parameter in stage.parameters():
            assert parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.abs().sum()>0
    assert next(m.encoder.lv1_stage.parameters()).grad.abs().sum()>0

def test_policy_uses_learned_backend_without_reconstruction_in_predict():
    import torch,numpy as np
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base,s=setup()
    from legamer.adapters.hnets import HNetBCPolicy
    p=HNetBCPolicy(base.lm,max_center_tokens=32).eval()
    assert p.vision_backend=='hit_learned'
    calls=[];h=p.vision.reconstruction_decoder.register_forward_hook(lambda *a:calls.append(1))
    s=dict(s,images=np.zeros((4,3,432,768),np.uint8))
    with torch.no_grad():p.predict(s)
    h.remove();assert not calls and p.session.center_state['count']>0

@pytest.mark.skipif(os.environ.get('LEGAMER_GPU_TEST')!='1',reason='explicit RTX2060 test only')
def test_gpu_reconstruction_checkpoint_and_auto_parity():
    import torch,numpy as np
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base,s=setup()
    from legamer.adapters.hnets import HNetBCPolicy
    p=HNetBCPolicy(base.lm,vision_backend='hit_learned',max_center_tokens=32).cuda().eval()
    s=dict(s,images=np.zeros((4,3,432,768),np.uint8));values=[];actions=[]
    for mode in ('off','auto'):
        p.realtime_accel=mode;p.reset_memory()
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            actions.append(p.predict(s));values.append(p.session.last_hidden.clone())
    assert actions[0]==actions[1] and torch.allclose(values[0],values[1],atol=1e-4,rtol=1e-4)
    p.train()
    with torch.autocast('cuda',dtype=torch.float16):
        result=p.vision.reconstruction_loss(torch.rand(1,3,432,768,device='cuda'))
    result['loss'].backward()
    assert p.vision.reduction.stages[0][0].weight.grad.isfinite().all()
    p.eval();assert p.session.center_state is None


def test_wide_observation_assembler_pads_causally_without_resizing():
    import numpy as np
    from legamer.dataset.window import ObservationAssembler
    from legamer.core.schema import FrameRecord
    rows=[FrameRecord('wide','ep','screen',0,0,0,'v')]
    image=np.arange(3*432*768,dtype=np.uint8).reshape(3,432,768)
    result=ObservationAssembler(offsets_ns=(-50,0)).assemble('ep',0,rows,lambda _:image)
    assert result['images'].shape==(2,3,432,768)
    assert not result['images'][0].any() and np.array_equal(result['images'][1],image)
    assert result['frame_ids']==(None,'wide')
