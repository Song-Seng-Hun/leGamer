"""Step7B contracts: image sensitivity, finite early gradients, common-mode trap.
Existing Step1 import walk verifies torch-free envs; final git guards verify the
external H-nets checkout. These are not duplicated with weak string-match tests.
"""
import pytest


@pytest.mark.parametrize('kind,priors',[('conv',False),('hit',False),('hit',True)])
def test_awake_vision_uses_pixels_and_backpropagates_to_early_layers(kind,priors):
    import torch
    from legamer.adapters.hnets import AwakeVisionProbe
    torch.set_num_threads(2);torch.manual_seed(77)
    m=AwakeVisionProbe(kind,priors=priors)
    frames=torch.rand(2,2,3,256,256,requires_grad=True)
    q=torch.zeros(2,15);q[:,0]=1;q[:,-2:]=.5
    real,slots,scores,coords=m.forward_details(frames,None,None,q)
    # Conv centers0+8*j; overlap HiT centers2+8*j after2x2 pooling.
    # Source512->global256 maps pixel j to source2*j+.5.
    expected_first=(.5 if kind=='conv' else 4.5)/511
    expected_last=(496.5 if kind=='conv' else 500.5)/511
    assert torch.allclose(coords[:,0],torch.full_like(coords[:,0],expected_first),atol=1e-7)
    assert torch.allclose(coords[:,-1],torch.full_like(coords[:,-1],expected_last),atol=1e-7)
    blank=m(torch.zeros_like(frames),None,None,q)
    assert real.shape==(2,21) and torch.isfinite(real).all()
    assert (real-blank).square().mean().sqrt()>.001
    assert slots.std(dim=1).mean()>.01
    real.square().mean().backward()
    first=m.encoder[0].weight if kind=='conv' else m.encoder.patch_embed.proj.weight
    assert first.grad.isfinite().all() and first.grad.norm()>1e-8
    assert m.readout.pair.weight.grad.isfinite().all() and m.readout.pair.weight.grad.norm()>1e-8
    assert m.readout.key.weight.grad is not None
    assert m.readout.key.weight.grad.isfinite().all() and m.readout.key.weight.grad.norm()>1e-8
    if priors:assert m.priors.project.weight.grad.norm()>1e-8


def test_readout_hidden_negative_common_bias_does_not_kill_image_gradient():
    import torch
    from legamer.adapters.hnets import SpatialVisionReadout
    torch.manual_seed(81);torch.set_num_threads(2)
    m=SpatialVisionReadout(8,width=8)
    with torch.no_grad():m.head[0].bias.fill_(-6.)
    a=torch.randn(2,2,8,8,8,requires_grad=True);b=torch.randn(2,2,8,4,4)
    yy,xx=torch.meshgrid(torch.linspace(0,1,8),torch.linspace(0,1,8),indexing='ij')
    coords=torch.stack([xx,yy],-1).reshape(1,64,2).expand(2,-1,-1)
    yy,xx=torch.meshgrid(torch.linspace(0,1,4),torch.linspace(0,1,4),indexing='ij')
    local=torch.stack([xx,yy],-1).reshape(1,16,2).expand(2,-1,-1)
    query=torch.rand(2,15)
    out,_,_,_=m(a,b,query,coords,local)
    blank,_,_,_=m(torch.zeros_like(a),torch.zeros_like(b),query,coords,local)
    # Exclude XY: the independent point head must not mask a dead classifier.
    assert (out[:,2:]-blank[:,2:]).square().mean().sqrt()>.001
    out[:,2:].square().mean().backward()
    assert out.isfinite().all() and a.grad.isfinite().all() and a.grad.norm()>1e-5
