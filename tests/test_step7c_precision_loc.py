import pytest


def test_two_peaks_select_object_not_midpoint():
    import torch
    from legamer.adapters.hnets import PeakSpatialReadout
    coords=torch.tensor([[[.2,.2],[.8,.8]]]);scores=torch.tensor([[12.,11.]])
    got=PeakSpatialReadout.peak_coordinates(scores,coords,torch.zeros_like(coords),torch.tensor([[.1,.1]]))
    assert torch.allclose(got,coords[:,0])
    assert torch.linalg.vector_norm((scores.softmax(-1)[:,:,None]*coords).sum(1)-got)>.2


def test_flip_roundtrip_cursor_point_and_ocr_exclusion():
    import torch
    from legamer.adapters.hnets import spatial_flip_batch
    x=torch.arange(3*2*3*4*4).reshape(3,2,3,4,4).float()
    q=torch.zeros(3,15);q[:,-2:]=torch.tensor([[.2,.3],[.4,.5],[.6,.7]])
    labels={'task':torch.tensor([0,1,3]),'xy':torch.tensor([[.1,.8],[.2,.7],[.3,.6]])}
    flags=torch.ones(3,dtype=torch.bool)
    a,b,c=spatial_flip_batch(x,q,labels,flags,flags)
    assert torch.equal(a[1],x[1]) and torch.equal(b[1],q[1]) and torch.equal(c['xy'][1],labels['xy'][1])
    assert torch.equal(a[0],x[0].flip((-2,-1)))
    assert torch.allclose(b[0,-2:],1-q[0,-2:]) and torch.allclose(c['xy'][0],1-labels['xy'][0])
    aa,bb,cc=spatial_flip_batch(a,b,c,flags,flags)
    assert torch.equal(aa,x) and torch.allclose(bb,q) and torch.allclose(cc['xy'],labels['xy'])
    # Inputs are not modified, and a single-axis flip has the correct direction.
    h,hq,hl=spatial_flip_batch(x,q,labels,flags,~flags)
    assert torch.equal(h[0],x[0].flip(-1)) and hq[0,-1]==q[0,-1] and hl['xy'][0,1]==labels['xy'][0,1]


@pytest.mark.parametrize('kind,priors',[('conv',False),('hit',True)])
def test_film_public_query_modulates_early_features_and_gradients(kind,priors):
    import torch
    from legamer.adapters.hnets import PrecisionVisionProbe
    torch.manual_seed(71);torch.set_num_threads(2)
    m=PrecisionVisionProbe(kind,priors=priors)
    images=torch.rand(1,3,64,64);q=torch.zeros(1,15);q[:,0]=1;q[:,-2:]=.5
    other=q.clone();other[:,4]=1
    a=m.encode_images(images,q);b=m.encode_images(images,other)
    assert (a-b).abs().max()>1e-6
    a.square().mean().backward()
    first=m.encoder[0].weight if kind=='conv' else m.encoder.patch_embed.proj.weight
    assert first.grad.isfinite().all() and first.grad.norm()>1e-7
    assert m.film.affine.weight.grad.isfinite().all() and m.film.affine.weight.grad.norm()>1e-7
    m.zero_grad();frames=torch.rand(1,2,3,256,256)
    out,_,score,coords,offsets,step=m.forward_details(frames,None,None,q)
    assert out.shape==(1,21) and out.isfinite().all()
    # Offset supervision can reach the head; peak coordinates stay near its cell.
    out[:,:2].sum().backward()
    assert m.readout.offset.weight.grad.norm()>0
    index=score.argmax(-1)
    assert ((out[:,:2].sigmoid()-coords[torch.arange(1),index]).abs()<=step+1e-6).all()


def test_precision_crop_source_coordinates_match_pixel_centers():
    import torch
    from legamer.adapters.hnets import PrecisionVisionProbe
    ramp=torch.arange(256).float().reshape(1,1,1,1,256).expand(1,2,3,256,256)
    crop=PrecisionVisionProbe.local_crop(ramp,torch.tensor([[.25,.5]]),size=3)
    assert torch.allclose(crop[0,0,0,1],torch.tensor([62.625,63.625,64.625]),atol=1e-4)


def test_small_target_metric_uses_pixel_extent_not_group_index():
    import importlib.util
    from pathlib import Path
    import numpy as np
    p=Path(__file__).resolve().parents[1]/'scripts'/'train_precision_loc.py'
    spec=importlib.util.spec_from_file_location('precision_train_test',p)
    module=importlib.util.module_from_spec(spec);spec.loader.exec_module(module)
    rows=[{'task':0,'bbox':[0,0,30,30],'target_extent':s,'size_group':i} for i,s in enumerate([12,24,72])]
    raw={'xy':np.array([[.02,.02],[.5,.5],[.02,.02]]),'l2':np.array([0.,.5,0.])}
    m=module.precision_metrics(rows,raw)
    assert m['small_n']==2 and m['small_hits']==1 and m['small_hit_rate']==.5
