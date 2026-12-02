"""Step7 acceptance tests: deterministic data/leakage, ROI geometry, gradients,
codec integration and opt-in import purity are new contracts absent in Step6.
"""
import os
from pathlib import Path
import numpy as np
import pytest
from legamer.envs.vision_benchmark import make_case,case_views,roi_box,crop_uv_to_source,source_uv_to_crop

FONT=Path(r'C:\Windows\Fonts\consola.ttf')


def test_benchmark_determinism_split_and_query_no_labels():
    a=make_case('train',1,font_path=FONT);b=make_case('train',1,font_path=FONT)
    assert np.array_equal(a.current,b.current) and a.labels==b.labels
    cases=[make_case(split,9,font_path=FONT) for split in ('train','dev','test')]
    assert len({c.seed for c in cases})==3 and len({c.layout for c in cases})==3
    # OCR/state queries carry no answer-appearance bits; loc cursor is unrelated.
    for t in (1,2,3):
        c=make_case('train',t,font_path=FONT)
        assert not c.query[4:13].any()
    for i in range(24):
        c=make_case('train',i,font_path=FONT)
        assert c.current.shape==(512,512,3) and c.query.shape==(15,)
    assert make_case('train',0,font_path=FONT).labels['target_extent']==12
    with pytest.raises(ValueError):make_case('bad',0,font_path=FONT)


def test_roi_pixel_endpoint_alignment_and_clamping():
    assert roi_box((0,0))==(0,0,256,256)
    assert roi_box((1,1))==(256,256,256,256)
    box=roi_box((.5,.5));assert box==(128,128,256,256)
    assert np.allclose(crop_uv_to_source((.5,.5),box),(.5,.5))
    for cursor in ((0,1),(1,0),(.17,.82)):
        box=roi_box(cursor)
        for uv in ((0,0),(.4,.9),(1,1)):
            assert np.allclose(source_uv_to_crop(crop_uv_to_source(uv,box),box),uv,atol=1e-14)
    case=make_case('train',1,font_path=FONT);raw,g,roi,box=case_views(case)
    x,y,w,h=box;assert np.array_equal(roi,raw[:,y:y+h,x:x+w])
    assert g.shape==(2,256,256,3)


def test_reference_target_is_not_a_fixed_layout_slot():
    # Regression: the initial benchmark always put the answer in slot zero.
    # Such data lets the model ignore the visual reference and fails localization.
    for split in ('train','dev','test'):
        points=np.array([make_case(split,i*4,font_path=FONT).labels['xy'] for i in range(48)])
        assert points[:,0].std()>.15 and points[:,1].std()>.15
        assert len({(int(x*3),int(y*3)) for x,y in points})>=4


def test_universal_priors_and_roi_probe_finite_gradients():
    import torch
    from legamer.adapters.hnets import UniversalVisionPriors,VisionBacklogProbe
    torch.set_num_threads(2);torch.manual_seed(4)
    p=UniversalVisionPriors();x=torch.rand(2,3,32,32,requires_grad=True)
    out=p(x,torch.zeros_like(x));assert out.shape==x.shape and out.isfinite().all()
    out.square().mean().backward();assert x.grad.abs().sum()>0
    assert p.sobel.weight.grad.abs().sum()>0 and p.project.weight.grad.abs().sum()>0
    for roi in (False,True):
        model=VisionBacklogProbe(priors=True,roi=roi,dims=(16,32,64))
        frames=torch.rand(2,2,3,256,256)
        box=torch.tensor([[128.,128.,256.,256.],[0.,256.,256.,256.]])
        query=torch.rand(2,15)
        result=model(frames,frames,box,query)
        assert result.shape==(2,21) and result.isfinite().all()
        result.square().mean().backward()
        assert model.encoder.patch_embed.proj.weight.grad.abs().sum()>0
        assert model.priors.project.weight.grad.abs().sum()>0


def test_golden_codec_raw_resize_crf_pipeline(tmp_path):
    from legamer.dataset.video import ffmpeg_path,encode_video,decode_frames,quality_metrics
    ffmpeg=ffmpeg_path();case=make_case('train',1,font_path=FONT)
    _,g,_,_=case_views(case);src=tmp_path/'frames.rgb';g.tofile(src)
    for profile in ('lossless_rgb','h264_yuv420p'):
        path=tmp_path/(profile+'.mp4')
        encode_video(src,path,ffmpeg=ffmpeg,video_profile=profile)
        decoded=np.stack([f.transpose(1,2,0) for f in decode_frames(path,ffmpeg=ffmpeg,width=256,height=256)])
        assert decoded.shape==g.shape
        if profile=='lossless_rgb':assert np.array_equal(decoded,g)
        else:assert not np.array_equal(decoded,g) and quality_metrics(g,decoded)['psnr_db']>30
