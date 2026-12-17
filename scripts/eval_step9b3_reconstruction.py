"""Prespecified heldout detail evaluation, no parameter updates or selection."""
import os,sys,json,gc
from pathlib import Path
import numpy as np
from PIL import Image
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
REPO=Path(__file__).resolve().parents[1];sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts'),r'E:\dev\ml_proj\runs\legamer_step9b_vision_upgrade']
import torch
from legamer.adapters.hnets import LearnedHiTPrecisionBridge
from vision_upgrade_train import images
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step9b3_unet_e2e')
OLD=Path(r'E:\dev\ml_proj\runs\legamer_step9b_vision_upgrade\learned-eye.pt')
def evaluate(eye,tag):
    eye.eval();rows={};torch.set_num_threads(2)
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for hw in ((256,256),(432,768)):
            data=images('dev',hw,12);values=[]
            for i,frame in enumerate(data):
                target=frame[None].cuda().float()/255;result=eye.reconstruction_loss(target)
                rgb=result['rgb'].float();_,detail=eye.detail_regions(target)
                error=(rgb-target).abs().mean(1,keepdim=True)
                mean=target.mean((-2,-1),keepdim=True)
                baseline=(target-mean).abs().mean(1,keepdim=True)
                denom=detail.sum().clamp_min(1)
                values.append(dict(global_l1=float(error.mean()),mse=float(result['mse']),detail_l1=float((error*detail).sum()/denom),mean_color_global_l1=float(baseline.mean()),mean_color_detail_l1=float((baseline*detail).sum()/denom),detail_pixels=int(detail.sum())))
                if i==0:
                    for name,array in [('target',target[0]),('reconstruction',rgb[0]),('mean_color',mean.expand_as(target)[0])]:
                        image=(array.detach().cpu().clamp(0,1).numpy().transpose(1,2,0)*255).round().astype(np.uint8)
                        Image.fromarray(image).save(ROOT/f'{tag}-{hw[1]}x{hw[0]}-{name}.png')
            summary={k:float(np.mean([v[k] for v in values])) for k in values[0]}
            summary['psnr']=-10*float(np.log10(summary['mse']))
            summary['beats_mean_10pct']=summary['detail_l1']<=.9*summary['mean_color_detail_l1']
            rows[f'{hw[1]}x{hw[0]}']=dict(summary=summary,frames=values)
    return rows
def main():
    import train_step9b3_unet_e2e as current
    policy=current.build()
    loaded=policy.load_state_dict(torch.load(ROOT/'sanity-stride8-policy.pt',map_location='cuda',weights_only=True),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith('lm.') for k in loaded.missing_keys)
    eye=policy.vision
    before=evaluate(eye,'initial')
    state=torch.load(ROOT/'confirm-policy.pt',map_location='cpu',weights_only=True)
    eye.load_state_dict({k[7:]:v for k,v in state.items() if k.startswith('vision.')},strict=True)
    after=evaluate(eye,'final')
    result=dict(initial=before,final=after,passes=all(row['summary']['beats_mean_10pct'] for row in after.values()),scope='12 frozen disjoint native RGB canvases/shape, same masks for model/mean; initial is passed-sanity checkpoint evaluated only after Confirm; no tuning')
    (ROOT/'detail-reconstruction.json').write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps({k:v['summary'] for k,v in after.items()}),flush=True)
if __name__=='__main__':main()
