"""Step7C bounded from-scratch complete-recipe experiment; train/dev only."""
import os,sys,argparse,importlib.util,json,time,hashlib
from pathlib import Path
import numpy as np,torch
from torch.nn import functional as F
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'))
spec=importlib.util.spec_from_file_location('old',REPO/'scripts/eval_vision_backlog.py');old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
from legamer.adapters.hnets import PrecisionVisionProbe,spatial_flip_batch
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step7c_precision_loc')
DATA=Path(r'E:\dev\ml_proj\runs\legamer_step7_vision_backlog\data_v2')


def precision_metrics(rows,raw):
    mask=np.array([r['task']==0 for r in rows]);ids=np.where(mask)[0]
    xy=raw['xy'][mask]*511;gt=np.array([rows[i]['bbox'] for i in ids]);size=np.array([rows[i]['target_extent'] for i in ids])
    inside=(xy[:,0]>=gt[:,0])&(xy[:,0]<=gt[:,2])&(xy[:,1]>=gt[:,1])&(xy[:,1]<=gt[:,3])
    small=np.isin(size,[12,18,24]);err=raw['l2'][mask]*511
    return {'n':len(ids),'hits':int(inside.sum()),'hit_rate':float(inside.mean()),'small_n':int(small.sum()),'small_hits':int(inside[small].sum()),'small_hit_rate':float(inside[small].mean()),'mean_px':float(err.mean()),'median_px':float(np.median(err))}


def main(args):
    torch.set_num_threads(4);torch.manual_seed(714)
    model=PrecisionVisionProbe(args.kind,priors=args.kind=='hit').cuda()
    out=ROOT/args.name;out.mkdir(parents=True,exist_ok=False)
    h=hashlib.sha256()
    for k,v in model.state_dict().items():h.update(k.encode());h.update(v.cpu().numpy().tobytes())
    train=old.Cohort(DATA,'train');dev=old.Cohort(DATA,'dev')
    opt=torch.optim.AdamW(model.parameters(),lr=.001,weight_decay=1e-4)
    scaler=torch.amp.GradScaler('cuda',init_scale=128)
    rng=np.random.default_rng(2000);augment=np.random.default_rng(3000)
    protocol=vars(args)|{'phase':'Pilot' if 'pilot' in args.name else 'Confirm','seed':714,'sampler_seed':2000,'augment_seed':3000,'batch':16,'balanced_per_task':4,'optimizer':'AdamW lr.001 wd1e-4 clip5 AMP scaler128','init_sha256':h.hexdigest(),'pretrained':False,'source_sha256':old.sha256_file(REPO/'src/legamer/adapters/hnets.py'),'data_manifest_sha256':old.sha256_file(DATA/'manifest.json'),'loss':'old CE+10MSE + loc/motion Gaussian KL sigma.02UV + nearest-cell offset smoothL1','symmetry':'independent H/V p.5 nonOCR train only','heldout_opened':False}
    old.dump(out/'protocol.json',protocol)
    start=time.perf_counter();logs=[];skips=0;torch.cuda.reset_peak_memory_stats()
    for step in range(1,args.steps+1):
        ids=np.concatenate([rng.choice(np.arange(t,len(train.labels),4),4) for t in range(4)])
        inputs,labels=train.batch(ids,'crf','cuda')
        flags=torch.as_tensor(augment.random((2,16))<.5,device='cuda')
        frames,q,labels=spatial_flip_batch(inputs[0],inputs[3],labels,*flags)
        model.train();opt.zero_grad(set_to_none=True)
        with torch.autocast('cuda',dtype=torch.float16):
            pred,_,scores,coords,offsets,spacing=model.forward_details(frames,None,None,q)
            loss=old.loss_fn(pred,labels)
            mask=(labels['task']==0)|(labels['task']==3)
            distance=(coords[mask]-labels['xy'][mask,None]).square().sum(-1)
            target=(-distance/(2*.02**2)).softmax(-1)
            heat=(target*(target.clamp_min(1e-12).log()-scores[mask].float().log_softmax(-1))).sum(-1).mean()
            nearest=distance.argmin(-1);bi=torch.arange(int(mask.sum()),device='cuda')
            want=((labels['xy'][mask]-coords[mask][bi,nearest])/spacing[mask]).clamp(-1,1)
            local=F.smooth_l1_loss(offsets[mask][bi,nearest],want)
            loss=loss+heat+local
        scaler.scale(loss).backward();scaler.unscale_(opt);gn=torch.nn.utils.clip_grad_norm_(model.parameters(),5.)
        if not torch.isfinite(loss) or not torch.isfinite(gn):skips+=1
        scaler.step(opt);scaler.update()
        if step%100==0 or step==1:
            row={'step':step,'loss':float(loss.detach()),'heat_kl':float(heat.detach()),'offset':float(local.detach()),'grad_norm':float(gn),'skips':skips,'seconds':time.perf_counter()-start};logs.append(row);print(json.dumps(row),flush=True)
    torch.cuda.synchronize();elapsed=time.perf_counter()-start
    peak={'allocated_mib':torch.cuda.max_memory_allocated()/2**20,'reserved_mib':torch.cuda.max_memory_reserved()/2**20}
    # Preserve trained weights even if evaluation/serialization fails.
    torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},out/'final.pt')
    metrics={}
    for split,data in [('train',train),('dev',dev)]:
        m,raw=old.evaluate(model,data,'cuda');m['precision']=precision_metrics(data.labels,raw);metrics[split]=m
        np.savez_compressed(out/(split+'_predictions.npz'),**raw)
    metrics.update({'seconds':elapsed,'skips':skips,'peak':peak,'params':sum(p.numel() for p in model.parameters())})
    old.dump(out/'result.json',metrics);old.dump(out/'train_log.json',logs)
    torch.save(model.cpu().state_dict(),out/'final.pt')
    print(json.dumps(metrics),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--name',required=True);p.add_argument('--kind',choices=['conv','hit'],default='conv');p.add_argument('--steps',type=int,default=2000)
    main(p.parse_args())
