"""Frozen universal vision pilot. Dev selection is completed before test opens."""
import argparse, hashlib, json, os, sys, time
from pathlib import Path
import numpy as np
from PIL import Image

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def dump(path,obj):
    Path(path).write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def sha256_file(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(8*1024*1024),b''):h.update(block)
    return h.hexdigest()


def prepare(root,font,counts):
    from legamer.envs.vision_benchmark import make_case,case_views,TOKENS
    from legamer.dataset.video import ffmpeg_path,encode_video,decode_frames
    root=Path(root);root.mkdir(parents=True,exist_ok=False)
    ffmpeg=ffmpeg_path()
    for split,count in zip(('train','dev','test'),counts):
        folder=root/split;folder.mkdir()
        raw=np.lib.format.open_memmap(folder/'raw.npy','w+',dtype='uint8',shape=(count,2,512,512,3))
        glob=np.lib.format.open_memmap(folder/'resize.npy','w+',dtype='uint8',shape=(count,2,256,256,3))
        roi=np.lib.format.open_memmap(folder/'roi.npy','w+',dtype='uint8',shape=(count,2,256,256,3))
        rows=[];queries=[];boxes=[]
        for i in range(count):
            case=make_case(split,i,font_path=font);r,g,c,b=case_views(case)
            raw[i]=r;glob[i]=g;roi[i]=c
            rows.append(dict(**case.labels,seed=case.seed,layout=case.layout))
            queries.append(case.query);boxes.append(b)
        raw.flush();glob.flush();roi.flush()
        np.save(folder/'query.npy',queries);np.save(folder/'boxes.npy',np.asarray(boxes,np.float32))
        dump(folder/'labels.json',rows)
        for name,frames in (('global',glob),('roi',roi)):
            src=folder/(name+'.rgb');movie=folder/(name+'.mp4')
            # .tofile streams the contiguous memmap; avoids a multi-GB bytes copy.
            frames.tofile(src)
            encode_video(src,movie,ffmpeg=ffmpeg)
            decoded=np.lib.format.open_memmap(folder/(name+'_crf.npy'),'w+',dtype='uint8',shape=(count,2,256,256,3))
            n=0
            for n,frame in enumerate(decode_frames(movie,ffmpeg=ffmpeg,width=256,height=256),1):
                if n>count*2:raise RuntimeError('unexpected extra codec frame')
                decoded[(n-1)//2,(n-1)%2]=frame.transpose(1,2,0)
            if n!=count*2:raise RuntimeError('missing codec frames')
            decoded.flush()
        for i in range(min(24,count)):
            if i%4==1:
                Image.fromarray(raw[i,1]).save(folder/f'ocr_{i}_source.png')
                Image.fromarray(glob[i,1]).save(folder/f'ocr_{i}_resize.png')
                Image.fromarray(np.load(folder/'global_crf.npy',mmap_mode='r')[i,1]).save(folder/f'ocr_{i}_crf.png')
        print(json.dumps({'prepared':split,'count':count}),flush=True)
    manifest={'font':str(font),'font_sha256':hashlib.sha256(Path(font).read_bytes()).hexdigest(),
              'counts':counts,'tokens':TOKENS,'codec':'libx264 yuv420p crf20 g10 bf0 threads1',
              'source':512,'global':256,'roi':256,'splits':'disjoint seeds and layout families',
              'files':{str(p.relative_to(root)):sha256_file(p)
                       for p in root.rglob('*') if p.is_file()}}
    dump(root/'manifest.json',manifest)


class Cohort:
    def __init__(self,root,split):
        self.folder=Path(root)/split
        self.labels=json.loads((self.folder/'labels.json').read_text())
        self.query=np.load(self.folder/'query.npy');self.boxes=np.load(self.folder/'boxes.npy')
        self.arrays={name:np.load(self.folder/(name+'.npy'),mmap_mode='r')
                     for name in ('raw','resize','roi','global_crf','roi_crf')}

    def batch(self,ids,mode,device):
        import torch
        name={'crf':'global_crf','resize':'resize','raw':'raw'}[mode]
        local='roi_crf' if mode=='crf' else 'roi'
        frames=torch.from_numpy(self.arrays[name][ids].copy()).permute(0,1,4,2,3).to(device).float()/255
        roi=torch.from_numpy(self.arrays[local][ids].copy()).permute(0,1,4,2,3).to(device).float()/255
        q=torch.from_numpy(self.query[ids]).to(device)
        boxes=torch.from_numpy(self.boxes[ids]).to(device)
        labels={key:torch.tensor([self.labels[int(i)][key] for i in ids],device=device)
                for key in ('task','xy','text','color','shape','state')}
        return (frames,roi,boxes,q),labels


def loss_fn(out,labels):
    import torch
    from torch.nn import functional as F
    task=labels['task'];loss=out.sum()*0
    for t in (0,3):
        mask=task==t
        if mask.any():loss=loss+F.mse_loss(out[mask,:2].sigmoid(),labels['xy'][mask].float())*10
    mask=task==1
    if mask.any():loss=loss+F.cross_entropy(out[mask,2:10],labels['text'][mask])
    mask=task==2
    if mask.any():
        loss=loss+F.cross_entropy(out[mask,10:16],labels['color'][mask])
        loss=loss+F.cross_entropy(out[mask,16:19],labels['shape'][mask])
        loss=loss+F.cross_entropy(out[mask,19:21],labels['state'][mask])
    return loss


def evaluate(model,data,device,mode='crf',batch_size=16):
    import torch
    model.eval();outputs=[];losses=[]
    with torch.no_grad():
        for start in range(0,len(data.labels),batch_size):
            ids=np.arange(start,min(start+batch_size,len(data.labels)))
            inputs,labels=data.batch(ids,mode,device)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
                out=model(*inputs)
                losses.append(float(loss_fn(out,labels)))
            outputs.append(out.float().cpu().numpy())
    out=np.concatenate(outputs);rows=data.labels;tasks=np.array([r['task'] for r in rows])
    xy=1/(1+np.exp(-out[:,:2]));gt=np.array([r['xy'] for r in rows])
    errors=np.linalg.norm(xy-gt,axis=1)
    text=out[:,2:10].argmax(-1)==np.array([r['text'] for r in rows])
    color=out[:,10:16].argmax(-1)==np.array([r['color'] for r in rows])
    shape=out[:,16:19].argmax(-1)==np.array([r['shape'] for r in rows])
    state=out[:,19:21].argmax(-1)==np.array([r['state'] for r in rows])
    m={'localization_l2':float(errors[tasks==0].mean()),'motion_l2':float(errors[tasks==3].mean()),
       'ocr_acc':float(text[tasks==1].mean()),'color_acc':float(color[tasks==2].mean()),
       'shape_acc':float(shape[tasks==2].mean()),'state_acc':float(state[tasks==2].mean()),
       'attribute_joint':float((color&shape&state)[tasks==2].mean()),'mean_batch_loss':float(np.mean(losses)),
       'n_cases':len(rows),'ocr_by_height':{}}
    for height in sorted(set(r['ink_height'] for r in rows if r['task']==1)):
        mask=np.array([r['task']==1 and r['ink_height']==height for r in rows])
        m['ocr_by_height'][str(height)]={'n':int(mask.sum()),'acc':float(text[mask].mean())}
    small=np.array([r['task']==0 and r['target_extent']<=24 for r in rows])
    m['small_target_l2']=float(errors[small].mean())
    # Fixed development selection scale. Each of the four tasks has equal weight.
    m['selection_score']=float((-m['localization_l2']-m['motion_l2']+m['ocr_acc']+
                               (m['color_acc']+m['shape_acc']+m['state_acc'])/3)/4)
    return m,{'outputs':out,'xy':xy,'l2':errors,'ocr_correct':text,
              'color_correct':color,'shape_correct':shape,'state_correct':state}


def run(args):
    import torch
    from legamer.adapters.hnets import VisionBacklogProbe
    torch.set_num_threads(4)
    torch.backends.cudnn.benchmark=False
    device='cuda' if torch.cuda.is_available() else 'cpu'
    root=Path(args.output);root.mkdir(parents=True,exist_ok=True)
    train=Cohort(args.data,'train');dev=Cohort(args.data,'dev')
    protocol={'phase':'Pilot','seed':714,'steps':args.steps,'batch_size':args.batch_size,
              'optimizer':'AdamW lr=0.0003 wd=0.01, default betas; clip1; AMP FP16 GradScaler init_scale128',
              'loss':'10*MSE xy per location/motion + CE OCR/color/shape/state, task masks',
              'model_dims':[64,96,1024],'ffn_mult':2,'device':device,
              'selection':'dev equal four-task score = (-locL2-motionL2+OCR+(color+shape+state)/3)/4',
              'v4':'include priors/ROI when respective dev score > V0; pick best V3 only if >V0',
              'practical_minimum':'pilot: no adoption claim from this single-seed short run; report paired changes and costs',
              'heldout':'not opened until configurations + V4 selected and all training complete',
              'input':'train global256 CRF20; ROI separately source512 cropped256 CRF20; prev/current for every arm',
              'raw512_caution':'same weights, different resolution: transfer control, not codec-only comparison',
              'shared_init':'V0 matching-name/shape tensors copied into each arm; mismatched patch kernel and slots freshly initialized',
              'torch':torch.__version__,'gpu':torch.cuda.get_device_name() if device=='cuda' else None,
              'data_manifest_sha256':hashlib.sha256((Path(args.data)/'manifest.json').read_bytes()).hexdigest()}
    if (root/'protocol.json').exists():raise RuntimeError('refuse overwriting prior run')
    dump(root/'protocol.json',protocol)
    torch.manual_seed(714);base=VisionBacklogProbe().state_dict()
    base={k:v.clone() for k,v in base.items()}
    configs={'V0':{},'V1':{'priors':True},'V2':{'roi':True},
             'V3_slots4':{'patch':16,'slots':4},'V3_slots8':{'patch':16,'slots':8}}
    trained={};dev_results={}

    def train_arm(name,config):
        torch.manual_seed(714);np.random.seed(714)
        model=VisionBacklogProbe(**config)
        own=model.state_dict();shared={k:v for k,v in base.items() if k in own and own[k].shape==v.shape}
        model.load_state_dict(shared,strict=False);model.to(device)
        opt=torch.optim.AdamW(model.parameters(),lr=3e-4,weight_decay=.01)
        scaler=torch.amp.GradScaler('cuda',init_scale=128,enabled=device=='cuda')
        rng=np.random.default_rng(2000);logs=[];skips=0
        if device=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        start=time.perf_counter()
        for step in range(1,args.steps+1):
            # Every batch contains all four tasks (no missing-task loss weight drift).
            ids=np.concatenate([rng.choice(np.arange(t,len(train.labels),4),args.batch_size//4,replace=True) for t in range(4)])
            inputs,labels=train.batch(ids,'crf',device);model.train();opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device,dtype=torch.float16,enabled=device=='cuda'):
                out=model(*inputs);loss=loss_fn(out,labels)
            scaler.scale(loss).backward();scaler.unscale_(opt)
            gn=torch.nn.utils.clip_grad_norm_(model.parameters(),1.)
            if not torch.isfinite(loss) or not torch.isfinite(gn):skips+=1
            scaler.step(opt);scaler.update()
            if step%50==0 or step==1:
                row={'arm':name,'step':step,'loss':float(loss.detach()),'grad_norm':float(gn),'skips':skips,'seconds':time.perf_counter()-start}
                logs.append(row);print(json.dumps(row),flush=True)
        if device=='cuda':torch.cuda.synchronize()
        seconds=time.perf_counter()-start
        peak={'allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0,
              'reserved_mib':torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else 0}
        metrics,_=evaluate(model,dev,device)
        dump(root/(name+'_dev.json'),metrics);dump(root/(name+'_train.json'),logs)
        torch.save(model.cpu().state_dict(),root/(name+'.pt'))
        trained[name]={'config':config,'train_seconds':seconds,'peak_train':peak,'skips':skips,
                       'params':sum(p.numel() for p in model.parameters()),'shared_tensors':len(shared)}
        dev_results[name]=metrics
        del opt,scaler,model
        if device=='cuda':torch.cuda.empty_cache()

    for name,config in configs.items():train_arm(name,config)
    v4={}
    for arm,key in [('V1','priors'),('V2','roi')]:
        if dev_results[arm]['selection_score']>dev_results['V0']['selection_score']:v4[key]=True
    best=max(('V3_slots4','V3_slots8'),key=lambda n:dev_results[n]['selection_score'])
    if dev_results[best]['selection_score']>dev_results['V0']['selection_score']:v4.update(configs[best])
    dump(root/'v4_selection.json',{'dev':dev_results,'v4_config':v4,'heldout_opened':False})
    train_arm('V4',v4)
    if args.dev_only:
        dump(root/'dev_only.json',trained);return
    test=Cohort(args.data,'test');results={}
    for name,meta in trained.items():
        model=VisionBacklogProbe(**meta['config']);model.load_state_dict(torch.load(root/(name+'.pt'),map_location='cpu',weights_only=True));model.to(device).eval()
        if device=='cuda':torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
        tracks={}
        for mode in ('crf','resize','raw'):
            metrics,raw=evaluate(model,test,device,mode)
            tracks[mode]=metrics;np.savez_compressed(root/(name+'_'+mode+'_predictions.npz'),**raw)
        inputs,_=test.batch(np.array([0]),'crf',device)
        with torch.no_grad():
            for _ in range(5):model(*inputs)
            if device=='cuda':torch.cuda.synchronize()
            times=[]
            for _ in range(20):
                t=time.perf_counter();model(*inputs)
                if device=='cuda':torch.cuda.synchronize()
                times.append((time.perf_counter()-t)*1000)
        results[name]={'training':meta,'test':tracks,'latency_fp32':{'median_ms_pair':float(np.median(times)),
                      'ms_source_frame':float(np.median(times)/2),'p95_ms_pair':float(np.quantile(times,.95)),
                      'excludes':'disk/CPU batch loading; includes frontend, ROI encoder and task head'},
                      'peak_eval':{'allocated_mib':torch.cuda.max_memory_allocated()/2**20 if device=='cuda' else 0,
                                   'reserved_mib':torch.cuda.max_memory_reserved()/2**20 if device=='cuda' else 0}}
        dump(root/'results.json',results);print(json.dumps({'evaluated':name,'crf':tracks['crf']}),flush=True)
        del model
        if device=='cuda':torch.cuda.empty_cache()


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('command',choices=('prepare','run'))
    parser.add_argument('--data',required=True);parser.add_argument('--output')
    parser.add_argument('--font',default=r'C:\Windows\Fonts\consola.ttf')
    parser.add_argument('--counts',nargs=3,type=int,default=[768,192,384])
    parser.add_argument('--steps',type=int,default=2000);parser.add_argument('--batch-size',type=int,default=16)
    parser.add_argument('--dev-only',action='store_true');args=parser.parse_args()
    if args.command=='prepare':prepare(args.data,args.font,args.counts)
    else:
        if args.batch_size<4 or args.batch_size%4:parser.error('batch size must be a positive multiple of four')
        if not args.output or args.steps<1:parser.error('positive steps and output required')
        run(args)
