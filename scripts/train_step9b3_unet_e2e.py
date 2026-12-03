"""Train-only fail-fast sanity then bounded live-current-eye E2E Confirm."""
import os,sys,json,time,gc,argparse,random,hashlib
from pathlib import Path
from dataclasses import replace
import numpy as np
from PIL import Image,ImageDraw
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
os.environ.setdefault('LEGAMER_FFMPEG',r'E:\Apps\ffmpeg\ffmpeg-9.0.2-full_build\bin\ffmpeg.exe')
REPO=Path(r'E:\dev\leGamer');sys.path[:0]=[str(REPO/'src'),str(REPO/'scripts')]
import torch
from torch.nn import functional as F
from legamer.adapters.hnets import LearnedHiTPrecisionBridge
from legamer.core.codec import ActionState,ActionStep,MOTION
from legamer.envs.memory_cue import MemoryCueEnv,MemoryCueOracle,balanced_memory_cases
import profile_step9a_center_latency as base
import eval_memory_ablation as memory_driver
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step9b3_unet_e2e')
COLORS=[('red',(230,56,46)),('blue',(38,115,242)),('yellow',(242,204,30)),('green',(38,204,97))]
SHAPES=('square','circle','triangle')
def write(name,data):(ROOT/name).write_text(json.dumps(data,indent=2),encoding='utf8')
def seed(n=3901):random.seed(n);np.random.seed(n);torch.manual_seed(n);torch.cuda.manual_seed_all(n)

def wide_case(index,*,split='train'):
    """Native RGB, no stretching. Labels returned outside the policy sample."""
    if split not in ('train','pilot'):raise ValueError('training factory never opens heldout')
    rng=np.random.default_rng((550000 if split=='train' else 650000)+index)
    w,h=768,432;im=Image.new('RGB',(w,h),(25,27,30));draw=ImageDraw.Draw(im)
    color_id=index%4;shape_id=(index//4)%3;size=(12,18,24)[(index//12)%3]
    locations=[]
    for j in range(6):
        locations.append((int(65+(j%3)*280+rng.integers(-35,36)),int(70+(j//3)*260+rng.integers(-30,31))))
    choice=int(rng.integers(6));x,y=locations[choice];x=min(x,w-size-2);y=min(y,h-size-2)
    target=np.array([x+(size-1)/2,y+(size-1)/2],np.float32)
    codes=[c*3+s for c in range(4) for s in range(3) if (c,s)!=(color_id,shape_id)]
    rng.shuffle(codes)
    for j,(px,py) in enumerate(locations):
        if j==choice:ci,si,extent=color_id,shape_id,size
        else:ci,si,extent=codes[j]//3,codes[j]%3,int(rng.choice([12,18,24,30]))
        px=min(px,w-extent-2);py=min(py,h-extent-2);box=(px,py,px+extent-1,py+extent-1)
        if si==0:draw.rectangle(box,fill=COLORS[ci][1],outline=(230,230,230))
        elif si==1:draw.ellipse(box,fill=COLORS[ci][1],outline=(230,230,230))
        else:draw.polygon([(px+extent//2,py),(px,py+extent-1),(px+extent-1,py+extent-1)],fill=COLORS[ci][1],outline=(230,230,230))
        draw.text((px,max(0,py-12)),chr(65+j),fill=(180,185,190))
    mode=index%3
    if mode==0:cursor=target+rng.uniform(-2,2,2)
    elif mode==1:cursor=target+rng.uniform(-28,28,2)
    else:cursor=rng.uniform([0,0],[w-1,h-1])
    cursor=np.clip(cursor,[0,0],[w-1,h-1]);inside=(x<=cursor[0]<x+size and y<=cursor[1]<y+size)
    dx=MOTION.quantize(0 if inside else float(target[0]-cursor[0]));dy=MOTION.quantize(0 if inside else float(target[1]-cursor[1]))
    commands=(3 if inside else 0,)+(0,)*62
    state=ActionState(supported=(True,)+(False,)*62,cursor_uv=tuple(cursor/np.array([w-1,h-1])),width=w,height=h)
    frame=np.array(im).transpose(2,0,1).copy();images=np.zeros((4,3,h,w),np.uint8);images[-1]=frame
    goal=f'Click the {COLORS[color_id][0]} {SHAPES[shape_id]} button.'
    sample=dict(images=images,frame_ids=(None,None,None,f'wide-{split}-{index}'),goal_text=goal,state=state,episode_id=f'wide-{split}-{index}',decision_ns=0,target_version='wide-v1',control_source='demo',input_epoch=1,frame_available_ns=(-1,-1,-1,0),frame_target_versions=(None,None,None,'wide-v1'))
    return sample,ActionStep('target',0,dx=dx,dy=dy,commands=commands),target/np.array([w-1,h-1],np.float32)

def build():
    seed();p=base.build('off');state=p.vision.state_dict()
    eye=LearnedHiTPrecisionBridge(p.lm.cfg.center.dim).cuda()
    loaded=eye.load_state_dict(state,strict=False)
    assert not loaded.unexpected_keys and all(k.startswith(('reduction.','reconstruction_decoder.','readout_fusion.')) for k in loaded.missing_keys)
    # Own old deep decoder layers initialize compatible keys; learned U-Net skips are new.
    prior=torch.load(Path(r'E:\dev\ml_proj\runs\legamer_step9b2_joint_vision\confirm-policy.pt'),map_location='cpu',weights_only=True)
    dec={k[len('vision.'):]:v for k,v in prior.items() if k.startswith('vision.reconstruction_decoder.layers.')}
    eye.load_state_dict(dec,strict=False)
    p.vision=eye;p.vision_backend='hit_learned'
    p.requires_grad_(True);p.lm.requires_grad_(False).eval();p.train();p.reset_memory()
    return p

def optimizer(p,*,sanity):
    groups=[];used=set()
    def add(values,lr,name):
        values=list(values);groups.append(dict(params=values,lr=lr,name=name));used.update(id(v) for v in values)
    add(p.vision.reconstruction_decoder.parameters(),.001,'decoder')
    add([v for n,v in p.vision.named_parameters() if n.startswith(('encoder.','reduction.','priors.'))],.0003 if sanity else .00005,'encoder')
    add([v for n,v in p.vision.named_parameters() if not n.startswith(('encoder.','reduction.','priors.','reconstruction_decoder.','offset.'))],.002 if sanity else .0003,'readout')
    add(p.vision.offset.parameters(),.0001,'offset')
    add(p.action.parameters(),.0003,'action')
    add([v for name in ('goal_text_projection','goal_projection','vision_adapter','fusion') for v in getattr(p,name).parameters()],.003 if sanity else .0003,'bridges')
    assert used=={id(v) for v in p.parameters() if v.requires_grad}
    return torch.optim.AdamW(groups,weight_decay=1e-5)

def batch_visual(p,rows):
    images=torch.tensor(np.stack([r[0]['images'][-1] for r in rows]),device='cuda').float()/255
    goals=[]
    for s,_,_ in rows:
        ids=torch.tensor([list(s['goal_text'].encode())],device='cuda')
        goals.append(p.goal_text_projection(p.lm.embed(ids).mean(1).float()))
    goal=torch.cat(goals);context=torch.zeros(len(rows),p.lm.cfg.center.dim,device='cuda')
    details=p.vision.forward_details(images,goal,(.5,.5),context)
    uv=torch.tensor(np.stack([r[2] for r in rows]),device='cuda')
    loc=p.vision.localization_loss(details,uv,images.shape[-2:])
    return loc,details,images

def save_weights(p,name):torch.save({k:v.detach().cpu() for k,v in p.state_dict().items() if not k.startswith('lm.')},ROOT/name)

def step_optimizer(p,opt,scaler,loss):
    scaler.scale(loss).backward();scaler.unscale_(opt)
    grad=torch.nn.utils.clip_grad_norm_([v for v in p.parameters() if v.requires_grad],5.)
    before=scaler.get_scale();scaler.step(opt);scaler.update()
    assert not p.lm.training and not any(v.requires_grad for v in p.lm.parameters())
    return int(scaler.get_scale()<before),float(grad)

def sanity_eval(p,rows):
    p.eval();values=[];hits=0
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        for begin in range(0,len(rows),4):
            part=rows[begin:begin+4];loc,details,images=batch_visual(p,part)
            values.append({k:float(loc[k]) for k in ('loss','heat','entropy','kl','offset','sanity_loss')})
            xy=details[0].slot_coords[:,2].float().cpu().numpy()*np.array([767,431])
            gt=np.stack([r[2] for r in part])*np.array([767,431])
            sizes=np.array([(12,18,24)[(i//12)%3] for i in range(begin,begin+len(part))])
            lower=gt-((sizes-1)/2)[:,None];upper=lower+sizes[:,None]
            hits+=int(np.all((xy>=lower)&(xy<upper),axis=1).sum())
    p.train();out={k:float(np.mean([v[k] for v in values])) for k in values[0]}
    out.update(hits=hits,total=len(rows),hit_rate=hits/len(rows));out['passes']=out['sanity_loss']<.8 and out['hit_rate']>=.85
    return out

def sanity_run(p,attempt):
    recipe=dict(phase='train-only sanity',steps=200,batch=4,subset_indices=list(range(36)),threshold='approved KL(CE-entropy)+2offset<.8 AND hits>=85%',original_CE_and_entropy_retained=True,readout_stride=p.vision.spatial_stride,offset_lr=.0001,offset_reset=(attempt=='stride8'),heldout_opened=False,optimizer='AdamW encoder3e-4/readout2e-3/bridges3e-3/decoder1e-3;clip5;FP16/scaler32',checkpoints='initial then final200 only; no intermediate heldout selection',attempt=attempt)
    write(f'sanity-{attempt}-recipe.json',recipe);rows=[wide_case(i) for i in range(36)]
    initial=sanity_eval(p,rows);write(f'sanity-{attempt}-initial.json',initial)
    opt=optimizer(p,sanity=True);scaler=torch.amp.GradScaler('cuda',init_scale=32);rng=np.random.default_rng(3902)
    start=time.monotonic();logs=[];skips=0;torch.cuda.reset_peak_memory_stats()
    for tick in range(200):
        p.reset_memory();opt.zero_grad(set_to_none=True);selected=[rows[int(i)] for i in rng.choice(36,4,replace=False)]
        with torch.autocast('cuda',dtype=torch.float16):
            loc,_,images=batch_visual(p,selected);recon=p.vision.reconstruction_loss(images,weight=.1)
            loss=loc['loss']+recon['loss']
        skip,gn=step_optimizer(p,opt,scaler,loss);skips+=skip
        if tick==0 or (tick+1)%25==0:
            row=dict(step=tick+1,loss=float(loss.detach()),ce=float(loc['heat'].detach()),entropy=float(loc['entropy'].detach()),kl=float(loc['kl'].detach()),offset=float(loc['offset'].detach()),sanity=float(loc['sanity_loss'].detach()),grad=gn,skips=skips,seconds=time.monotonic()-start)
            logs.append(row);write(f'sanity-{attempt}-training.json',logs);print(json.dumps(row),flush=True)
    result=sanity_eval(p,rows);result.update(skips=skips,seconds=time.monotonic()-start,peak_allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,heldout_opened=False)
    write(f'sanity-{attempt}-final.json',result);save_weights(p,f'sanity-{attempt}-policy.pt')
    p.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        x=torch.tensor(rows[0][0]['images'][-1:].copy(),device='cuda').float()/255
        rgb=p.vision.reconstruction_loss(x)['rgb'][0]
        for name,im in [('target',x[0]),('reconstruction',rgb)]:Image.fromarray((im.float().cpu().clamp(0,1).numpy().transpose(1,2,0)*255).round().astype(np.uint8)).save(ROOT/f'sanity-{attempt}-768x432-{name}.png')
    print('SANITY FINAL '+json.dumps(result),flush=True)
    return result

if __name__=='__main__':
    ap=argparse.ArgumentParser();ap.add_argument('--mode',choices=['sanity'],required=True);ap.add_argument('--attempt',default='stride16');args=ap.parse_args()
    ROOT.mkdir(exist_ok=True,parents=True);torch.set_num_threads(2);p=build()
    if args.attempt=='stride8':
        loaded=p.load_state_dict(torch.load(ROOT/'sanity-stride16-policy.pt',map_location='cuda',weights_only=True),strict=False)
        assert not loaded.unexpected_keys and all(k.startswith(('lm.','vision.readout_fusion.')) for k in loaded.missing_keys)
        torch.nn.init.zeros_(p.vision.offset.weight);torch.nn.init.zeros_(p.vision.offset.bias)
    sanity_run(p,args.attempt)
