"""Fixed high-resolution product-route, gradient, precision and retention checks."""
import os,sys,time,json,gc,copy
from pathlib import Path
from PIL import Image,ImageDraw,ImageFont
import numpy as np
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
os.environ['LEGAMER_FFMPEG']=r'E:\Apps\ffmpeg\ffmpeg-9.0.2-full_build\bin\ffmpeg.exe'
repo=Path(__file__).resolve().parents[1];sys.path[:0]=[str(repo/'src'),str(repo/'scripts')]
import torch
from torch.nn import functional as F
import profile_step9a_center_latency as d
from legamer.adapters.hnets import LearnedHiTPrecisionBridge
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step9b3_unet_e2e');torch.set_num_threads(2)
def write(name,value):(ROOT/name).write_text(json.dumps(value,indent=2),encoding='utf8')
def upgrade(p):
    p.vision=LearnedHiTPrecisionBridge(p.lm.cfg.center.dim).cuda();p.vision_backend='hit_learned'
    loaded=p.load_state_dict(torch.load(ROOT/'confirm-policy.pt',weights_only=True,map_location='cuda'),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith('lm.') for k in loaded.missing_keys)
    p.eval();p.reset_memory();return p

def wide_sample(s):
    frames=[]
    for raw in s['images']:
        image=Image.fromarray(raw.transpose(1,2,0));image=image.resize((432,432),Image.Resampling.BILINEAR)
        canvas=Image.new('RGB',(768,432),(25,25,25));canvas.paste(image,(168,0));frames.append(np.array(canvas).transpose(2,0,1))
    return dict(s,images=np.stack(frames))

def precision(p,legacy,legacy_goal_projection):
    """Heldout one red reference among disjoint-color distractors, native pixels."""
    recipe=dict(phase='Confirm',count=48,seed_base=991000,canvas=[768,432],target_extents=[12,18,24],reference='Click the red square button.',primary='report pixel median/P95, box hits; no tuning or threshold changes',comparison='previous B_hit aspect-preserving256 letterbox vs learned eye native768',notes='target labels only in evaluator, model sees RGB/text/cursor/context')
    write('precision-recipe.json',recipe)
    rows=[];p.eval();legacy.eval()
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
        ids=torch.tensor([list(recipe['reference'].encode())],device='cuda');embedding=p.lm.embed(ids).mean(1).float();goal=p.goal_text_projection(embedding);legacy_goal=legacy_goal_projection(embedding)
        for i in range(48):
            rng=np.random.default_rng(991000+i);im=Image.new('RGB',(768,432),(25,27,30));draw=ImageDraw.Draw(im)
            size=recipe['target_extents'][i%3];x=int(rng.integers(10,758-size));y=int(rng.integers(10,422-size))
            draw.rectangle((x,y,x+size-1,y+size-1),fill=(230,56,46),outline=(230,230,230))
            for j in range(4):
                dx=int(rng.integers(0,740));dy=int(rng.integers(0,404));color=[(38,115,242),(38,204,97),(242,204,30),(170,70,205)][j]
                # Distractors never occlude the measured target.
                if abs(dx-x)<40 and abs(dy-y)<40:continue
                draw.ellipse((dx,dy,dx+20,dy+20),fill=color)
            target=np.array([x+(size-1)/2,y+(size-1)/2]);xy={}
            for name,eye in [('legacy',legacy),('learned',p.vision)]:
                inp=im
                if name=='legacy':
                    inp=Image.new('RGB',(256,256),(25,27,30));inp.paste(im.resize((256,144),Image.Resampling.BILINEAR),(0,56))
                a=torch.tensor(np.array(inp).transpose(2,0,1).copy(),device='cuda').float()[None]/255
                packet=eye(a,legacy_goal if name=='legacy' else goal,(.5,.5),torch.zeros(1,1024,device='cuda'));uv=packet.slot_coords[0,2].float().cpu().numpy()
                if name=='legacy':point=(uv*255-np.array([0,56])+.5)*3-.5
                else:point=uv*np.array([767,431])
                xy[name]=dict(point=point.tolist(),error_px=float(np.linalg.norm(point-target)),hit=bool(x<=point[0]<x+size and y<=point[1]<y+size))
            rows.append(dict(index=i,size=size,target=target.tolist(),bbox=[x,y,x+size,y+size],**xy))
            if i<4:im.save(ROOT/f'precision-frame-{i}.png')
    result={name:dict(n=48,hits=sum(row[name]['hit'] for row in rows),median_px=float(np.median([row[name]['error_px'] for row in rows])),p95_px=float(np.percentile([row[name]['error_px'] for row in rows],95))) for name in ('legacy','learned')}
    write('precision.json',dict(recipe=recipe,summary=result,rows=rows));print('PRECISION '+json.dumps(result),flush=True)

if __name__=='__main__':
    recipe=dict(phase='Confirm',order=['off','auto','auto','off'],ticks=64,warm_exclude=8,shape=[432,768],four_tokens=True,inputs='same train400 samples in native768 canvas, square content enlarged equally in both axes and centered; no stretch',tuning_budget=0,primary='wall p50<=200ms; training allocated<4500MiB; Gate14/14+8/8; hidden/actions parity')
    write('runtime-recipe.json',recipe)
    p=d.build('off');legacy=p.vision;legacy_goal_projection=copy.deepcopy(p.goal_text_projection).eval();p=upgrade(p);p.requires_grad_(False)
    precision(p,legacy,legacy_goal_projection);del legacy,legacy_goal_projection;gc.collect();torch.cuda.empty_cache()
    calls=[];hook=p.vision.reconstruction_decoder.register_forward_hook(lambda *a:calls.append(1));episodes=[];ref=[];maxhidden=0.
    for number,mode in enumerate(recipe['order']):
        p.realtime_accel=mode;p.reset_memory();p.profile_latency=True;torch.cuda.reset_peak_memory_stats();ticks=[]
        with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
            for i,s in enumerate(d.samples()):
                s=wide_sample(s);torch.cuda.synchronize();start=time.perf_counter();action=p.predict(s);torch.cuda.synchronize();wall=(time.perf_counter()-start)*1000
                hidden=p.session.last_hidden.detach().cpu()
                if number==0:ref.append((hidden,action))
                else:
                    maxhidden=max(maxhidden,float((hidden.float()-ref[i][0].float()).abs().max()))
                    assert torch.allclose(hidden,ref[i][0],atol=1e-4,rtol=1e-4) and action==ref[i][1]
                ticks.append(dict(tick=i,wall=wall,**p.last_timings))
        episodes.append(dict(mode=mode,ticks=ticks,allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20))
        write('runtime-partial.json',episodes);print('RUNTIME '+json.dumps(dict(mode=mode,p50=float(np.median([t['wall'] for t in ticks[8:]])))),flush=True)
    hook.remove();assert not calls
    agg={mode:dict(stats=d.stats([{k:t[k] for k in ('wall','vision','center','action')} for e in episodes if e['mode']==mode for t in e['ticks'][8:]]),hz=1000/np.mean([t['wall'] for e in episodes if e['mode']==mode for t in e['ticks'][8:]]),allocated_mib=max(e['allocated_mib'] for e in episodes if e['mode']==mode),reserved_mib=max(e['reserved_mib'] for e in episodes if e['mode']==mode),cold_ms=[e['ticks'][0]['wall'] for e in episodes if e['mode']==mode]) for mode in ('off','auto')}
    write('runtime.json',dict(aggregate=agg,episodes=episodes,hidden_maxabs=maxhidden,actions_exact=192,decoder_calls=0,latency_pass=agg['auto']['stats']['wall']['p50']<=200))
    # Actual full policy training, not just the tiny isolated RGB decoder.
    p.train();p.vision.requires_grad_(True);p.action.requires_grad_(True);p.reset_memory();p.profile_latency=False
    s,target=next(d.gate.goal_demonstrations(400));s=wide_sample(s);torch.cuda.reset_peak_memory_stats()
    from eval_step8_policy_bridge import action_loss
    with torch.autocast('cuda',dtype=torch.float16):
        task=action_loss(p,s,target)
        rgb=torch.tensor(s['images'][-1:].copy(),device='cuda').float()/255
        aux=p.vision.reconstruction_loss(rgb,weight=.1)
        loss=task+aux['loss']
    loss.backward();torch.cuda.synchronize()
    grad=p.vision.reduction.stages[0][0].weight.grad
    train=dict(loss=float(loss.detach()),task_loss=float(task.detach()),recon_l1=float(aux['l1'].detach()),allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,downsample_grad_norm=float(grad.float().norm()),finite=bool(torch.isfinite(grad).all()),checkpoint_center=p.session.checkpoint_center,checkpoint_eye=p.vision.use_checkpoint)
    write('full-training-peak.json',train);print('TRAINING '+json.dumps(train),flush=True)
    del aux,loss,task; p.zero_grad(set_to_none=True);p.requires_grad_(False).eval();p.reset_memory();gc.collect();torch.cuda.empty_cache()
    # Preserve pretrained task heads: no task fine-tuning against these gates.
    retention={};reference=d.build('off')
    for name,subject in [('legacy',reference),('learned',p)]:
        subject.realtime_accel='off';subject.reset_memory()
        with torch.no_grad():goals=d.gate.goals(subject);memory=d.gate.memories(subject)
        retention[name]=dict(goals=goals,memory=memory);write('retention-partial.json',retention)
        print('RETENTION '+json.dumps(dict(name=name,goals=goals['clean'],memory=memory['clean'])),flush=True)
    write('retention.json',dict(results=retention,exact=retention['legacy']==retention['learned'],passes=retention['learned']['goals']['clean']==14 and retention['learned']['memory']['clean']==8))
    print('UNET LIVE E2E EVALUATION COMPLETE',flush=True)
