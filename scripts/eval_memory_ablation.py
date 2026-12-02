"""Frozen single-seed GPU Pilot, not a confirmation or historical paired comparison."""

import argparse,sys,os,json,time,random,gc,hashlib

from pathlib import Path

from dataclasses import replace

import numpy as np

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

os.environ.setdefault('LEGAMER_HNETS_SOURCE','E:/dev/H-nets')

import torch

import torch.nn.functional as F

from legamer.adapters.hnets import HNetBCPolicy,VisionHiTConfig

from legamer.core.codec import ActionStep,ActionState,MOTION,VirtualExecutor

from legamer.core.schema import FrameRecord

from legamer.dataset.window import ObservationAssembler

from legamer.envs.memory_cue import MemoryCueEnv,MemoryCueOracle,balanced_memory_cases

from legamer.envs.synthetic_ui import SyntheticUIEnv

from legamer.runtime.synthetic_rollout import rollout



CHECKPOINT=Path('E:/dev/ml_proj/checkpoints/3L_150M_local_cont/step_05000.pt')

RECIPE=dict(phase='Pilot',seed=777,goal_updates=120,goal_accum=4,memory_updates=24,train_delay=8,tbptt=16,

    eval_delays=[8,12,20],eval_per_delay=12,primary='heldout first-choice closed-loop success',

    lr=.001,goal_lr=.001,amp='cuda fp16 + GradScaler',trainable_memory='decoder + fusion + spatial + MEM; HiT/goal/state bridges frozen',

    wait_loss_weight=.05,choice_loss_weight=1.,goal_loss='H0 motion +2x LMB CE +.25wheel +.1text',

    memory_tokens=[0,0,8],arms=['A_stateless','B_persistent','C_mem8'],center_budget=256,peak_limit_mib=4800,

    single_seed=True,balanced_cue_cross=True,center_checkpoint=True,wall_budget_minutes=65,minimum_effect='pilot only; no confirmatory claim',

    train_cases='6layouts100..105 crossedcue0..3',heldout_seeds='3layouts10000..10002 +1000*delay_index crossedcue0..3; synthetic20000..20003; goal-grid30000..30003',

    input_contract='pixels + goal + observed cursor/held + causal four-frame window; no phase/cue/target input')





def write(path,value):path.write_text(json.dumps(value,indent=2,allow_nan=False),encoding='utf-8')

def emit(out,value):

    print(json.dumps(value,allow_nan=False),flush=True)

    with (out/'events.jsonl').open('a',encoding='utf-8') as f:f.write(json.dumps(value,allow_nan=False)+'\n')

def seed():random.seed(777);np.random.seed(777);torch.manual_seed(777);torch.cuda.manual_seed_all(777)

def make(mem=0):

    seed();vc=VisionHiTConfig(patch_size=32,d_lv1=32,d_lv2=48,d_lv3=1024,heads_lv1=4,heads_lv2=4,heads_lv3=16,num_slots=2,window_size=2,ffn_mult=1.)

    return HNetBCPolicy.from_checkpoint(CHECKPOINT,vision_cfg=vc,num_mem_tokens=mem)

def sample(obs,state,episode,tick,frames,pictures):

    now=tick*50_000_000;fid=f'{episode}:{tick}'

    frames.append(FrameRecord(fid,episode,'screen',tick,now,now,obs.target_version));pictures[fid]=obs.image

    # Only the four-frame observation window is retained by this host.

    frames[:]=frames[-4:]

    for old in list(pictures):

        if old not in {r.frame_id for r in frames}:del pictures[old]

    return ObservationAssembler().assemble(episode,now,frames,pictures.__getitem__,goal_text=obs.goal_text,state=state)

def head_loss(policy,s,target):

    hidden,state=policy.features(s);mask=torch.tensor([[True,False,False,False]],device='cuda')

    z=policy.action(hidden,[state],valid_steps=mask)

    ce=lambda key,value:F.cross_entropy(z[key][:,0].float(),torch.tensor([value],device='cuda'))

    return (ce('dx_logits',target.dx)+ce('dy_logits',target.dy))/2+2*F.cross_entropy(z['channel_logits'][:,0,0].float(),torch.tensor([target.commands[0]],device='cuda'))+.25*ce('wheel_logits',1)+.1*F.binary_cross_entropy_with_logits(z['text_commit_gate'][:,0].float(),torch.zeros(1,device='cuda'))

def step_optimizer(policy,opt,scaler):

    scaler.unscale_(opt);grad=torch.nn.utils.clip_grad_norm_([p for p in policy.parameters() if p.requires_grad],1.)

    if not torch.isfinite(grad):raise RuntimeError('nonfinite gradient')

    before=scaler.get_scale();scaler.step(opt);scaler.update()

    return int(scaler.get_scale()<before)

def capacity():

    peak=torch.cuda.max_memory_allocated()/2**20

    if peak>RECIPE['peak_limit_mib']:raise RuntimeError(f'VRAM safety limit: {peak:.1f}MiB')

    return dict(allocated_mib=peak,reserved_mib=torch.cuda.max_memory_reserved()/2**20)

def warm_data(i,j):

    env=SyntheticUIEnv();env.reset(i*4+j,'train',('click','toggle','drag')[(i+j)%3])

    rng=random.Random(i*123+j);target=env._target()

    if j%2:env.cursor=tuple(min(255,max(0,v+rng.uniform(-2,2))) for v in (target.handle if target.kind=='slider' else target.center))

    obs=env.observe();tx,ty=target.handle if target.kind=='slider' else target.center;x,y=env.cursor;commands=[0]*63

    if abs(tx-x)<=3 and abs(ty-y)<=3:commands[0]=1 if target.kind=='slider' else 3;dx=dy=16

    else:dx=MOTION.quantize(tx-x);dy=MOTION.quantize(ty-y)

    if target.kind=='slider' and j%4==3:

        # Known drag-in-progress recovery snapshot, never a future target input.

        held=(True,)+(False,)*62;state=ActionState(cursor_uv=obs.cursor_uv,held=held,owned=held,supported=(True,)+(False,)*62)

        tx=target.bbox[2]-8;dx=MOTION.quantize(tx-x);dy=MOTION.quantize(ty-y);commands[0]=2 if abs(tx-x)<=3 else 0

    else:state=ActionState(cursor_uv=obs.cursor_uv,supported=(True,)+(False,)*62)

    return sample(obs,state,f'goal-train-{i}-{j}',0,[],{}),ActionStep('train',0,dx,dy,tuple(commands))



def train_warm(out,deadline,smoke=False):

    p=make();p.train();torch.nn.init.xavier_uniform_(p.action.decoder.condition.weight,gain=.25);torch.nn.init.zeros_(p.action.decoder.condition.bias)

    opt=torch.optim.AdamW([v for v in p.parameters() if v.requires_grad],lr=RECIPE['goal_lr']);scaler=torch.amp.GradScaler('cuda');skips=0

    for i in range(2 if smoke else RECIPE['goal_updates']):

        if time.monotonic()>deadline:raise TimeoutError('frozen wall budget reached')

        opt.zero_grad(set_to_none=True);losses=[]

        for j in range(RECIPE['goal_accum']):

            p.reset_memory();s,t=warm_data(i,j)

            with torch.autocast('cuda',dtype=torch.float16):loss=head_loss(p,s,t)/RECIPE['goal_accum']

            if not torch.isfinite(loss):raise RuntimeError('nonfinite goal loss')

            scaler.scale(loss).backward();losses.append(float(loss.detach())*RECIPE['goal_accum'])

        skips+=step_optimizer(p,opt,scaler);capacity()

        if (i+1)%10==0 or smoke:emit(out,dict(stage='goal_train',update=i+1,loss=float(np.mean(losses)),skips=skips,**capacity()))

    torch.save(p.learned_state_dict(),out/'warm.pt');stats=dict(updates=i+1,skips=skips,**capacity())

    p.reset_memory();del opt,p;gc.collect();torch.cuda.empty_cache();return stats



def train_arm(out,arm,deadline,smoke=False):

    mem=8 if arm.startswith('C') else 0;p=make(mem);loaded=p.load_state_dict(torch.load(out/'warm.pt',weights_only=True),strict=False)

    assert not loaded.unexpected_keys and all(k.startswith(('lm.','memory.')) for k in loaded.missing_keys)

    p.requires_grad_(False)

    for m in (p.action.decoder,p.fusion,p.spatial_keys,p.spatial_query,p.spatial_projection,p.memory):m.requires_grad_(True)

    p.train();opt=torch.optim.AdamW([v for v in p.parameters() if v.requires_grad],lr=RECIPE['lr']);scaler=torch.amp.GradScaler('cuda');skips=0

    torch.cuda.reset_peak_memory_stats();oracle=MemoryCueOracle()

    cases=balanced_memory_cases(RECIPE['memory_updates'],seed_base=100)
    for update,(scene_seed,cue) in enumerate(cases[:1] if smoke else cases):

        if time.monotonic()>deadline:raise TimeoutError('frozen wall budget reached')

        env=MemoryCueEnv();env.reset(scene_seed,delay_ticks=RECIPE['train_delay'],cue_index=cue)

        p.reset_memory();opt.zero_grad(set_to_none=True);frames=[];pictures={};losses=[];chunk=[]

        with p.memory_chunk():

            while not env.done:

                if arm.startswith('A'):p.reset_memory('stateless_baseline')

                phase=env.phase;s=sample(env.observe(),env.action_state(),f'memory-train-{update}',env.tick,frames,pictures);target=oracle.act(env)

                with torch.autocast('cuda',dtype=torch.float16):loss=head_loss(p,s,target)*(RECIPE['wait_loss_weight'] if phase!='choice' else 1.)

                if not torch.isfinite(loss):raise RuntimeError('nonfinite memory loss')

                losses.append(float(loss.detach()));chunk.append(loss);env.step(target)

                if len(chunk)==RECIPE['tbptt'] or env.done:

                    scaler.scale(torch.stack(chunk).sum()/4).backward();p.detach_memory();chunk=[]

            skips+=step_optimizer(p,opt,scaler)

        env.close();capacity()

        if (update+1)%5==0 or smoke:emit(out,dict(stage='memory_train',arm=arm,update=update+1,loss=float(np.sum(losses)),skips=skips,**capacity()))

    torch.save(p.learned_state_dict(),out/(arm+'.pt'));stats=dict(updates=update+1,skips=skips,**capacity())

    p.reset_memory();del opt,p;gc.collect();torch.cuda.empty_cache();return stats



def metrics(results,timings):

    total=len(results);attempts=sum(r['clicks'] for r in results);false=sum(r['false_clicks'] for r in results)

    mean=lambda key:float(np.mean([t.get(key,0) for t in timings])) if timings else None

    return dict(success=sum(r['success'] for r in results),total=total,success_rate=sum(r['success'] for r in results)/total if total else None,

        false_clicks=false,click_attempts=attempts,false_click_rate=false/attempts if attempts else None,

        latency_ms={key:mean(key) for key in ('vision','center','memory','action','total')},

        latency_p95_ms=float(np.percentile([t['total'] for t in timings],95)) if timings else None,**capacity())

def eval_arm(out,arm,deadline):

    p=make(8 if arm.startswith('C') else 0);p.load_state_dict(torch.load(out/(arm+'.pt'),weights_only=True),strict=False);p.eval();p.profile_latency=True

    torch.cuda.reset_peak_memory_stats();results=[];timings=[]

    with torch.no_grad():

        for index,delay in enumerate(RECIPE['eval_delays']):

            for j,(scene_seed,cue) in enumerate(balanced_memory_cases(RECIPE['eval_per_delay'],seed_base=10000+1000*index)):

                if time.monotonic()>deadline:raise TimeoutError('frozen wall budget reached')

                env=MemoryCueEnv();env.reset(scene_seed,delay_ticks=delay,cue_index=cue);p.reset_memory();frames=[];pictures={}

                while not env.done:

                    if arm.startswith('A'):p.reset_memory('stateless_baseline')

                    s=sample(env.observe(),env.action_state(),f'eval-{delay}-{j}',env.tick,frames,pictures)

                    with torch.autocast('cuda',dtype=torch.float16):a=p.predict(s)

                    timings.append(dict(p.last_timings));env.step(ActionStep(str(env.tick),0,a.dx,a.dy,tuple(a.commands),a.wheel_y,None,a.kind))

                    capacity()

                results.append(dict(delay=delay,seed=scene_seed,cue=cue,success=env.success,false_clicks=env.false_clicks,clicks=env.clicks,choice_actions=env.choice_actions));env.close()

            emit(out,dict(stage='memory_eval',arm=arm,delay=delay,success=sum(r['success'] for r in results if r['delay']==delay),total=RECIPE['eval_per_delay']))

    summary=metrics(results,timings);summary['by_delay']={str(d):dict(success=sum(r['success'] for r in results if r['delay']==d),total=sum(r['delay']==d for r in results)) for d in RECIPE['eval_delays']}

    summary['episodes']=results;summary['timings']=timings

    write(out/(arm+'-memory.json'),summary)

    # Same-screen swapped goals: pixels must match before each goal trial.

    goal_results=[];goal_timings=[]

    def predict(s):

        if arm.startswith('A'):p.reset_memory('stateless_baseline')

        with torch.autocast('cuda',dtype=torch.float16):a=p.predict(s)

        goal_timings.append(dict(p.last_timings));return a

    for seed_value in range(30000,30004):

        template=SyntheticUIEnv();template.reset(seed_value,'train','click');reference=template.observe().image.copy()

        for index,w in enumerate(template._widgets):

            env=SyntheticUIEnv();env.reset(seed_value,'train','click');env._target_id=w.widget_id;env.goal_text=f'Click the {w.color_name} {w.shape} button.'

            assert np.array_equal(reference,env.observe().image)

            p.reset_memory();r=rollout(env,predict,max_chunks=6,episode_id=f'goal-{seed_value}-{index}')

            goal_results.append(dict(seed=seed_value,target=w.color_name,success=r['success'],false_clicks=r['false_clicks'],clicks=sum(e['kind']=='up' and e['channel']=='LMB' for turn in r['trace'] for e in turn['events'])))

    summary['same_screen_goals']=metrics(goal_results,goal_timings);summary['same_screen_goals']['episodes']=goal_results

    synthetic=[]

    for task in ('click','toggle','drag'):

        for seed_value in range(20000,20004):

            if time.monotonic()>deadline:raise TimeoutError('frozen wall budget reached')

            env=SyntheticUIEnv();env.reset(seed_value,'eval',task);p.reset_memory();r=rollout(env,predict,max_chunks=8,episode_id=f'{task}-{seed_value}')

            synthetic.append(dict(task=task,seed=seed_value,success=r['success'],false_clicks=r['false_clicks'],chunks=r['chunks']))

    summary['synthetic_ui']=dict(success=sum(r['success'] for r in synthetic),total=len(synthetic),false_clicks=sum(r['false_clicks'] for r in synthetic),episodes=synthetic)

    summary.pop('timings');write(out/(arm+'-summary.json'),summary)

    p.reset_memory();del p;gc.collect();torch.cuda.empty_cache();return summary



def main():

    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--smoke',action='store_true');ap.add_argument('--warm-from',type=Path);args=ap.parse_args()

    out=args.out;out.mkdir(exist_ok=False,parents=True);write(out/'recipe.json',RECIPE)

    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.80);torch.cuda.reset_peak_memory_stats()

    deadline=time.monotonic()+RECIPE['wall_budget_minutes']*60;start=time.monotonic();summary=dict(phase='Pilot',status='running',smoke=args.smoke)

    try:

        if args.warm_from:
            import shutil
            if not args.warm_from.is_file():raise FileNotFoundError(args.warm_from)
            shutil.copyfile(args.warm_from,out/'warm.pt')
            summary['goal_train']=dict(reused_from=str(args.warm_from),updates=RECIPE['goal_updates'],sha256=hashlib.sha256((out/'warm.pt').read_bytes()).hexdigest())
        else:summary['goal_train']=train_warm(out,deadline,args.smoke)

        summary['train']={arm:train_arm(out,arm,deadline,args.smoke) for arm in RECIPE['arms']}

        if not args.smoke:summary['eval']={arm:eval_arm(out,arm,deadline) for arm in RECIPE['arms']}

        summary['status']='smoke_pass' if args.smoke else 'complete'

    except Exception as error:

        summary.update(status='failed_or_incomplete',error=repr(error));raise

    finally:

        summary['elapsed_s']=time.monotonic()-start;write(out/'summary.json',summary);emit(out,dict(stage='closed',status=summary['status'],elapsed_s=summary['elapsed_s']))

if __name__=='__main__':main()

