"""Training-only bounded Gate1. Heldout is never opened by this script."""
import os,sys,json,time,random,argparse
from pathlib import Path
from dataclasses import replace
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
sys.path.insert(0,str(Path(__file__).resolve().parent))
os.environ.setdefault('LEGAMER_HNETS_SOURCE','E:/dev/H-nets')
import torch
import torch.nn.functional as F
from legamer.adapters.hnets import HNetBCPolicy,VisionHiTConfig
from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
from legamer.envs.memory_cue import MemoryCueEnv,balanced_memory_cases
from legamer.core.codec import ActionStep,VirtualExecutor
from legamer.runtime.synthetic_rollout import rollout
from eval_memory_ablation import sample,CHECKPOINT

RECIPE=dict(phase='training-coverage repair Pilot; original failed results retained',seed=601,goal_scenes=list(range(400,404)),goal_points=12,
    goal_checks=[250,500],goal_gate_clean='all goals in frozen4scenes',goal_gate_total='computed before training',memory_scenes=2,memory_base=600,
    memory_checks=[500,1000,1500],memory_gate_clean=6,memory_gate_total=8,delay=8,lr=.001,
    loss='H0 dx/dy mean CE +4x supported LMB CE; equal click/move/idle strata when present',batch=32,
    trainable='decoder only; cached frozen native features; no target metadata passed to features',
    goal_eval='stateless goal sanity; same initial pixels, all goals in each scene; max8actions',
    memory_eval='persistentB; first-click choice; max6choiceactions',max_minutes=25,
    condition_calibration='inherit frozen training-only calibration from parent; do not refit from sanity/eval',
    memory_rehearsal='joint balanced goal+memory rows; both gates rechecked on same final model',
    train_horizon=4,eval_horizon=4)

def write(p,x):p.write_text(json.dumps(x,indent=2,allow_nan=False),encoding='utf8')
def emit(out,x):
    print(json.dumps(x),flush=True)
    with (out/'events.jsonl').open('a',encoding='utf8') as f:f.write(json.dumps(x)+'\n')
def build():
    torch.manual_seed(601);torch.cuda.manual_seed_all(601);random.seed(601);np.random.seed(601)
    vc=VisionHiTConfig(patch_size=32,d_lv1=32,d_lv2=48,d_lv3=1024,heads_lv1=4,heads_lv2=4,heads_lv3=16,num_slots=2,window_size=2,ffn_mult=1.)
    p=HNetBCPolicy.from_checkpoint(CHECKPOINT,vision_cfg=vc)
    p.requires_grad_(False);p.action.decoder.requires_grad_(True);p.eval();return p
def frozen_row(p,s,t):
    with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):h,state=p.features(s)
    return (h.detach().float(),state,(t.dx,t.dy,t.commands[0]))
def goal_demonstrations(scene):
    """Actual initial state and causal oracle trajectory; labels stay separate."""
    template=SyntheticUIEnv();template.reset(scene,'train','click')
    for widget in template._widgets:
        env=SyntheticUIEnv();env.reset(scene,'train','click');env._target_id=widget.widget_id
        env.goal_text=f'Click the {widget.color_name} {widget.shape} button.'
        oracle=OracleRelativePolicy(horizon=1);ex=VirtualExecutor(lease_until_ms=100_000);history=0;frames=[];pictures={}
        try:
            for tick in range(8):
                obs=env.observe();state=replace(ex.snapshot(cursor_uv=obs.cursor_uv),supported=(True,)+(False,)*62,last_executed=(0.,0.,0.))
                s=sample(obs,state,f'goal-demo-{scene}-{widget.widget_id}',tick,frames,pictures)
                chunk=oracle.chunk(obs,env.oracle_info(),state,chunk_id=str(tick),now_ms=ex.now_ms)
                yield s,chunk.steps[0]
                ex.obs_id=obs.obs_id;ex.submit(chunk);ex.advance(ex.now_ms+50)
                events=tuple(ex.history[history:]);history=len(ex.history);effect=env.apply_events(events)
                if effect.task_done:break
            else:raise RuntimeError('training oracle failed')
        finally:ex.hard_cancel()

def loss_batch(p,rows,indices):
    selected=[rows[i] for i in indices];hidden=torch.cat([r[0] for r in selected]);states=[r[1] for r in selected]
    targets=torch.tensor([r[2] for r in selected],device='cuda');z=p.action(hidden,states)
    loss=(F.cross_entropy(z['dx_logits'][:,0].float(),targets[:,0])+F.cross_entropy(z['dy_logits'][:,0].float(),targets[:,1]))/2+4*F.cross_entropy(z['channel_logits'][:,0,0].float(),targets[:,2])
    return loss
def saturation(p,rows):
    values=[];raw=[]
    with torch.no_grad():
        for h,state,_ in rows[:min(len(rows),32)]:
            st=p.action.state_encoder([state]);x=torch.cat([h[:,0],st[:,0]],-1)
            raw.append(F.linear(x,p.action.decoder.condition.weight,p.action.decoder.condition.bias))
            values.append(p.action.decoder.condition(x))
    z=torch.cat(values);r=torch.cat(raw)
    return dict(abs_gt5_pct=float((z.abs()>5).float().mean()*100),abs_max=float(z.abs().max()),rms=float(z.square().mean().sqrt()),raw_linear_abs_gt5_pct=float((r.abs()>5).float().mean()*100))
def train(p,rows,opt,rng,count):
    click=[i for i,r in enumerate(rows) if r[2][2]==3];move=[i for i,r in enumerate(rows) if r[2][2]==0 and r[2][:2]!=(16,16)];idle=[i for i,r in enumerate(rows) if r[2]==(16,16,0)]
    assert click and move
    groups=[click,move]+([idle] if idle else [])
    for _ in range(count):
        indices=np.concatenate([rng.choice(g,RECIPE['batch']//len(groups)+(j<RECIPE['batch']%len(groups))) for j,g in enumerate(groups)])
        opt.zero_grad(set_to_none=True);loss=loss_batch(p,rows,indices)
        if not torch.isfinite(loss):raise RuntimeError('nonfinite Gate loss')
        loss.backward();g=torch.nn.utils.clip_grad_norm_(p.action.decoder.parameters(),1.)
        if not torch.isfinite(g):raise RuntimeError('nonfinite Gate gradient')
        opt.step()
    return float(loss.detach())
def goals(p):
    results=[]
    def predict(s):
        p.reset_memory()
        with torch.autocast('cuda',dtype=torch.float16):return p.predict(s)
    for scene in RECIPE['goal_scenes']:
        template=SyntheticUIEnv();template.reset(scene,'train','click');reference=template.observe().image.copy()
        for w in template._widgets:
            env=SyntheticUIEnv();env.reset(scene,'train','click');env._target_id=w.widget_id;env.goal_text=f'Click the {w.color_name} {w.shape} button.'
            assert np.array_equal(reference,env.observe().image)
            p.reset_memory();r=rollout(env,predict,max_chunks=8,episode_id=f'goal-{scene}-{w.widget_id}')
            results.append(dict(scene=scene,target=w.widget_id,success=r['success'],false_clicks=r['false_clicks'],attempts=sum(e['kind']=='up' and e['channel']=='LMB' for t in r['trace'] for e in t['events']),trace=r['trace']))
    return dict(success=sum(r['success'] for r in results),clean=sum(r['success'] and not r['false_clicks'] for r in results),total=len(results),attempts=sum(r['attempts'] for r in results),episodes=results)
def memories(p):
    results=[]
    for i,(seed,cue) in enumerate(balanced_memory_cases(8,seed_base=RECIPE['memory_base'])):
        env=MemoryCueEnv();env.reset(seed,cue_index=cue,delay_ticks=8);p.reset_memory();frames=[];pictures={}
        while not env.done:
            s=sample(env.observe(),env.action_state(),f'memory-sanity-{i}',env.tick,frames,pictures)
            with torch.autocast('cuda',dtype=torch.float16):a=p.predict(s)
            env.step(ActionStep(str(env.tick),0,a.dx,a.dy,tuple(a.commands),a.wheel_y,None,a.kind))
        results.append(dict(scene=seed,cue=cue,success=env.success,false_clicks=env.false_clicks,attempts=env.clicks));env.close()
    return dict(success=sum(r['success'] for r in results),clean=sum(r['success'] and not r['false_clicks'] for r in results),total=len(results),attempts=sum(r['attempts'] for r in results),episodes=results)
def main():
    ap=argparse.ArgumentParser();ap.add_argument('--out',type=Path,required=True);ap.add_argument('--source-gate',type=Path,required=True);args=ap.parse_args()
    parent=json.loads((args.source_gate/'gate1_sanity.json').read_text())
    if parent.get('heldout_opened') or parent.get('status')!='goal_gate_failed' or parent.get('added_actual_oracle_rows',0)<1:
        raise RuntimeError('expected preserved training-only goal result with actual demonstrations')
    RECIPE.update(phase='planned training-only memory sanity with goal rehearsal',goal_checks=[],goal_gate_total=14,goal_gate_clean=14,source_gate=str(args.source_gate),max_minutes=12)
    out=args.out;out.mkdir(exist_ok=False,parents=True);write(out/'recipe.json',RECIPE)
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.8);start=time.monotonic();p=build();rng=np.random.default_rng(601)
    loaded=p.load_state_dict(torch.load(args.source_gate/'final-training-adapter.pt',map_location='cuda',weights_only=True),strict=False)
    assert not loaded.unexpected_keys and all(k.startswith('lm.') for k in loaded.missing_keys)
    p.reset_memory();cache=torch.load(args.source_gate/'training-cache.pt',map_location='cuda',weights_only=False);rows=cache['goal'];memory=cache['memory']
    result=dict(phase='training-only memory sanity',status='running',heldout_opened=False,source_goal_updates=parent['source_goal_updates'],goal_checks=parent['goal_checks'],parent_goal_gate_status=parent['status'],initial_goal_clean=parent['goal_checks'][-1]['clean'],memory_checks=[])
    try:
        result['init_saturation']=saturation(p,memory);last=0;opt=torch.optim.AdamW(p.action.decoder.parameters(),lr=RECIPE['lr'])
        for update in RECIPE['memory_checks']:
            loss=train(p,rows+memory,opt,rng,update-last);last=update;r=memories(p);r.update(updates=update,loss=loss,saturation=saturation(p,memory));result['memory_checks'].append(r);write(out/f'memory-{update}.json',r)
            goal=goals(p);result['post_memory_goals']=goal;write(out/f'goals-after-memory-{update}.json',goal)
            emit(out,dict(stage='memory_gate',updates=update,memory_clean=r['clean'],memory_total=r['total'],attempts=r['attempts'],goal_clean=goal['clean'],goal_total=goal['total'],sat=r['saturation']))
            if r['clean']>=6 and goal['clean']==14 and r['saturation']['abs_gt5_pct']<10:
                result['status']='gate_pass';torch.save(p.learned_state_dict(),out/'gate-passed.pt');break
            if time.monotonic()-start>RECIPE['max_minutes']*60:raise TimeoutError('memory sanity wall budget')
        if result['status']!='gate_pass':result['status']='gate_failed'
    except Exception as error:
        result.update(status='error',error=repr(error));raise
    finally:
        torch.save(p.learned_state_dict(),out/'final-training-adapter.pt');result['peak_alloc_mib']=torch.cuda.max_memory_allocated()/2**20;result['peak_reserved_mib']=torch.cuda.max_memory_reserved()/2**20;result['elapsed_s']=time.monotonic()-start
        write(out/'gate1_sanity.json',result);write(out.parent/'gate1_sanity.json',result);emit(out,dict(stage='closed',status=result['status'],elapsed_s=result['elapsed_s']))
if __name__=='__main__':main()
