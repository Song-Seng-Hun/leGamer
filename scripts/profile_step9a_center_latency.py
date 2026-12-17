"""Fixed train-input persistent latency profile; no training or model mutation."""
import os,sys,time,json,functools,collections,argparse,gc
from pathlib import Path
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
repo=Path(__file__).resolve().parents[1];sys.path[:0]=[str(repo/'src'),str(repo/'scripts')]
import torch,numpy as np
from legamer.adapters.hnets import HNetBCPolicy
import hnets.multimodal_session as native_session
import hnets.model as native
import eval_saturation_gate as gate
ROOT=Path(r'E:\dev\ml_proj\runs\legamer_step9a_center_latency')
CP=Path(r'E:\dev\ml_proj\checkpoints\3L_150M_local_cont\step_05000.pt')
WEIGHTS=Path(r'E:\dev\ml_proj\runs\legamer_step8e_joint_stability\B_hit.pt')
def write(name,x):ROOT.mkdir(exist_ok=True,parents=True);(ROOT/name).write_text(json.dumps(x,indent=2),encoding='utf8')
def build(realtime_accel="off"):
 torch.manual_seed(1201);p=HNetBCPolicy.from_checkpoint(CP,num_mem_tokens=0,vision_backend='hit_precision',realtime_accel=realtime_accel).eval().requires_grad_(False)
 r=p.load_state_dict(torch.load(WEIGHTS,map_location='cuda',weights_only=True),strict=False)
 assert not r.unexpected_keys and all(k.startswith('lm.') for k in r.missing_keys);return p
def samples(n=64):
 source=[s for s,t in gate.goal_demonstrations(400)][:4]
 return [dict(source[i%len(source)],episode_id='step9a-fixed-train400',decision_ns=i*50_000_000,frame_ids=(None,None,None,f'frame{i}')) for i in range(n)]
def stats(rows):return {k:dict(p50=float(np.median([r[k] for r in rows])),p95=float(np.percentile([r[k] for r in rows],95)),max=float(max(r[k] for r in rows)),mean=float(np.mean([r[k] for r in rows]))) for k in rows[0]}
def run_profile(p):
 p.profile_latency=True;records=[];p.reset_memory();torch.cuda.reset_peak_memory_stats()
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
  for i,s in enumerate(samples()):
   torch.cuda.synchronize();t=time.perf_counter();a=p.predict(s);torch.cuda.synchronize()
   records.append(dict(tick=i,**p.last_timings,wall=(time.perf_counter()-t)*1000,count=p.session.center_state['count'],total_count=p.session.center_state['total_count']))
 write('baseline.json',dict(cold=records[0],warm=stats([{k:r[k] for k in ('vision','center','action','total','wall')} for r in records[8:]]),ticks=records,allocated_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,threads=torch.get_num_threads(),torch=str(torch.__version__)))
 print('baseline',json.dumps(json.loads((ROOT/'baseline.json').read_text())['warm']),flush=True)
 # Inclusive synchronized wall timings: separate from end-to-end baseline.
 timings=collections.defaultdict(list);restore=[]
 def wrap(obj,name,label):
  orig=getattr(obj,name)
  @functools.wraps(orig)
  def timed(*a,**kw):
   torch.cuda.synchronize();t=time.perf_counter();out=orig(*a,**kw);torch.cuda.synchronize();timings[label].append((time.perf_counter()-t)*1000);return out
  restore.append((obj,name,orig));setattr(obj,name,timed)
 for name in ('_stream_gdn','_stream_attention','_stream_lattice','_stream_conv','_stream_block'):
  wrap(native,name,name)
 wrap(native_session,'_stream_center','_stream_center')
 for name in ('consume_aligned_slot','consume_action','action_readout'):wrap(p.session,name,name)
 hooks=[];start={}
 for name,m in p.session.center.named_modules():
  if name.endswith('ffn') or name.startswith('attnres.') and name.count('.')==1:
   def pre(m,a,n=name):torch.cuda.synchronize();start[n]=time.perf_counter()
   def post(m,a,z,n=name):torch.cuda.synchronize();timings['module:'+n].append((time.perf_counter()-start[n])*1000)
   hooks.extend([m.register_forward_pre_hook(pre),m.register_forward_hook(post)])
 try:
  with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16):
   for s in samples(72)[64:]:p.predict(s)
 finally:
  for obj,name,orig in reversed(restore):setattr(obj,name,orig)
  for h in hooks:h.remove()
 write('breakdown.json',{k:dict(calls=len(v),sum_ms=sum(v),mean_ms=float(np.mean(v)),p95_ms=float(np.percentile(v,95)),raw=v) for k,v in timings.items()})
 with torch.no_grad(),torch.autocast('cuda',dtype=torch.float16),torch.profiler.profile(activities=[torch.profiler.ProfilerActivity.CPU,torch.profiler.ProfilerActivity.CUDA],record_shapes=False) as prof:
  for s in samples(76)[72:]:p.predict(s)
 (ROOT/'torch-profiler.txt').write_text(prof.key_averages().table(sort_by='self_cpu_time_total',row_limit=35)+'\n'+prof.key_averages().table(sort_by='self_cuda_time_total',row_limit=35),encoding='utf8')
 prof.export_chrome_trace(str(ROOT/'trace.json'))
if __name__=='__main__':
 torch.set_num_threads(2);ROOT.mkdir(exist_ok=True,parents=True);p=build();run_profile(p)
