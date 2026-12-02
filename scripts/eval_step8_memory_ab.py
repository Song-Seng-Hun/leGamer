"""Conditional fixed-budget heldout A/B/C; refuses any incomplete Gate1."""
import sys,os,json,time,gc,hashlib,shutil
from pathlib import Path
import torch
REPO=Path(__file__).resolve().parents[1];sys.path.insert(0,str(REPO/'src'));sys.path.insert(0,str(REPO/'scripts'))
os.environ.setdefault('LEGAMER_HNETS_SOURCE',r'E:\dev\H-nets')
import eval_memory_ablation as ab
from eval_step8_policy_bridge import build,ROOT,safe_step_optimizer


def require_gate(value):
    if value.get('status')!='gate_pass' or not value.get('memory_checks'):raise ValueError('Gate1 missing/not passed; heldout refused')
    final=value['memory_checks'][-1]
    if not (final['goals']['clean']==14 and final['goals']['total']==14 and final['memory']['clean']>=6 and final['memory']['total']==8 and final['saturation']['abs_gt5_pct']<5 and final['diagnostics']['blank_action_logit_rms']>1e-5):raise ValueError('Gate1 hard thresholds not satisfied; heldout refused')


def main():
    gate=json.loads((ROOT/'gate1_sanity.json').read_text());require_gate(gate)
    checkpoint=ROOT/'gate-passed.pt'
    if not checkpoint.is_file():raise FileNotFoundError(checkpoint)
    out=ROOT/'heldout';out.mkdir(exist_ok=False)
    ab.RECIPE.update(phase='Confirm complete-recipe product-selection after hard train Gate1',seed=801,initial_scale=1,wall_budget_minutes=50,vision_backend='conv_precision',
        warm_sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest(),trainable_memory='decoder+MEM only; warm Conv/FiLM/bridge,goal projection,LM frozen;12balanced memory episodes per arm',
        goal_contract='one native central goal token from frozen LM byte-embedding pool plus learned projection',
        primary='clean memory first-choice success /36; all goal+Synthetic outcomes retained',minimum_effect='C-B >=4/36 clean successes, no clean-goal loss; practical costs separate')
    ab.write(out/'recipe.json',ab.RECIPE);shutil.copyfile(checkpoint,out/'warm.pt')
    ab.make=lambda mem=0:build(mem)
    ab.step_optimizer=safe_step_optimizer
    original_metrics=ab.metrics
    def with_clean(results,timings):
        result=original_metrics(results,timings);result['clean']=sum(bool(r['success']) and not r['false_clicks'] for r in results)
        result['clean_rate']=result['clean']/len(results) if results else None
        return result
    ab.metrics=with_clean
    torch.set_num_threads(2);torch.cuda.set_per_process_memory_fraction(.80)
    deadline=time.monotonic()+50*60;result={'status':'running','heldout_opened':False,'train':{},'eval':{}}
    try:
        for arm in ab.RECIPE['arms']:result['train'][arm]=ab.train_arm(out,arm,deadline)
        # No heldout until ALL matched-budget arms are fully trained.
        ab.write(out/'heldout_opened.json',{'all_arms_trained':True,'warm_sha256':ab.RECIPE['warm_sha256']});result['heldout_opened']=True
        for arm in ab.RECIPE['arms']:
            summary=ab.eval_arm(out,arm,deadline)
            synthetic=summary['synthetic_ui']
            synthetic['clean']=sum(bool(e['success']) and not e['false_clicks'] for e in synthetic['episodes'])
            synthetic['clean_rate']=synthetic['clean']/synthetic['total']
            result['eval'][arm]=summary
            ab.write(out/(arm+'-summary.json'),summary);ab.write(out/'summary.json',result)
        result['status']='complete'
    except Exception as error:result.update(status='incomplete',error=repr(error));raise
    finally:ab.write(out/'summary.json',result)
if __name__=='__main__':main()
