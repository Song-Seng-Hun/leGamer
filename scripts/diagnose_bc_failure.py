"""Read-only prior-policy diagnosis. No tuning or checkpoint changes."""
import argparse,json,os,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))

def main():
    p=argparse.ArgumentParser();p.add_argument('--out',required=True);p.add_argument('--checkpoint',required=True);p.add_argument('--adapter',required=True);p.add_argument('--hnets',required=True);a=p.parse_args()
    os.environ['LEGAMER_HNETS_SOURCE']=a.hnets
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.envs.synthetic_ui import SyntheticUIEnv
    from legamer.runtime.synthetic_rollout import rollout
    torch.set_num_threads(2);torch.manual_seed(123)
    model=HNetBCPolicy.from_checkpoint(a.checkpoint).eval()
    state=torch.load(a.adapter,map_location='cpu',weights_only=False)['model']
    missing,unexpected=model.load_state_dict(state,strict=False)
    assert not unexpected and all(k.startswith('lm.') for k in missing)
    def predict(sample):
        with torch.no_grad(),torch.amp.autocast('cuda',dtype=torch.float16): return model.predict(sample)
    results=[]
    for task,seed in [('click',100),('drag',101)]:
        env=SyntheticUIEnv();env.reset(seed,'eval',task)
        result=rollout(env,predict,episode_id=f'diag-{task}-{seed}')
        result.update(task=task,seed=seed);results.append(result)
    out=Path(a.out);out.mkdir(parents=True,exist_ok=True)
    (out/'prior_policy_trace.json').write_text(json.dumps(results,indent=2),encoding='utf-8')
    print(json.dumps([dict(task=r['task'],success=r['success'],false_clicks=r['false_clicks'],first_steps=r['trace'][:3]) for r in results]),flush=True)

if __name__=='__main__':main()
