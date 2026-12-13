"""Plan optional broadcast speech-fill opportunities after local STT."""
from pathlib import Path
import argparse,json
from ..dataset.speech_fill import build_speech_fill_plan

def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__);p.add_argument('--dataset-root',type=Path,required=True);p.add_argument('--seed',type=int,default=0);p.add_argument('--overwrite',action='store_true');p.add_argument('--dry-run',action='store_true')
    a=p.parse_args(argv)
    try:doc=build_speech_fill_plan(a.dataset_root,seed=a.seed,overwrite=a.overwrite,dry_run=a.dry_run)
    except (ValueError,OSError,KeyError,TypeError) as e:p.exit(2,f'Speech-fill planning failed: {e}\n')
    print(json.dumps(dict(status='preview' if a.dry_run else 'written_or_reused',sessions=len(doc['session_epochs']),candidates=len(doc['candidates']),pending_pieces=sum(len(r['pieces']) for r in doc['candidates']),seed=doc['seed']),ensure_ascii=False));return 0

if __name__=='__main__':raise SystemExit(main())
