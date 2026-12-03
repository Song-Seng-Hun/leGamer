"""Offline screen-state scoring into optional feedback sidecars. No model downloads."""
import argparse,json,sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from legamer.adapters.auto_grader import GradeRule,EmbeddingGemma2Embedder,grade_dataset_offline
    from legamer.runtime.roi_detector import RoiStateDetector,load_roi_templates
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True);parser.add_argument('--rules-json',type=Path,required=True)
    parser.add_argument('--backend',choices=['roi','embedding_gemma2'],default='roi');parser.add_argument('--model-path',help='explicit local path or cached HF ID only')
    parser.add_argument('--sample-stride',type=int,default=5);parser.add_argument('--min-consecutive',type=int,default=2);parser.add_argument('--device',default='cpu')
    args=parser.parse_args();pack=json.loads(args.rules_json.read_text(encoding='utf8'));embedder=None;detector=None
    if args.backend=='roi':
        templates=load_roi_templates(args.rules_json);detector=RoiStateDetector(templates,min_consecutive=args.min_consecutive)
        rules=[GradeRule(t.name,reward=t.reward,outcome=t.outcome,window_ms=t.window_ms) for t in templates]
    else:
        if not args.model_path:parser.error('--model-path required; prepare weights before this offline run')
        from PIL import Image
        rules=[]
        for row in pack['rules']:
            row=dict(row);row['prompts']=tuple(row.get('prompts',()));row['reference_patches']=tuple(np.array(Image.open(args.rules_json.parent/p).convert('RGB')).transpose(2,0,1) for p in row.get('reference_patches',()))
            rules.append(GradeRule(**row))
    try:
        if args.backend=='embedding_gemma2':embedder=EmbeddingGemma2Embedder(args.model_path,device=args.device)
        result=grade_dataset_offline(args.dataset_root,rules,embedder=embedder,roi_detector=detector,sample_stride=args.sample_stride)
        print(json.dumps(result))
    finally:
        if embedder is not None:embedder.close()


if __name__=='__main__':main()
