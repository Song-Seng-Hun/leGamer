"""Explicit offline STT/persona/commentary augmentation. No import-time models."""
from pathlib import Path
from urllib.parse import urlsplit
import argparse,json,os

def main(argv=None):
    repo=Path(__file__).resolve().parents[3]
    p=argparse.ArgumentParser(description=__doc__);sub=p.add_subparsers(dest='command',required=True)
    init=sub.add_parser('init');init.add_argument('--repo-root',type=Path,default=repo)
    for name in ('plan','run','export'):
        s=sub.add_parser(name);s.add_argument('--dataset-root',type=Path,required=True)
        if name in ('plan','run'):
            s.add_argument('--persona',type=Path,default=repo/'private/dialogue_profiles/personas/default.json')
            s.add_argument('--game-hints',type=Path,default=repo/'private/dialogue_profiles/games/default.json')
            s.add_argument('--recorded-speaker',choices=('self','assistant','user'),default='self')
        if name in ('run','export'):s.add_argument('--run-dir',type=Path,required=True)
        if name=='run':
            s.add_argument('--provider',choices=('local','deepseek','compatible'),required=True)
            s.add_argument('--base-url',required=True);s.add_argument('--model',required=True)
            s.add_argument('--api-key-env')
            s.add_argument('--max-requests',type=int,required=True);s.add_argument('--max-tokens',type=int,default=512)
            s.add_argument('--terms-ref',required=True);s.add_argument('--allow-remote',action='store_true')
            s.add_argument('--images',action='store_true',help='Selected main model explicitly supports images')
            s.add_argument('--vision-url');s.add_argument('--vision-model');s.add_argument('--vision-api-key-env')
        if name=='export':
            choice=s.add_mutually_exclusive_group(required=True);choice.add_argument('--approved-ids',type=Path);choice.add_argument('--approve-all',action='store_true',help='Explicitly accept all reviewed proposed rows')
    a=p.parse_args(argv)
    try:
        from ..dataset.dialogue_profiles import init_profiles,load_profiles
        from ..dataset.dialogue_augmentation import plan_augmentation,run_augmentation,export_augmentation
        if a.command=='init':
            paths=init_profiles(a.repo_root);print(json.dumps(dict(status='initialized_or_preserved',files=len(paths))));return 0
        if a.command=='export':
            state=json.loads((a.run_dir/'run.json').read_text('utf8'))
            ids=[r['id'] for r in state['rows'] if r['status']=='proposed'] if a.approve_all else json.loads(a.approved_ids.read_text('utf8'))
            path=export_augmentation(a.dataset_root,a.run_dir,ids)
            print(json.dumps(dict(status='exported',approved=len(ids),target_file=path.name)));return 0
        profiles=load_profiles(a.persona,a.game_hints)
        if a.command=='plan':
            plan=plan_augmentation(a.dataset_root,profiles,recorded_speaker=a.recorded_speaker)
            recorded=sum(j['kind']=='recorded' for j in plan['jobs']);fills=len(plan['jobs'])-recorded
            print(json.dumps(dict(status='preview',recorded_utterances=recorded,fill_candidates=fills,
                  max_request_estimate=recorded*(1 if a.recorded_speaker=='user' else 2)+fills*2,
                  payload_categories=['transcript','game_hints','persona','past_dialogue','screen_frames','recent_input_events']),ensure_ascii=False));return 0
        if bool(a.vision_url)!=bool(a.vision_model) or (a.images and a.vision_url):raise ValueError('select main image support OR a separate vision endpoint/model pair')
        destination=a.run_dir.resolve()
        if destination.is_relative_to(repo) and not any(part in ('private','dialogue_augmentation') for part in destination.relative_to(repo).parts):raise ValueError('inside the repository, use ignored private/ or dialogue_augmentation/ storage')
        urls=[a.base_url]+([a.vision_url] if a.vision_url else [])
        for url in urls:
            u=urlsplit(url);local=u.hostname in ('localhost','127.0.0.1','::1')
            if (not local and (not a.allow_remote or u.scheme!='https')) or (a.provider=='local' and not local):raise ValueError('remote private payload requires --allow-remote HTTPS; local mode requires loopback')
        if a.provider=='deepseek' and urlsplit(a.base_url).hostname!='api.deepseek.com':raise ValueError('deepseek provider requires api.deepseek.com; use compatible for other hosts')
        from ..llm_client import OpenAICompatClient
        from ..dataset.dialogue_context import RecordedDialogueContext
        key_env=a.api_key_env or ('DEEPSEEK_API_KEY' if a.provider=='deepseek' else None)
        client=OpenAICompatClient(a.base_url,a.model,api_key=os.environ.get(key_env) if key_env else None)
        vision=OpenAICompatClient(a.vision_url,a.vision_model,api_key=os.environ.get(a.vision_api_key_env) if a.vision_api_key_env else None) if a.vision_url else None
        state=run_augmentation(a.dataset_root,a.run_dir,profiles,client,model=a.model,terms_ref=a.terms_ref,max_requests=a.max_requests,max_tokens=a.max_tokens,context_provider=RecordedDialogueContext(a.dataset_root),vision_client=vision,vision_model=a.vision_model,images=a.images,recorded_speaker=a.recorded_speaker)
        print(json.dumps(dict(status=state['status'],requests=len(state['requests']),proposed=sum(r['status']=='proposed' for r in state['rows']),pending=sum(r['status']=='pending' for r in state['rows']))));return 0
    except (ValueError,OSError,KeyError,TypeError,RuntimeError):
        # Private text/profile/key can occur in downstream exception messages.
        p.exit(2,'Dialogue augmentation failed; inspect private run evidence/configuration. No automatic retry.\n')

if __name__=='__main__':raise SystemExit(main())
