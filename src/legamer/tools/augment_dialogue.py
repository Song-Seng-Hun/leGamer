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
            s.add_argument('--scene-cache',type=Path,help='Private local SQLite file for validated scene summaries')
            s.add_argument('--scene-image-cache',type=Path,help='Private local SQLite file containing recorded scene PNGs')
            s.add_argument('--frame-disk-cache',type=Path,help='Reuse an existing training RGB cache read-only on scene PNG misses')
            s.add_argument('--vision-revision',help='Pinned revision of the separate vision model')
            s.add_argument('--text-response-cache',type=Path,help='Private local SQLite file for validated dialogue proposals')
            s.add_argument('--response-cache-max-mib',type=int,help='Per-response-DB budget; pause uncached requests if full.')
            s.add_argument('--model-revision-path',help='Same-origin GET path returning the deployed text model revision.')
            s.add_argument('--vision-revision-path',help='Same-origin GET path returning the deployed vision model revision.')
            s.add_argument('--model-revision',help='Pinned revision of the main dialogue model')
        if name=='export':
            choice=s.add_mutually_exclusive_group(required=True);choice.add_argument('--approved-ids',type=Path);choice.add_argument('--approve-all',action='store_true',help='Explicitly accept all reviewed proposed rows')
    a=p.parse_args(argv)
    try:
        from ..dataset.dialogue_profiles import init_profiles,load_profiles
        from ..dataset.dialogue_augmentation import plan_augmentation,run_augmentation,export_augmentation,read_augmentation_run,request_attempts
        if a.command=='init':
            paths=init_profiles(a.repo_root);print(json.dumps(dict(status='initialized_or_preserved',files=len(paths))));return 0
        if a.command=='export':
            state=read_augmentation_run(a.run_dir)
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
        if (a.scene_cache is None) != (a.vision_revision is None) or (
            a.scene_cache is not None and (not a.vision_url or not a.vision_revision.strip())
        ):
            raise ValueError('scene cache requires a separate vision endpoint and a pinned vision revision')
        if (a.text_response_cache is None) != (a.model_revision is None) or (
            a.text_response_cache is not None and not a.model_revision.strip()
        ):
            raise ValueError('text response cache requires a pinned model revision')
        if a.response_cache_max_mib is not None and (
            a.response_cache_max_mib < 1 or (a.text_response_cache is None and a.scene_cache is None)
        ):
            raise ValueError('positive response-cache limit requires a response cache path')
        writable = (a.scene_cache,a.scene_image_cache,a.text_response_cache)
        if a.frame_disk_cache is not None and any(
                path is not None and path.resolve()==a.frame_disk_cache.resolve() for path in writable):
            raise ValueError('frame RGB cache requires a distinct read-only path')
        for path in (a.run_dir,*writable):
            if path is None:continue
            destination=path.resolve()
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
        storage = {}
        state=run_augmentation(a.dataset_root,a.run_dir,profiles,client,model=a.model,terms_ref=a.terms_ref,max_requests=a.max_requests,max_tokens=a.max_tokens,context_provider=RecordedDialogueContext(a.dataset_root,scene_image_cache=a.scene_image_cache,frame_disk_cache=a.frame_disk_cache),vision_client=vision,vision_model=a.vision_model,images=a.images,recorded_speaker=a.recorded_speaker,scene_cache_path=a.scene_cache,vision_revision=a.vision_revision,text_response_cache=a.text_response_cache,model_revision=a.model_revision,
                               response_cache_max_bytes=None if a.response_cache_max_mib is None else a.response_cache_max_mib * 1024**2,
                               storage_report=storage, model_revision_path=a.model_revision_path,
                               vision_revision_path=a.vision_revision_path)
        result = dict(status=state['status'], requests=request_attempts(state),
                      proposed=sum(r['status']=='proposed' for r in state['rows']),
                      pending=sum(r['status']=='pending' for r in state['rows']))
        if storage:
            result['response_cache'] = storage
        print(json.dumps(result))
        return 0
    except (ValueError,OSError,KeyError,TypeError,RuntimeError):
        # Private text/profile/key can occur in downstream exception messages.
        p.exit(2,'Dialogue augmentation failed; inspect private run evidence/configuration. No automatic retry.\n')

if __name__=='__main__':raise SystemExit(main())
