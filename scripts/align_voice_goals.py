"""Offline transcript -> optional goal timeline; no local STT model is started."""
import argparse,json,sys
from hashlib import sha256
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from legamer.dataset.voice_goals import (
        align_transcript_to_goals, has_protected_goals, transcript_fragments, write_episode_goals,
    )
    from legamer.dataset.replay import ReplayEnv
    from legamer.dataset.mic_source import microphone_archive, microphone_clock_path, select_microphone_audio
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True);parser.add_argument('--episode-id',required=True)
    parser.add_argument('--transcript-json',type=Path);parser.add_argument('--wav',type=Path);parser.add_argument('--stt-url',help='Explicit audio upload destination, CPU/LAN STT endpoint')
    parser.add_argument('--http-mode',choices=['multipart','json'],default='multipart');parser.add_argument('--timeout',type=float,default=30.)
    parser.add_argument('--stt-cache', type=Path, help='Private local SQLite file for timed HTTP STT fragments')
    parser.add_argument('--stt-revision', help='Pinned STT model and decoding configuration for cache reuse')
    parser.add_argument('--stt-revision-path', help='Same-origin GET path returning the deployed STT revision')
    parser.add_argument('--hold-ms',type=int,default=15000);parser.add_argument('--merge-gap-ms',type=int,default=1500);parser.add_argument('--episode-start-ns',type=int,help='override transcript clock origin')
    parser.add_argument('--recognition-delay-ms',type=int,default=0,help='estimated delay after complete speech before the goal becomes available')
    args=parser.parse_args()
    if bool(args.transcript_json)==bool(args.stt_url):parser.error('provide transcript JSON OR explicit STT URL')
    if args.stt_url and not args.wav:parser.error('--stt-url requires --wav')
    stt_revision = (args.stt_revision or '').strip()
    if args.stt_cache is not None or args.stt_revision is not None or args.stt_revision_path is not None:
        if args.stt_cache is None or not args.stt_url or not stt_revision:
            parser.error('--stt-cache and --stt-revision require each other and --stt-url')
        cache_path = args.stt_cache.absolute()
        resolved = cache_path.resolve()
        if (cache_path != resolved or resolved.drive.startswith("\\") or resolved.is_dir()
            or resolved.is_relative_to(args.dataset_root.resolve()) or resolved == args.wav.resolve()):
            parser.error('--stt-cache requires a separate local SQLite file outside the dataset')
    if has_protected_goals(args.dataset_root, args.episode_id):
        parser.error('episode contains protected goals; transcript import would overwrite them')
    replay=ReplayEnv(args.dataset_root,args.episode_id);origin=replay.meta.start_ns;rel=None
    audio=args.wav or select_microphone_audio(args.dataset_root/'audio',args.episode_id,prefer_legacy_flac=True)
    if audio is not None and audio.is_file():
        resolved=audio.resolve();base=args.dataset_root.resolve()
        if resolved.is_relative_to(base):rel=resolved.relative_to(base).as_posix()
        metadata=microphone_clock_path(audio)
        if args.wav is None and audio.suffix=='.micref':microphone_archive(audio)
        if metadata.is_file():origin=json.loads(metadata.read_text(encoding='utf8'))['audio_start_ns']
        elif args.wav is None and args.episode_start_ns is None:parser.error('recorded audio is missing clock metadata; provide verified --episode-start-ns')
    if args.episode_start_ns is not None:origin=args.episode_start_ns
    cache = None
    cache_hit = False
    model_sha256 = None
    if args.transcript_json:
        data = json.loads(args.transcript_json.read_text(encoding='utf8'))
        if isinstance(data, dict):
            model_sha256 = data.get('stt_model_sha256')
    else:
        from legamer.runtime.voice_override import HttpTranscriptProvider, read_stt_audio

        provider = HttpTranscriptProvider(args.stt_url, timeout=args.timeout, mode=args.http_mode)
        if args.stt_cache is None:
            data = provider.transcribe_wav(args.wav)
        else:
            from legamer.dataset.teacher_response_cache import (
                ResponseCacheBlocked, TeacherResponseCache, deployment_revision, verify_deployment_revision,
            )

            revision = deployment_revision(provider.url, stt_revision, args.stt_revision_path)
            cache = TeacherResponseCache(cache_path, revision, namespace='voice-goal-http-stt-v1',
                                         max_bytes=64 * 1024**2)
            model_sha256 = cache.request_key('voice-goal-model-v1', provider.url, provider.mode)
            audio_bytes, kind = read_stt_audio(args.wav)
            cache_key = cache.request_key(provider.url, provider.mode, kind, sha256(audio_bytes).hexdigest())
            entry = cache.read(cache_key)
            data = entry.get('segments') if entry is not None else None
            if isinstance(data, list):
                try:
                    if entry.get('sha256') == cache.request_key(cache_key, data):
                        transcript_fragments(data)
                        cache_hit = True
                except ValueError:
                    pass
            if not cache_hit:
                try:
                    # Allow for normalizing timed words and for SQLite page overhead.
                    cache.require_headroom(8 * 1024**2)
                except ResponseCacheBlocked:
                    print(json.dumps(dict(status='response_cache_blocked', stt_cache=cache.storage_report())))
                    return 2
                data = provider._transcribe_audio(audio_bytes, kind)
                verify_deployment_revision(provider.url, revision, args.stt_revision_path)
    segments=align_transcript_to_goals(data,episode_id=args.episode_id,episode_start_ns=origin,hold_ms=args.hold_ms,merge_gap_ms=args.merge_gap_ms,recognition_delay_ms=args.recognition_delay_ms,audio_relpath=rel)
    if has_protected_goals(args.dataset_root, args.episode_id):
        parser.error('episode contains protected goals; transcript import would overwrite them')
    path=write_episode_goals(args.dataset_root,args.episode_id,segments,model_sha256=model_sha256)
    result = dict(path=str(path), segments=len(segments), audio_start_ns=origin)
    if cache is not None:
        if not cache_hit:
            fragments = [dict(start=start, end=end, text=text) for start, end, text in transcript_fragments(data)]
            cache.write(cache_key, dict(segments=fragments, sha256=cache.request_key(cache_key, fragments)))
        result['stt_cache_hit'] = cache_hit
        result['stt_cache'] = cache.storage_report()
    print(json.dumps(result))


if __name__ == '__main__':
    raise SystemExit(main())
