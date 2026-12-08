"""Offline transcript -> optional goal timeline; no local STT model is started."""
import argparse,json,sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))


def main():
    from legamer.dataset.voice_goals import align_transcript_to_goals,write_episode_goals
    from legamer.dataset.replay import ReplayEnv
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root',type=Path,required=True);parser.add_argument('--episode-id',required=True)
    parser.add_argument('--transcript-json',type=Path);parser.add_argument('--wav',type=Path);parser.add_argument('--stt-url',help='Explicit audio upload destination, CPU/LAN STT endpoint')
    parser.add_argument('--http-mode',choices=['multipart','json'],default='multipart');parser.add_argument('--timeout',type=float,default=30.)
    parser.add_argument('--hold-ms',type=int,default=15000);parser.add_argument('--merge-gap-ms',type=int,default=1500);parser.add_argument('--episode-start-ns',type=int,help='override transcript clock origin')
    args=parser.parse_args()
    if bool(args.transcript_json)==bool(args.stt_url):parser.error('provide transcript JSON OR explicit STT URL')
    if args.stt_url and not args.wav:parser.error('--stt-url requires --wav')
    replay=ReplayEnv(args.dataset_root,args.episode_id);origin=replay.meta.start_ns;rel=None
    flac=args.dataset_root/'audio'/f'{args.episode_id}.flac'
    audio=args.wav or (flac if flac.is_file() else flac.with_suffix('.wav'))
    if audio.is_file():
        resolved=audio.resolve();base=args.dataset_root.resolve()
        if resolved.is_relative_to(base):rel=resolved.relative_to(base).as_posix()
        metadata=audio.with_suffix('.json')
        if metadata.is_file():origin=json.loads(metadata.read_text(encoding='utf8'))['audio_start_ns']
        elif args.wav is None and args.episode_start_ns is None:parser.error('recorded audio is missing clock metadata; provide verified --episode-start-ns')
    if args.episode_start_ns is not None:origin=args.episode_start_ns
    if args.transcript_json:data=json.loads(args.transcript_json.read_text(encoding='utf8'))
    else:
        from legamer.runtime.voice_override import HttpTranscriptProvider
        data=HttpTranscriptProvider(args.stt_url,timeout=args.timeout,mode=args.http_mode).transcribe_wav(args.wav)
    segments=align_transcript_to_goals(data,episode_id=args.episode_id,episode_start_ns=origin,hold_ms=args.hold_ms,merge_gap_ms=args.merge_gap_ms,audio_relpath=rel)
    path=write_episode_goals(args.dataset_root,args.episode_id,segments)
    print(json.dumps(dict(path=str(path),segments=len(segments),audio_start_ns=origin)))


if __name__=='__main__':main()
