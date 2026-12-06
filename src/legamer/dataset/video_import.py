"""Bounded, torch-free offline video ingestion. Labels stay absent until offline IDM."""
from dataclasses import asdict
from pathlib import Path
from uuid import uuid4
import hashlib,json,math,os,shutil,subprocess
import numpy as np
from ..core.schema import EpisodeMeta,FrameRecord
from ..core.profiles import ActionProfile
from .mixed import aspect_fit_even,resolve_game_folder
from .recorder import EpisodeRecorder
from .video import ffmpeg_path,video_settings,MIN_PSNR_DB


def detect_scene_cuts(frames_rgb, *, mad_threshold=32.0, min_segment_frames=16):
    """Keep contiguous scenes of sufficient length; never merge across a hard cut.

    Short scenes/tails are omitted rather than leaking a cut into an IDM triplet.
    """
    if not math.isfinite(mad_threshold) or mad_threshold<0 or type(min_segment_frames) is not int or min_segment_frames<1:
        raise ValueError('invalid scene cut settings')
    segments=[];start=0;previous=None;n=0
    for n,frame in enumerate(frames_rgb,1):
        frame=np.asarray(frame)
        if previous is not None and (frame.shape!=previous.shape or np.abs(frame.astype(np.float32)-previous.astype(np.float32)).mean()>mad_threshold):
            if n-1-start>=min_segment_frames:segments.append((start,n-1))
            start=n-1
        previous=frame
    if n-start>=min_segment_frames:segments.append((start,n))
    return segments


class _VideoSegment(EpisodeRecorder):
    def __init__(self,root,*,ffmpeg,width,height,fps,profile,provenance,info_updates=None):
        from types import SimpleNamespace
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.ffmpeg=ffmpeg;self.video=video_settings();self.episode_id=uuid4().hex
        self.max_frames=1200;self.frames=[];self.outcomes=[];self.raw=[]
        self._closed=False;self._committed=False;self._raw_fp=None;self._rgb_fp=None
        self._lock=self.root/'.writer.lock';self._lock_fd=os.open(self._lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        self.stage=self.root/'.pending'/self.episode_id
        self.env=SimpleNamespace(goal_text='');self.provenance=provenance;self.width=width;self.height=height;self.fps=fps
        self.meta=EpisodeMeta('video-import',self.episode_id,uuid4().hex,'unlabeled-video',0,'train','video_import',profile=profile)
        self.info=dict(format='legamer-video-v1',schema_version='0.4',dataset_id='video-import',profile=profile,
                       fps=fps,label_tick_hz=20,video_codec='h264',labeler_version='video-unlabeled-v1',quality_psnr_min=MIN_PSNR_DB,**self.video)
        if info_updates:self.info.update(info_updates)
        try:
            info=self.root/'meta/info.json'
            if info.exists() and json.loads(info.read_text(encoding='utf8'))!=self.info:raise ValueError('dataset schema/config mismatch')
            p=self.stage/'raw/events'/f'{self.episode_id}.jsonl';p.parent.mkdir(parents=True)
            self._raw_fp=p.open('x',encoding='utf8');self.rgb=self.stage/'frames.rgb';self._rgb_fp=self.rgb.open('xb')
        except BaseException:self.close();raise

    def append(self,image):
        i=len(self.frames);at=round(i*1_000_000_000/self.fps);payload=image.tobytes()
        self._rgb_fp.write(payload)
        row=asdict(FrameRecord(f'{self.episode_id}:f{i}',self.episode_id,'screen',i,at,at,self.episode_id,
                              width=self.width,height=self.height,profile=self.meta.profile))
        row.update(video_index=i,pts=i,time_base_num=1,time_base_den=self.fps,event_begin=0,event_stop=0,
                   raw_image_sha256=hashlib.sha256(payload).hexdigest(),frame_height=self.height,frame_width=self.width,
                   client_width=self.width,client_height=self.height,cursor_u=0.,cursor_v=0.,cursor_visible=False,cursor_valid=False,goal_text='',env_frame_seq=i)
        self.frames.append(row);self.outcomes.append(dict(frame_id=row['frame_id'],task_done=False,state_json=None))

    def _signals(self):
        rows=[];frame=0
        for tick in range(self.frames[-1]['available_ns']//50_000_000+1):
            at=tick*50_000_000
            while frame+1<len(self.frames) and self.frames[frame+1]['available_ns']<=at:frame+=1
            rows.append(dict(episode_id=self.episode_id,tick_index=tick,decision_ns=at,labeler_version='video-unlabeled-v1',
                             frame_id=self.frames[frame]['frame_id'],raw_begin=0,raw_stop=0,held_before=[False]*63,
                             input_state_known=False,supported=[False]*63,loss_mask=False,unsupported_reason='video_unlabeled',action_json=None))
        return rows

    def _marker_fields(self):return dict(source_kind='video_import',video_import_json=json.dumps(self.provenance))


def _decoded_video(path,exe,width,height,fps):
    process=subprocess.Popen([exe,'-hide_banner','-loglevel','error','-nostdin','-threads','1','-i',str(path),
                              '-vf',f'fps={fps},scale={width}:{height}','-an','-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1'],stdout=subprocess.PIPE,stderr=subprocess.DEVNULL)
    size=width*height*3
    try:
        while True:
            parts=[];remaining=size
            while remaining:
                block=process.stdout.read(remaining)
                if not block:break
                parts.append(block);remaining-=len(block)
            if not parts:break
            if remaining:raise ValueError('truncated source video frame')
            yield np.frombuffer(b''.join(parts),dtype=np.uint8).reshape(height,width,3).copy()
        if process.wait(timeout=30):raise RuntimeError('source video decoding failed')
    finally:
        process.stdout.close()
        if process.poll() is None:process.kill()
        process.wait(timeout=10)


def import_video_to_episodes(video_path,output_root,*,game_name,max_long_side=768,fps=None,cut_threshold=32.0,
                             min_segment_frames=16,max_segment_frames=1200,profile='ui_client_px',ffmpeg=None,frame_stack=1):
    """Decode incrementally, spool each scene on disk, publish marker only after verification.

    Source time is retained in provenance; episode-local ns/20Hz decision ticks restart
    at each cut. Tiny scenes/tails are counted and dropped, never joined across a cut.
    """
    if frame_stack not in (1,4):raise ValueError('frame_stack must be1 or4')
    fps=(20 if frame_stack==4 else 10) if fps is None else fps
    if frame_stack==4 and fps!=20:raise ValueError('temporal4 video extraction requires20Hz')
    source=Path(video_path).resolve()
    if not source.is_file():raise FileNotFoundError(source)
    ActionProfile(profile)
    if type(fps) is not int or not 1<=fps<=120 or type(min_segment_frames) is not int or min_segment_frames<1 or type(max_segment_frames) is not int or max_segment_frames<min_segment_frames:
        raise ValueError('invalid video sampling/segment budget')
    if not math.isfinite(cut_threshold) or cut_threshold<0:raise ValueError('invalid cut threshold')
    exe=ffmpeg_path(ffmpeg);probe=Path(exe).with_name('ffprobe'+Path(exe).suffix)
    if not probe.is_file():raise RuntimeError('ffprobe must be available beside FFmpeg')
    result=subprocess.run([str(probe),'-v','error','-select_streams','v:0','-show_entries','stream=width,height','-of','json',str(source)],capture_output=True,check=True,timeout=30)
    geometry=json.loads(result.stdout)['streams'][0];w,h=aspect_fit_even(int(geometry['width']),int(geometry['height']),max_long_side)
    root=resolve_game_folder(output_root,game_name);episodes=[];pending=[];segment=None;previous=None;start=0;dropped=0;count=0
    from .recorder import digest
    source_hash=digest(source)
    def flush():
        nonlocal segment,pending,dropped
        if segment is not None:episodes.append(segment.finalize());segment=None
        else:dropped+=len(pending)
        pending=[]
    try:
        for index,image in enumerate(_decoded_video(source,exe,w,h,fps)):
            count=index+1
            cut=previous is not None and np.abs(image.astype(np.float32)-previous.astype(np.float32)).mean()>cut_threshold
            if cut or (segment is not None and len(segment.frames)>=max_segment_frames):flush();start=index
            if segment is None:
                pending.append(image)
                if len(pending)>=min_segment_frames:
                    segment=_VideoSegment(root,ffmpeg=exe,width=w,height=h,fps=fps,profile=profile,
                                          provenance=dict(source_path=str(source),source_sha256=source_hash,source_start_frame=start,sampled_fps=fps),
                                          info_updates=dict(frame_stack=4,frame_period_ns=50_000_000) if frame_stack==4 else None)
                    for frame in pending:segment.append(frame)
                    pending=[]
            else:segment.append(image)
            previous=image
        flush()
    finally:
        if segment is not None:segment.close()
    if not episodes:raise ValueError('no source scene met min_segment_frames')
    return dict(root=str(root),episodes=episodes,source_frames=count,dropped_frames=dropped,width=w,height=h,fps=fps)


def download_video_url(url,dest_dir,*,yt_dlp=None,max_height=720):
    """Explicit optional download; no shell, playlist, credential or browser extraction."""
    from urllib.parse import urlsplit
    if urlsplit(url).scheme not in ('https','http'):raise ValueError('HTTP(S) URL required')
    if type(max_height) is not int or max_height<16:raise ValueError('invalid download height')
    exe=yt_dlp or shutil.which('yt-dlp')
    if not exe:raise RuntimeError('optional yt-dlp is not installed')
    folder=Path(dest_dir);folder.mkdir(parents=True,exist_ok=True);stem=uuid4().hex
    result=subprocess.run([str(exe),'--no-playlist','--no-overwrites','--no-progress','-f',f'bestvideo[height<={max_height}]/best[height<={max_height}]',
                           '-o',str(folder/(stem+'.%(ext)s')),'--print','after_move:filepath','--',url],capture_output=True,text=True,check=True)
    paths=[Path(p) for p in result.stdout.splitlines() if Path(p).is_file()]
    if len(paths)!=1 or paths[0].resolve().parent!=folder.resolve():raise RuntimeError('download did not return one local video')
    return paths[0]
