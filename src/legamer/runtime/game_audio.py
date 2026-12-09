"""Pure process-render WASAPI track, never system mix or microphone fallback."""
from pathlib import Path
from uuid import uuid4
import json,os,sys,wave
from .voice_capture import encode_pcm_flac
from ..dataset.feedback import _episode_id

class ProcessGameAudio:
    def __init__(self,pid,root,clock,*,capture_factory=None,ffmpeg=None):
        if type(pid) is not int or pid<=0:raise ValueError('selected game PID required')
        if capture_factory is None:
            if os.name!='nt' or sys.getwindowsversion().build<20348:raise OSError('process loopback needs Windows build20348+; game audio disabled, no mixed fallback')
            if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise OSError('native audio disabled in tests')
            from process_audio_capture import ProcessAudioCapture
            capture_factory=ProcessAudioCapture
        from ..dataset.video import ffmpeg_path
        self.ffmpeg=ffmpeg_path(ffmpeg)
        self.root=Path(root);self.folder=self.root/'game_audio';self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/f'raw-session-{uuid4().hex}.wav';self.job_path=self.path.with_suffix('.pending.json');self.pid=pid;self.clock=clock;self.closed=False;self.finalization_started=False
        self.capture=capture_factory(pid=pid,output_path=str(self.path),mode=0)
        self.origin_ns=clock()
        try:self.capture.start();self.activation_end_ns=clock()
        except BaseException:
            self.capture.stop();raise
    def stop_capture(self):
        """Stop native capture now; the finalized raw WAV remains owned until export."""
        if self.closed:return
        self.capture.stop();self.closed=True;self.capture=None  # Release native capture on its I/O owner, before handoff.
    def prepare_finalization(self,segments):
        """Persist stopped-session clock/spans before parking or dispatching its job."""
        if not self.closed:raise RuntimeError('stop game capture before queuing')
        if self.job_path.exists():raise ValueError('game audio job already prepared')
        temp=self.folder/f'.{uuid4().hex}.pending.tmp'
        info=dict(format='legamer-game-audio-pending-v1',raw_file=self.path.name,pid=self.pid,origin_ns=self.origin_ns,
                  activation_end_ns=self.activation_end_ns,segments=[dict(episode_id=eid,start_ns=start,end_ns=end) for eid,start,end in segments])
        try:
            with temp.open('x',encoding='utf8') as out:json.dump(info,out);out.flush();os.fsync(out.fileno())
            os.replace(temp,self.job_path)
        finally:
            if temp.exists():temp.unlink()
    def finish(self,segments):
        """Synchronous compatibility entry point; same exporter as the tray worker."""
        self.stop_capture();self.finalize(tuple(segments))
    def finalize(self,segments):
        """Export already-stopped raw PCM once; retain the raw source on failure."""
        if not self.closed:raise RuntimeError('stop game capture before finalizing')
        if self.finalization_started:return
        self.finalization_started=True
        with wave.open(str(self.path),'rb') as src:
            rate=src.getframerate();total=src.getnframes();channels=src.getnchannels();width=src.getsampwidth()
            complete=True
            for eid,start,end in segments:
                eid=_episode_id(eid)
                if not (self.root/'meta/episodes'/f'{eid}.parquet').is_file():raise ValueError('game audio requires committed video segment')
                first=max(0,(start-self.origin_ns)*rate//1_000_000_000);last=min(total,max(0,(end-self.origin_ns)*rate//1_000_000_000))
                if first>=last:complete=False;continue
                dest=self.folder/f'{eid}.flac';meta=self.folder/f'{eid}.json'
                if dest.exists() or meta.exists() or (self.folder/f'{eid}.wav').exists():raise ValueError('game track already exists')
                src.setpos(first);data=src.readframes(last-first)
                if len(data)!=(last-first)*channels*width:raise RuntimeError('truncated game audio spool; raw source retained')
                encode_pcm_flac(data,dest,sample_rate=rate,channels=channels,sample_width=width,ffmpeg=self.ffmpeg)
                info=dict(format='legamer-process-audio-v1',pid=self.pid,source='process_render_only',codec='flac',file=dest.name,raw_session=self.path.name,
                          sample_rate=rate,channels=channels,sample_width=width,audio_start_ns=self.origin_ns+first*1_000_000_000//rate,video_start_ns=start,video_end_ns=end,
                          clock_basis='host-activation-estimate-not-device-clock',activation_begin_ns=self.origin_ns,activation_end_ns=self.activation_end_ns)
                temp_meta=self.folder/f'.{eid}-{uuid4().hex}.json.tmp'
                try:
                    with temp_meta.open('x',encoding='utf8') as f:json.dump(info,f);f.flush();os.fsync(f.fileno())
                    os.replace(temp_meta,meta)
                except BaseException:
                    dest.unlink()
                    raise
                finally:
                    if temp_meta.exists():temp_meta.unlink()
        if complete:
            self.path.unlink()  # All clips and metadata committed; failures preserve raw + pending clock/spans.
            if self.job_path.exists():self.job_path.unlink()
