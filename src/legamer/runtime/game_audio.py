"""Pure process-render WASAPI track, never system mix or microphone fallback."""
from pathlib import Path
from uuid import uuid4
import json,os,sys,wave

class ProcessGameAudio:
    def __init__(self,pid,root,clock,*,capture_factory=None):
        if type(pid) is not int or pid<=0:raise ValueError('selected game PID required')
        if capture_factory is None:
            if os.name!='nt' or sys.getwindowsversion().build<20348:raise OSError('process loopback needs Windows build20348+; game audio disabled, no mixed fallback')
            if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise OSError('native audio disabled in tests')
            from process_audio_capture import ProcessAudioCapture
            capture_factory=ProcessAudioCapture
        self.root=Path(root);self.folder=self.root/'game_audio';self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/f'raw-session-{uuid4().hex}.wav';self.pid=pid;self.clock=clock;self.closed=False
        self.capture=capture_factory(pid=pid,output_path=str(self.path),mode=0)
        self.origin_ns=clock()
        try:self.capture.start();self.activation_end_ns=clock()
        except BaseException:
            self.capture.stop();raise
    def finish(self,segments):
        """Finalize raw source first; preserve its native WAV format and exact samples."""
        if self.closed:return
        self.capture.stop();self.closed=True
        with wave.open(str(self.path),'rb') as src:
            rate=src.getframerate();total=src.getnframes();channels=src.getnchannels();width=src.getsampwidth()
            for eid,start,end in segments:
                if not (self.root/'meta/episodes'/f'{eid}.parquet').is_file():raise ValueError('game audio requires committed video segment')
                first=max(0,(start-self.origin_ns)*rate//1_000_000_000);last=min(total,max(0,(end-self.origin_ns)*rate//1_000_000_000))
                if first>=last:continue
                dest=self.folder/f'{eid}.wav';tmp=self.folder/f'.{eid}.tmp'
                if dest.exists():raise ValueError('game track already exists')
                src.setpos(first);data=src.readframes(last-first)
                with wave.open(str(tmp),'wb') as out:
                    out.setnchannels(channels);out.setsampwidth(width);out.setframerate(rate);out.writeframes(data)
                with tmp.open('r+b') as f:os.fsync(f.fileno())
                os.replace(tmp,dest)
                info=dict(format='legamer-process-audio-v1',pid=self.pid,source='process_render_only',raw_session=self.path.name,
                          sample_rate=rate,channels=channels,sample_width=width,audio_start_ns=self.origin_ns+first*1_000_000_000//rate,video_start_ns=start,video_end_ns=end,
                          clock_basis='host-activation-estimate-not-device-clock',activation_begin_ns=self.origin_ns,activation_end_ns=self.activation_end_ns)
                meta=self.folder/f'{eid}.json'
                if meta.exists():raise ValueError('game track metadata already exists')
                temp_meta=self.folder/f'.{eid}-{uuid4().hex}.json.tmp'
                with temp_meta.open('x',encoding='utf8') as f:json.dump(info,f);f.flush();os.fsync(f.fileno())
                os.replace(temp_meta,meta)
