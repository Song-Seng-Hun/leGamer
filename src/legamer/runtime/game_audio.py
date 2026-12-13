"""Pure process-render WASAPI track, never system mix or microphone fallback."""
from pathlib import Path
from uuid import uuid4
import json,os,struct,sys,wave
from contextlib import ExitStack
from .voice_capture import PCM_BLOCK_BYTES, _read_pcm_blocks, encode_pcm_flac
from ..core.atomic_json import write_json_atomic
from ..core.recording_profile import stage
from ..core.episode_id import validate_episode_id

def _float_wave_layout(raw):
    """Read the RIFF float layout without converting samples or trusting a short data chunk."""
    file_size=raw.seek(0,os.SEEK_END)
    raw.seek(0)
    header=raw.read(12)
    if len(header)!=12 or header[:4]!=b'RIFF' or header[8:]!=b'WAVE':
        raise ValueError('expected little-endian float WAV')
    end=struct.unpack_from('<I',header,4)[0]+8
    if not 12<=end<=file_size:raise ValueError('truncated float WAV')
    fmt=None
    while raw.tell()+8<=end:
        name,size=struct.unpack('<4sI',raw.read(8))
        pos=raw.tell()
        if pos+size>end:raise ValueError('truncated float WAV chunk')
        if name==b'fmt ':
            if not 16<=size<=64:raise ValueError('invalid float WAV format chunk')
            fmt=raw.read(size)
        elif name==b'data' and fmt is not None:
            tag,channels,rate,_,align,bits=struct.unpack_from('<HHIIHH',fmt)
            float_guid=bytes.fromhex('0300000000001000800000aa00389b71')
            is_float=tag==3 or (tag==0xfffe and len(fmt)>=40 and fmt[24:40]==float_guid
                                and struct.unpack_from('<HH',fmt,16)==(22,32))
            if not is_float or not channels or not rate or bits!=32 or align!=channels*4 or size%align:
                raise ValueError('expected aligned float32 WAV samples')
            return fmt,channels,rate,pos,size//align
        raw.seek(pos+size+(size&1))
    raise ValueError('float WAV has no complete audio data chunk')


def _write_float_wave(dest,fmt,blocks,frames,frame_bytes):
    """Copy sample bytes unchanged, including the original channel layout."""
    data_bytes=frames*frame_bytes
    temp=dest.with_name(f'.{dest.stem}-{uuid4().hex}.tmp.wav')
    try:
        chunks=(struct.pack('<4sI',b'fmt ',len(fmt)),fmt,b'\0'*(len(fmt)&1),
                struct.pack('<4sII',b'fact',4,frames),struct.pack('<4sI',b'data',data_bytes))
        with temp.open('xb') as out:
            out.write(struct.pack('<4sI4s',b'RIFF',4+sum(map(len,chunks))+data_bytes,b'WAVE'))
            for chunk in chunks:out.write(chunk)
            for block in blocks:out.write(block)
            out.flush();os.fsync(out.fileno())
        os.replace(temp,dest)
    finally:
        temp.unlink(missing_ok=True)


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
    def discard_unprepared(self):
        """Release a stopped spool when the recording has no segments to save."""
        if not self.closed or self.finalization_started or self.job_path.exists():
            raise RuntimeError('cannot discard active or prepared game audio')
        self.path.unlink(missing_ok=True)

    def prepare_finalization(self,segments):
        """Persist stopped-session clock/spans before parking or dispatching its job."""
        if not self.closed:raise RuntimeError('stop game capture before queuing')
        if self.job_path.exists():raise ValueError('game audio job already prepared')
        info=dict(format='legamer-game-audio-pending-v1',raw_file=self.path.name,pid=self.pid,origin_ns=self.origin_ns,
                  activation_end_ns=self.activation_end_ns,segments=[dict(episode_id=eid,start_ns=start,end_ns=end) for eid,start,end in segments])
        write_json_atomic(self.job_path, info)
    def finish(self,segments):
        """Synchronous compatibility entry point; same exporter as the tray worker."""
        self.stop_capture();self.finalize(tuple(segments))
    @stage('game_audio_finalize')
    def finalize(self,segments):
        """Export already-stopped raw PCM once; retain the raw source on failure."""
        if not self.closed:raise RuntimeError('stop game capture before finalizing')
        if self.finalization_started:return
        self.finalization_started=True
        with ExitStack() as stack:
            raw=stack.enter_context(self.path.open('rb'))
            try:src=stack.enter_context(wave.open(raw,'rb'))
            except wave.Error:
                fmt,channels,rate,offset,total=_float_wave_layout(raw)
                width=4
            else:
                fmt=None
                rate=src.getframerate();total=src.getnframes();channels=src.getnchannels();width=src.getsampwidth()
            codec='wav' if fmt is not None else 'flac'
            complete=True
            for eid,start,end in segments:
                eid=validate_episode_id(eid)
                if not (self.root/'meta/episodes'/f'{eid}.parquet').is_file():raise ValueError('game audio requires committed video segment')
                first=max(0,(start-self.origin_ns)*rate//1_000_000_000);last=min(total,max(0,(end-self.origin_ns)*rate//1_000_000_000))
                if first>=last:complete=False;continue
                dest=self.folder/f'{eid}.{codec}';meta=self.folder/f'{eid}.json'
                if meta.exists() or (self.folder/f'{eid}.wav').exists() or (self.folder/f'{eid}.flac').exists():
                    raise ValueError('game track already exists')
                frames=last-first
                frame_bytes=channels*width
                if fmt is None:
                    src.setpos(first)
                    blocks=_read_pcm_blocks(src.readframes,frames,frame_bytes,block_bytes=PCM_BLOCK_BYTES,track='game audio')
                    encode_pcm_flac(blocks,dest,sample_rate=rate,channels=channels,sample_width=width,ffmpeg=self.ffmpeg,frame_count=frames)
                else:
                    raw.seek(offset+first*frame_bytes)
                    blocks=_read_pcm_blocks(lambda count:raw.read(count*frame_bytes),frames,frame_bytes,
                                            block_bytes=PCM_BLOCK_BYTES,track='game audio')
                    _write_float_wave(dest,fmt,blocks,frames,frame_bytes)
                info=dict(format='legamer-process-audio-v1',pid=self.pid,source='process_render_only',codec=codec,file=dest.name,raw_session=self.path.name,
                          sample_rate=rate,channels=channels,sample_width=width,audio_start_ns=self.origin_ns+first*1_000_000_000//rate,video_start_ns=start,video_end_ns=end,
                          clock_basis='host-activation-estimate-not-device-clock',activation_begin_ns=self.origin_ns,activation_end_ns=self.activation_end_ns)
                if fmt is not None:info['sample_format']='float32'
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
