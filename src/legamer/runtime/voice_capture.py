"""Opt-in 16kHz mono PCM microphone sidecars. No GPU/ML/UI imports or auto capture.

AudioFrameSource.read_pcm16 must be nonblocking and return contiguous PCM16 bytes.
A CPU worker spools across slow video seals; commit crops by the capture clock.
"""
from pathlib import Path
from typing import Protocol
from uuid import uuid4
import os,time,threading,json,subprocess
from ..dataset.feedback import _episode_id


def encode_pcm_flac(data,dest,*,sample_rate,channels,sample_width,ffmpeg):
    """Publish one lossless PCM clip atomically; caller owns metadata/spool cleanup."""
    from ..dataset.video import _NO_WINDOW
    formats={1:'u8',2:'s16le',3:'s24le',4:'s32le'}
    if sample_width not in formats:raise ValueError('unsupported PCM sample width')
    temp=dest.parent/f'.{dest.stem}-{uuid4().hex}.tmp.flac'
    args=[ffmpeg,'-hide_banner','-loglevel','error','-f',formats[sample_width],'-ar',str(sample_rate),'-ac',str(channels),'-i','pipe:0',
          '-c:a','flac','-compression_level','5','-bits_per_raw_sample',str(sample_width*8),
          *(['-strict','experimental'] if sample_width==4 else []),'-f','flac',str(temp)]
    try:
        result=subprocess.run(args,input=data,stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=120,
                              **_NO_WINDOW)
        if result.returncode:raise RuntimeError('FLAC encoding failed: '+result.stderr.decode('utf-8',errors='replace')[-600:])
        with temp.open('r+b') as out:
            header=out.read(42)
            if len(header)!=42 or header[:4]!=b'fLaC' or header[4]&127 or header[5:8]!=b'\x00\x00\x22':raise RuntimeError('FLAC encoding produced invalid STREAMINFO')
            stream=int.from_bytes(header[18:26],'big')
            actual=(stream>>44,((stream>>41)&7)+1,((stream>>36)&31)+1,stream&((1<<36)-1))
            if actual[0]!=sample_rate or actual[1]!=channels or actual[2]<sample_width*8 or actual[3]!=len(data)//(channels*sample_width):
                raise RuntimeError('FLAC encoding changed PCM format or sample count')
            os.fsync(out.fileno())
        os.replace(temp,dest)
    except (OSError,subprocess.TimeoutExpired) as error:raise RuntimeError('FLAC encoding failed') from error
    finally:
        if temp.exists():temp.unlink()


class AudioFrameSource(Protocol):
    def start(self):...
    def read_pcm16(self)->bytes:...
    def stop(self):...


class RecordingAudioSidecar:
    def __init__(self,source,*,spool_dir,clock=time.monotonic_ns,background=True,ffmpeg=None):
        from ..dataset.video import ffmpeg_path
        try:self.ffmpeg=ffmpeg_path(ffmpeg)
        except RuntimeError as error:raise OSError('microphone FLAC encoder unavailable: '+str(error)) from error
        self.source=source;self.clock=clock;self.lock=threading.Lock();self.stop_event=threading.Event();self.error=None;self.commit_failed=False;self.closed=False;self.thread=None;self.frames=0
        self.rms_db=-120.;self.peak=0.;self.last_loud_ns=time.monotonic_ns()
        self.folder=Path(spool_dir);self.folder.mkdir(parents=True,exist_ok=True);self.path=self.folder/(uuid4().hex+'.pcm');self.fp=self.path.open('x+b');self.meta_path=self.path.with_suffix('.json')
        try:
            self.source.start();self.origin_ns=clock()
            temp_meta=self.meta_path.with_suffix('.json.tmp')
            try:
                with temp_meta.open('x',encoding='utf8') as out:
                    json.dump(dict(format='legamer-mic-spool-v1',origin_ns=self.origin_ns,sample_rate=16000,channels=1,sample_width=2),out);out.flush();os.fsync(out.fileno())
                os.replace(temp_meta,self.meta_path)
            finally:
                if temp_meta.exists():temp_meta.unlink()
            if background:self.thread=threading.Thread(target=self._run,name='legamer-mic-spool',daemon=True);self.thread.start()
        except BaseException:
            try:self.source.stop()
            finally:
                self.fp.close();self.path.unlink()
                if self.meta_path.exists():self.meta_path.unlink()
            raise
    def pump(self):
        if self.error is not None:raise RuntimeError('microphone spool failed') from self.error
        data=self.source.read_pcm16()
        if not isinstance(data,bytes) or len(data)%2:raise ValueError('source must return PCM16 bytes')
        if data:
            import numpy as np
            samples=np.frombuffer(data,dtype='<i2').astype(np.float32)/32768.
            rms=float(np.sqrt(np.mean(samples*samples)));db=20*__import__('math').log10(max(rms,1e-6))
            with self.lock:
                self.fp.seek(0,2);self.fp.write(data);self.fp.flush();self.frames+=len(data)//2
                self.rms_db=db;self.peak=float(np.abs(samples).max())
                if db>-45:self.last_loud_ns=time.monotonic_ns()
        return len(data)//2
    def meter(self):
        with self.lock:return dict(rms_db=self.rms_db,peak=self.peak,device=getattr(self.source,'device_name','마이크 (장치명 확인 불가)'),too_quiet=time.monotonic_ns()-self.last_loud_ns>3_000_000_000,error=str(self.error) if self.error else '')
    def _run(self):
        try:
            while not self.stop_event.wait(.01):self.pump()
        except Exception as error:self.error=error
        finally:
            try:
                self.source.stop()
                if self.error is None:self.pump()
            except Exception as error:self.error=error
    def commit(self,dataset_root,episode_id,*,start_ns=None,end_ns=None):
        try:
            if self.closed:raise RuntimeError('audio sidecar is closed')
            root=Path(dataset_root);eid=_episode_id(episode_id);marker=root/'meta/episodes'/f'{eid}.parquet'
            if not marker.is_file():raise ValueError('audio requires a committed episode')
            if start_ns is None or end_ns is None:
                import pyarrow.parquet as pq
                meta=json.loads(pq.read_table(marker).to_pylist()[0]['meta_json']);start_ns=meta['start_ns'];end_ns=meta['end_ns']
            if type(start_ns) is not int or type(end_ns) is not int or not 0<=start_ns<=end_ns:raise ValueError('invalid audio crop clock')
            # Wait for at most one native 100ms capture buffer, without polling a model.
            needed=max(0,(end_ns-self.origin_ns)*16000//1_000_000_000);deadline=time.monotonic()+.25
            while self.thread and self.frames<needed and self.error is None and time.monotonic()<deadline:time.sleep(.01)
            if self.error is not None:raise RuntimeError('microphone spool failed') from self.error
            first=max(0,(start_ns-self.origin_ns)*16000//1_000_000_000)
            folder=root/'audio';folder.mkdir(exist_ok=True);dest=folder/f'{eid}.flac';metadata=folder/f'{eid}.json'
            if dest.exists() or (folder/f'{eid}.wav').exists() or metadata.exists():raise ValueError('audio already committed')
            with self.lock:
                stop=min(self.frames,needed);first=min(first,stop);self.fp.seek(first*2);data=self.fp.read((stop-first)*2)
            if not data:raise ValueError('no microphone samples cover this episode')
            try:
                encode_pcm_flac(data,dest,sample_rate=16000,channels=1,sample_width=2,ffmpeg=self.ffmpeg)
                # FLAC starts at the actual cropped sample, which may be later than video.
                info=dict(format='legamer-mic-v1',codec='flac',file=dest.name,audio_start_ns=self.origin_ns+first*1_000_000_000//16000,video_start_ns=start_ns,video_end_ns=end_ns,sample_rate=16000,frames=len(data)//2,short_tail_samples=max(0,needed-stop))
                tmp=folder/f'.{eid}-{uuid4().hex}.json.tmp'
                try:
                    with tmp.open('x',encoding='utf8') as f:json.dump(info,f);f.flush();os.fsync(f.fileno())
                    os.replace(tmp,metadata)
                finally:
                    if tmp.exists():tmp.unlink()
            except BaseException:
                if dest.exists() and not metadata.exists():dest.unlink()
                raise
            return dest
        except BaseException:
            self.commit_failed=True
            raise
    def discard(self):
        if self.closed:return
        self.stop_event.set()
        if self.thread:
            self.thread.join(2)
            if self.thread.is_alive():raise RuntimeError('audio source violated nonblocking read contract; spool retained')
        else:self.source.stop()
        self.fp.close();self.closed=True
        if not self.commit_failed:
            self.path.unlink();self.meta_path.unlink()
        if self.folder.exists() and not any(self.folder.iterdir()):self.folder.rmdir()
    close=discard


class WindowsMicSource:
    """WinMM PCM input, constructed only after explicit record_audio opt-in.

    https://learn.microsoft.com/windows/win32/multimedia/managing-waveform-audio-recording
    Small standard-library fallback; no WASAPI dependency or STT model. Native
    capture is unavailable under LEGAMER_TEST_NO_OS_INPUT/offscreen test guards.
    """
    def __init__(self):
        if os.name!='nt' or os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise OSError('native microphone disabled in this environment')
        import ctypes as C
        from ctypes import wintypes as W
        class Format(C.Structure):
            _pack_=2
            _fields_=[('tag',W.WORD),('channels',W.WORD),('rate',W.DWORD),('avg',W.DWORD),('align',W.WORD),('bits',W.WORD),('extra',W.WORD)]
        class Header(C.Structure):
            _fields_=[('data',C.c_void_p),('length',W.DWORD),('recorded',W.DWORD),('user',C.c_size_t),('flags',W.DWORD),('loops',W.DWORD),('next',C.c_void_p),('reserved',C.c_size_t)]
        self.C=C;self.Header=Header;self.format=Format(1,1,16000,32000,2,16,0);self.api=C.WinDLL('winmm');self.handle=C.c_void_p();self.buffers=[];self.index=0;self.running=False;self.tail=b''
        signatures={'waveInOpen':[C.POINTER(C.c_void_p),W.UINT,C.POINTER(Format),C.c_size_t,C.c_size_t,W.DWORD], 'waveInStart':[C.c_void_p], 'waveInReset':[C.c_void_p], 'waveInClose':[C.c_void_p]}
        for name in ('waveInPrepareHeader','waveInUnprepareHeader','waveInAddBuffer'):signatures[name]=[C.c_void_p,C.POINTER(Header),W.UINT]
        for name,args in signatures.items():fn=getattr(self.api,name);fn.argtypes=args;fn.restype=W.UINT
    def _check(self,result):
        if result:raise OSError('WinMM microphone error '+str(result))
    def start(self):
        C=self.C;self._check(self.api.waveInOpen(C.byref(self.handle),0xffffffff,C.byref(self.format),0,0,0))
        try:
            from ctypes import wintypes as W
            class Caps(C.Structure):
                _fields_=[('mid',W.WORD),('pid',W.WORD),('version',W.DWORD),('name',W.WCHAR*32),('formats',W.DWORD),('channels',W.WORD),('reserved',W.WORD)]
            self.api.waveInGetID.argtypes=[C.c_void_p,C.POINTER(W.UINT)];self.api.waveInGetID.restype=W.UINT
            self.api.waveInGetDevCapsW.argtypes=[C.c_size_t,C.POINTER(Caps),W.UINT];self.api.waveInGetDevCapsW.restype=W.UINT
            device=W.UINT();caps=Caps();self._check(self.api.waveInGetID(self.handle,C.byref(device)))
            self._check(self.api.waveInGetDevCapsW(device.value,C.byref(caps),C.sizeof(caps)));self.device_name=caps.name
            for _ in range(20):
                data=C.create_string_buffer(3200);header=self.Header(C.addressof(data),3200,0,0,0,0,None,0)
                self._check(self.api.waveInPrepareHeader(self.handle,C.byref(header),C.sizeof(header)));self.buffers.append((data,header))
                self._check(self.api.waveInAddBuffer(self.handle,C.byref(header),C.sizeof(header)))
            self._check(self.api.waveInStart(self.handle));self.running=True
        except BaseException:self.stop();raise
    def read_pcm16(self):
        if not self.running:data=self.tail;self.tail=b'';return data
        if self.buffers and all(header.flags&1 for _,header in self.buffers):raise OSError('microphone buffer overrun; audio clock continuity lost')
        result=[]
        for _ in range(len(self.buffers)):
            data,header=self.buffers[self.index]
            if not header.flags&1:break
            result.append(data.raw[:header.recorded]);header.recorded=0
            self._check(self.api.waveInAddBuffer(self.handle,self.C.byref(header),self.C.sizeof(header)));self.index=(self.index+1)%len(self.buffers)
        return b''.join(result)
    def stop(self):
        if not self.handle.value:return
        self._check(self.api.waveInReset(self.handle));chunks=[]
        for i in range(len(self.buffers)):
            data,header=self.buffers[(self.index+i)%len(self.buffers)];chunks.append(data.raw[:header.recorded])
            self._check(self.api.waveInUnprepareHeader(self.handle,self.C.byref(header),self.C.sizeof(header)))
        self.tail=b''.join(chunks);self._check(self.api.waveInClose(self.handle));self.handle=self.C.c_void_p();self.running=False;self.buffers=[]
