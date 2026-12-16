"""Ephemeral CPU-only microphone subtitles. Never write audio or subtitle text.

Spawn isolates CTranslate2 from the recorder's pyarrow DLLs on Windows. Only
three seconds of PCM and one pending window/result are retained; slow inference
replaces pending work, never backpressures microphone or video capture.
"""
import multiprocessing as mp
from pathlib import Path
from queue import Empty,Full
from contextvars import copy_context
import time,unicodedata,threading

DEFAULT_MODEL=Path('E:/AI-Assets/stt_models/whisper-tiny-live')
RATE=16000
WINDOW_BYTES=3*RATE*2
HOP_BYTES=RATE*2
MAX_AGE_S=5.
FIRST_START_AGE_S=10.  # Bounded grace for one request while the model loads.
FRAME_BYTES=RATE*2//50
FIRST_PREVIEW_FRAMES=25  # 500 ms of voiced frames
UPDATE_PREVIEW_FRAMES=50
SPEECH_RMS=96  # about -51 dBFS; Whisper still runs its own VAD
TRACE_INPUT_LIMIT=16
IDLE_PREVIEW_FRAMES=120 * 50


def _request_age_limit(request):
    return FIRST_START_AGE_S if len(request) == 4 and request[3] else MAX_AGE_S


def _boost_quiet_window(samples):
    """Bounded gain for the CPU preview's copy of already-admitted speech."""
    import numpy as np
    frame_samples=FRAME_BYTES//2
    complete=len(samples)//frame_samples*frame_samples
    if not complete:return samples
    frame_power=np.mean(np.square(samples[:complete].reshape(-1,frame_samples)),axis=1)
    active_rms=float(np.sqrt(np.percentile(frame_power,80)))
    if not 0<active_rms<.0316:return samples  # leave -30 dBFS and louder as recorded
    gain=min(8.,.0562/active_rms,.85/float(np.max(np.abs(samples))))
    return samples*gain if gain>1. else samples


def _replace(queue,value):
    try:queue.put_nowait(value);return
    except Full:pass
    try:queue.get_nowait()
    except Empty:pass
    try:queue.put_nowait(value)
    except Full:pass   # multiprocessing feeder may still own the slot; skip, never wait


def _exit_with_parent(parent):
    # Kernel sentinel also fires on End Task/os._exit, including model loading.
    # Only this expendable STT child exits; no recording or data owner is killed.
    import os
    from multiprocessing.connection import wait
    wait([parent.sentinel])
    os._exit(0)


def _recognize(model_path,inbox,outbox,stop,input_times=None):
    import os,contextlib
    parent=mp.parent_process()
    if parent is not None:
        threading.Thread(target=_exit_with_parent,args=(parent,),name='subtitle-parent-lifetime',daemon=True).start()
    # Libraries must never print a recognized utterance or exception payload.
    with open(os.devnull,'w') as sink,contextlib.redirect_stdout(sink),contextlib.redirect_stderr(sink):
        try:
            import numpy as np
            from faster_whisper import WhisperModel
            model=WhisperModel(model_path,device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=True)
            _replace(outbox,('ready',time.monotonic(),''))
            trace_index=0
            while not stop.is_set():
                try:request=inbox.get(timeout=.2)
                except Empty:continue
                stamp,pcm=request[:2]
                age_limit = _request_age_limit(request)
                if time.monotonic()-stamp>age_limit:continue
                samples=np.frombuffer(pcm,dtype='<i2').astype(np.float32)/32768.
                samples=_boost_quiet_window(samples)
                traced=input_times is not None and trace_index<len(input_times)
                if traced:
                    end_sample=request[2]
                    input_times[trace_index:trace_index+2]=(
                        end_sample-len(samples) if end_sample>=0 else -1,end_sample)
                    input_times[trace_index+2]=time.perf_counter_ns()
                segments,_=model.transcribe(samples,language='ko',beam_size=1,best_of=1,
                    condition_on_previous_text=False,without_timestamps=True,vad_filter=True,max_new_tokens=48,
                    vad_parameters=dict(min_speech_duration_ms=120,min_silence_duration_ms=250,speech_pad_ms=150))
                text=' '.join(s.text.strip() for s in segments).strip()
                if traced:
                    input_times[trace_index+3]=time.perf_counter_ns()
                    trace_index+=4
                text=''.join(c for c in text if not unicodedata.category(c).startswith('C'))[-160:]
                now = time.monotonic()
                if not stop.is_set() and now-stamp<=age_limit:
                    _replace(outbox,('text',now if age_limit > MAX_AGE_S else stamp,text))
        except Exception:
            _replace(outbox,('error',time.monotonic(),''))


class LiveSubtitlePreview:
    """At most one CPU child, loaded on speech from a provisioned local cache.

    Recorder thread calls feed/close. GUI calls poll; results never enter the
    controller snapshot or TextEvent history. Disable via --no-live-subtitles
    when CPU headroom is scarce. Runtime never downloads a missing model.
    """
    def __init__(self,model_path=DEFAULT_MODEL,*,deferred=False):
        from ..core.recording_profile import current
        self.model_path=str(model_path);self.buffer=bytearray()
        self.frame_tail=b'';self.voiced_run=0;self.quiet_frames=0
        self.speech_active=False;self.fresh_frames=0
        self.preview_sent=False
        self.process=None;self.inbox=None;self.outbox=None;self.stop=None
        self.closed=False;self.status='loading';self.text='';self.stamp=0.
        self._lifecycle=threading.Lock();self._starter=None;self._starting=False;self._pending=None
        self._deferred=deferred;self._preserve_first=deferred;self._first_enqueued=False
        self._speech_armed=False;self._queued_latest=None
        self._retiring=None;self._retired_inputs=()
        self._profile=current();self._input_times=None;self._source_bytes=0;self._contiguous=True
    def start(self):
        self._begin_start(background=False)

    def start_background(self):
        self._begin_start(background=True)

    def arm_on_speech(self):
        """Allow a recording preview to load the model on qualified speech."""
        with self._lifecycle:
            if self.closed or self._starting or self.process is not None or self.status=='missing':
                return
            self._speech_armed=True
            self._preserve_first=True
            self.status='waiting'
            pending=self._pending
            if pending is not None:
                self._pending=(pending[0],pending[1],pending[2] if len(pending)>2 else -1,True)
            ready=pending is not None or self.speech_active
        if ready:self.start_background()

    def _begin_start(self,*,background):
        with self._lifecycle:
            if (self.closed or self._starting or self._retiring is not None
                    or self.process is not None or self.status in ('missing','error')):
                return
            self._starting=True
            self.status='loading'
            self._deferred=False
            if background:
                context=copy_context()
                self._starter=threading.Thread(target=context.run,args=(self._launch,),name='legamer-subtitle-start',daemon=True)
                try:self._starter.start()
                except RuntimeError:
                    self._starting=False
                    self.status='error'
                    self.closed=True
                return
        self._launch()

    def _launch(self):
        from ..core.recording_profile import measure
        process=inbox=outbox=stop=input_times=None
        adopted=False
        try:
            if not all((Path(self.model_path)/name).is_file() for name in ('model.bin','config.json','tokenizer.json')):
                with self._lifecycle:
                    if not self.closed:self.status='missing'
                return
            with measure('subtitle_process_start'):
                with measure('subtitle_ipc_setup'):
                    ctx=mp.get_context('spawn')
                    inbox=ctx.Queue(maxsize=1)
                    outbox=ctx.Queue(maxsize=1)
                    stop=ctx.Event()
                    if self._profile is not None:input_times=ctx.RawArray('q',TRACE_INPUT_LIMIT*4)
                inbox._ignore_epipe=True
                process=ctx.Process(target=_recognize,args=(self.model_path,inbox,outbox,stop,input_times),name='legamer-live-subtitles',daemon=True)
                with self._lifecycle:
                    if self.closed:return
                with measure('subtitle_process_spawn'):
                    process.start()
            with self._lifecycle:
                if self.closed:return
                pending=self._pending
                if pending is not None and time.monotonic()-pending[0]<=_request_age_limit(pending):
                    _replace(inbox,pending)
                    self._first_enqueued=True
                self.process,self.inbox,self.outbox,self.stop=process,inbox,outbox,stop
                self._input_times=input_times
                adopted=True
        except (OSError,RuntimeError,ValueError,ImportError):
            with self._lifecycle:
                if not self.closed:
                    self.status='error'
                    self.closed=True
        finally:
            with self._lifecycle:
                self._pending=None
                self._starting=False
            if not adopted:self._close_worker(process,inbox,outbox,stop)

    def _retire_idle_worker(self):
        with self._lifecycle:
            if self.closed or self._starting or self.process is None or self.status not in ('ready','text'):
                return
            worker=(self.process,self.inbox,self.outbox,self.stop)
            input_times=self._input_times
            thread=threading.Thread(target=self._finish_idle_retirement,args=(worker,input_times),
                                    name='legamer-subtitle-idle-close',daemon=True)
            try:thread.start()
            except RuntimeError:return  # Keep the existing child if cleanup could not start.
            self._retiring=thread
            self.process=self.inbox=self.outbox=self.stop=self._input_times=None
            self._first_enqueued=False;self._preserve_first=True
            self._queued_latest=None;self.text='';self.status='waiting'

    def _finish_idle_retirement(self,worker,input_times):
        try:stopped=self._close_worker(*worker)
        except (OSError,ValueError):stopped=False
        with self._lifecycle:
            self._retiring=None
            if not stopped:
                # Keep the surviving handle for close and refuse to spawn another child.
                self.process=worker[0]
                self.status='error'
                return
            if input_times is not None:
                used=tuple(value for i in range(0,len(input_times),4)
                           if input_times[i+2] for value in input_times[i:i+4])
                self._retired_inputs=(self._retired_inputs+used)[:TRACE_INPUT_LIMIT*4]
            restart=not self.closed and (self.speech_active or self._pending is not None)
        if restart:self.start_background()

    def feed(self,pcm):
        if self._profile is not None:
            self._source_bytes+=len(pcm)
            if len(pcm)>WINDOW_BYTES:self._contiguous=False
        if self.closed or (self.process is None and not (self._starting or self._deferred or self._speech_armed)) or self.status in ('missing','error'):return
        import numpy as np

        data=self.frame_tail+pcm[-WINDOW_BYTES:]
        complete=len(data)//FRAME_BYTES*FRAME_BYTES
        self.frame_tail=data[complete:]
        if not complete:return
        frames=np.frombuffer(data[:complete],dtype='<i2').reshape(-1,FRAME_BYTES//2)
        levels=np.mean(np.square(frames,dtype=np.float32),axis=1)
        latest=None
        end_sample=-1
        heard_speech=False
        preserve_first = self._preserve_first and not self._first_enqueued and self._pending is None
        for offset,loud in enumerate(levels>=SPEECH_RMS**2):
            start=offset*FRAME_BYTES
            self.buffer.extend(data[start:start+FRAME_BYTES])
            del self.buffer[:-WINDOW_BYTES]
            if loud:
                self.voiced_run+=1
                self.quiet_frames=0
                if self.voiced_run>=2:
                    self.speech_active=True
                    heard_speech=True
                if self.speech_active:self.fresh_frames+=1
            else:
                self.voiced_run=0
                self.quiet_frames+=1
                if not self.speech_active:del self.buffer[:-8*FRAME_BYTES]
            ended = self.speech_active and self.quiet_frames>=13
            due = self.fresh_frames>=(UPDATE_PREVIEW_FRAMES if self.preview_sent else FIRST_PREVIEW_FRAMES)
            if ((ended and self.fresh_frames) or due) and (latest is None or not preserve_first):
                latest=bytes(self.buffer)
                if self._profile is not None and self._contiguous:end_sample=(self._source_bytes-len(data)+start+FRAME_BYTES)//2
            if ended:
                self.speech_active=False
                self.preview_sent=False
                self.fresh_frames=0
                self.buffer.clear()
            elif due:
                self.preview_sent=True
                self.fresh_frames=0
        if latest is not None:
            with self._lifecycle:
                if self.closed or self.status in ('missing','error'):return
                request=(time.monotonic(),latest)
                if self._speech_armed and not self._first_enqueued:
                    request+=(end_sample,True)
                elif self._profile is not None:request+=(end_sample,)
                if self.inbox is None:
                    if not self._preserve_first or self._pending is None or request[0]-self._pending[0]>_request_age_limit(self._pending):
                        self._pending=request
                    elif self._speech_armed:
                        self._queued_latest=(request[0],request[1],end_sample)
                else:
                    try:
                        if self._preserve_first:
                            # Until the first window is consumed, later requests
                            # cannot evict it from the single-slot worker queue.
                            try:self.inbox.put_nowait(request)
                            except Full:
                                if self._speech_armed:self._queued_latest=request
                                return
                            self._queued_latest=None
                            if self._first_enqueued:self._preserve_first=False
                            self._first_enqueued=True
                        else:_replace(self.inbox,request)
                    except (OSError,ValueError):self.status='error'
        if self._speech_armed:
            if heard_speech and self.process is None and not self._starting:
                self.start_background()
            elif self.process is not None and not self.speech_active and self.quiet_frames>=IDLE_PREVIEW_FRAMES:
                self._retire_idle_worker()

    def poll(self):
        with self._lifecycle:
            if self.closed:return '실시간 자막 사용 불가 · 녹음은 계속됩니다' if self.status=='error' else ''
            if self._queued_latest is not None and self.inbox is not None:
                # Keep at most one fallback behind the protected first request.
                pending=self._queued_latest
                if not self.closed and pending is not None:
                    if time.monotonic()-pending[0]>MAX_AGE_S:
                        self._queued_latest=None
                    else:
                        try:self.inbox.put_nowait(pending)
                        except Full:pass
                        except (OSError,ValueError):
                            self.status='error';self._queued_latest=None
                        else:
                            self._preserve_first=False;self._queued_latest=None
            if self.outbox is not None:
                try:
                    while True:
                        status,stamp,text=self.outbox.get_nowait()
                        self.status=status;self.stamp=stamp;self.text=text
                except (Empty,OSError,ValueError):pass
            if self.process is not None and self.process.exitcode is not None and self.status not in ('error','missing'):
                self.status='error';self.text=''
            if self.status=='missing':return '실시간 자막 모델 없음 · 녹음은 계속됩니다'
            if self.status=='error':return '실시간 자막 사용 불가 · 녹음은 계속됩니다'
            if self.status=='loading':return '음성 확인 준비 중…'
            return self.text if time.monotonic()-self.stamp<=MAX_AGE_S else ''
    def close(self):
        with self._lifecycle:
            if self.closed:return
            self.closed=True;self.buffer.clear();self.frame_tail=b'';self.text='';self._pending=None;self._queued_latest=None
            process,inbox,outbox,stop=self.process,self.inbox,self.outbox,self.stop
            retiring=self._retiring
        # If spawn is still running, the launcher owns any unpublished handles.
        self._close_worker(process,inbox,outbox,stop)
        if retiring is not None:
            # Cleanup stays off the PCM feed. Stop may wait for bounded child/IPC cleanup.
            retiring.join(1)
            with self._lifecycle:
                remaining=self.process
            if remaining is not None:self._close_worker(remaining,None,None,None)
        if self._profile is not None:
            inputs=self._retired_inputs+tuple(self._input_times or ())
            if inputs:self._profile.record_subtitle_inputs(inputs[:TRACE_INPUT_LIMIT*4])

    @staticmethod
    def _close_worker(process,inbox,outbox,stop):
        if stop is not None:stop.set()
        if process is not None and process.pid is not None:
            process.join(.05)
            if process.is_alive():process.terminate();process.join(.25)
            if process.is_alive():process.kill();process.join(.25)
        stopped=process is None or process.pid is None or not process.is_alive()
        if inbox is not None and stopped:
            # Close the parent's read end to unblock a feeder with unread PCM.
            inbox._reader.close()
        for queue in (inbox,outbox):
            if queue is not None:queue.cancel_join_thread();queue.close()
        if inbox is not None and inbox._thread is not None:
            inbox._thread.join(.25)
            stopped=stopped and not inbox._thread.is_alive()
        return stopped
