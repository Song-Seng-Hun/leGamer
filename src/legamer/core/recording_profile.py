"""Opt-in recorder timings; no pixels, keys, audio, polling thread or native hooks."""
from array import array
from bisect import bisect_right
from collections import deque
from contextlib import contextmanager
from contextvars import ContextVar
from functools import wraps
from itertools import chain
from pathlib import Path
from struct import Struct
import json,math,os,threading,time,warnings

_current=ContextVar('legamer_recording_profile',default=None)
_RECENT_LIMIT=12000
_TRACE_LIMIT=24000
_TRACE_RECORD=Struct('<IQqq')  # stage ID, thread ID, start and duration in microseconds
_TRACE_STAGES=frozenset({
    'io_tick_total','controller_poll','publish_state','poll_total','monitor_tracking','input_observe',
    'recording_storage_check','feedback_drain','session_poll_call','retired_audio_collect','game_audio_schedule',
    'dxgi_acquire','dxgi_poll_copy','source_snapshot_copy','native_letterbox',
    'capture_target_status','capture_source_setup','capture_source_close','capture_monitor_enumeration',
    'capture_source_create','capture_native_import','dxgi_create_duplication',
    'capture_native_probe','capture_source_prepared',
    'frame_record_total','spool_format','spool_write','frame_hash',
    'seal_worker_total','seal_spool_sync','video_finalize_total','video_encode',
    'video_decode_read','quality_verify','parquet_write','asset_hash',
    'audio_encode','subtitle_after_first_frame','subtitle_process_start','subtitle_ipc_setup','subtitle_process_spawn',
})

def memory_bytes():
    """Main-process working set now; peak is process-lifetime, not session-only."""
    if os.name!='nt':return None
    import ctypes as C
    class Counters(C.Structure):
        _fields_=[('cb',C.c_ulong),('faults',C.c_ulong)]+[(n,C.c_size_t) for n in ('peak_working_set','working_set','peak_paged','paged','peak_nonpaged','nonpaged','pagefile','peak_pagefile')]
    k=C.WinDLL('kernel32');k.GetCurrentProcess.restype=C.c_void_p
    api=C.WinDLL('psapi').GetProcessMemoryInfo;api.argtypes=[C.c_void_p,C.POINTER(Counters),C.c_ulong];api.restype=C.c_int
    counters=Counters();counters.cb=C.sizeof(counters)
    if not api(k.GetCurrentProcess(),C.byref(counters),C.sizeof(counters)):return None
    return dict(working_set=counters.working_set,peak_working_set_process_lifetime=counters.peak_working_set)

def process_io_bytes():
    """Process I/O request counters, including cache/pipes; not physical disk bandwidth."""
    if os.name!='nt':return None
    import ctypes as C
    class Counters(C.Structure):
        _fields_=[(name,C.c_ulonglong) for name in ('read_operations','write_operations','other_operations','read_bytes','write_bytes','other_bytes')]
    kernel=C.WinDLL('kernel32');kernel.GetCurrentProcess.restype=C.c_void_p
    kernel.GetProcessIoCounters.argtypes=[C.c_void_p,C.POINTER(Counters)];kernel.GetProcessIoCounters.restype=C.c_int
    counters=Counters()
    if not kernel.GetProcessIoCounters(kernel.GetCurrentProcess(),C.byref(counters)):return None
    return {name:getattr(counters,name) for name,_ in Counters._fields_}


def frame_gap_callback_timing(gaps, spans):
    # Measure wall time in the recorder callback on the existing trace clock.
    callbacks = sorted((start, start + duration) for stage, _, start, duration in spans if stage == 'io_tick_total')
    starts = [start for start, _ in callbacks]
    ends = [end for _, end in callbacks]
    rows = []
    for _, _, first, last in gaps:
        # Both frame marks must be enclosed by retained callbacks. Gaps across a
        # truncated trace or a handover lack enough evidence for attribution.
        start_index = bisect_right(starts, first) - 1
        end_index = bisect_right(starts, last) - 1
        if start_index < 0 or last <= first or first > ends[start_index] or last > ends[end_index]:
            rows.append(None)
            continue
        cursor = first
        busy = longest_outside = 0
        for start, end in callbacks[start_index:end_index + 1]:
            start = min(last, max(cursor, start))
            end = min(last, max(start, end))
            longest_outside = max(longest_outside, start - cursor)
            busy += end - start
            cursor = end
        rows.append([busy, last - first - busy, longest_outside])
    return rows


class RecordingProfile:
    def __init__(self,path):
        self.path=Path(path);self.lock=threading.Lock();self.save_lock=threading.Lock();self.samples={};self.started=time.perf_counter();self.cpu=os.times()
        self.accepted=0;self.polls=0;self.errors=0;self.first_poll=None;self.last_poll=None;self.queue_max=0;self.source_shape=None
        self.memory_start=memory_bytes();self.io_start=process_io_bytes();self.write_error=None;self.last_drop_count=0;self.complete=False;self.completion_usage=None
        self.trace=bytearray();self.trace_count=0;self._trace_stage_ids={}
        self.frame_gaps=deque(maxlen=256);self.frame_gap_count=0;self.last_frame_stamp=None
        self.subtitle_inputs=None
        self.capture_transitions=deque(maxlen=64)
        self.capture_transition_count=0
    def add(self,name,seconds,*,started=None):
        with self.lock:
            self._record_sample(name,seconds)
            if started is not None and (name in _TRACE_STAGES or name.startswith('capture_backend.')):
                stage_id=self._trace_stage_ids.setdefault(name,len(self._trace_stage_ids))
                record=(stage_id,threading.get_ident(),round((started-self.started)*1e6),round(seconds*1e6))
                if self.trace_count<_TRACE_LIMIT:
                    self.trace.extend(_TRACE_RECORD.pack(*record))
                else:
                    offset=self.trace_count%_TRACE_LIMIT*_TRACE_RECORD.size
                    _TRACE_RECORD.pack_into(self.trace,offset,*record)
                self.trace_count+=1

    def _record_sample(self,name,seconds):
        value=self.samples.get(name)
        if value is None:
            value=dict(count=0,total=0.,maximum=0.,recent=array('d'))
            self.samples[name]=value
        count=value['count']
        recent=value['recent']
        if count<_RECENT_LIMIT:
            recent.append(seconds)
        else:
            recent[count%_RECENT_LIMIT]=seconds
        value['count']=count+1
        value['total']+=seconds
        value['maximum']=max(value['maximum'],seconds)
    def frame(self,capture_ns,stamp):
        with self.lock:
            previous=self.last_frame_stamp
            offset=round((stamp-self.started)*1e6)
            if previous is not None and capture_ns-previous[0]>100_000_000:
                self.frame_gaps.append((previous[0],capture_ns,previous[1],offset))
                self.frame_gap_count+=1
            self.last_frame_stamp=(capture_ns,offset)
    def capture_transition(self, event, reason=''):
        offset_us=round((time.perf_counter()-self.started)*1e6)
        with self.lock:
            self.capture_transitions.append((offset_us,event,reason[:320]))
            self.capture_transition_count+=1

    def record_subtitle_inputs(self,times):
        origin_ns=round(self.started*1_000_000_000)
        rows=[]
        for begin,end,started,finished in zip(times[::4],times[1::4],times[2::4],times[3::4]):
            if started==0:break
            rows.append((begin if begin>=0 else None,end if end>=0 else None,
                         (started-origin_ns)//1000,(finished-origin_ns)//1000 if finished else None))
        with self.lock:self.subtitle_inputs=rows
    def tick(self,started,result,error):
        with self.lock:
            if self.last_poll is not None:self.add_unlocked_interval(started-self.last_poll)
            if self.first_poll is None:self.first_poll=started
            self.last_poll=started;self.polls+=1;self.accepted+=result is True;self.errors+=error
    def add_unlocked_interval(self,seconds):
        self._record_sample('poll_interval',seconds)
    def save(self,*,drop_count,complete=False):
        try:
            with self.save_lock:self._save(drop_count=drop_count,complete=complete)
        except Exception as error:
            self.write_error=str(error)
            try:warnings.warn('Recording profile write failed: '+str(error),RuntimeWarning)
            except Exception:pass  # Warning filters/handlers must not abort media either.
    def _save(self,*,drop_count,complete):
        self.last_drop_count=max(self.last_drop_count,drop_count);self.complete=self.complete or complete
        io_now=process_io_bytes();io_elapsed=time.perf_counter()-self.started
        with self.lock:
            snapshot={name:dict(count=v['count'],total=v['total'],maximum=v['maximum'],recent=v['recent'][:]) for name,v in self.samples.items()}
            elapsed=time.perf_counter()-self.started;cpu=os.times()
            cpu_pct=100*((cpu.user-self.cpu.user)+(cpu.system-self.cpu.system))/elapsed
            if self.complete and self.completion_usage is None:self.completion_usage=(elapsed,cpu_pct)
            if self.completion_usage is not None:elapsed,cpu_pct=self.completion_usage
            capture_span=(self.last_poll-self.first_poll+.05) if self.first_poll is not None else 0.
            result=dict(format='legamer-recording-profile-v1',complete=self.complete,elapsed_seconds=elapsed,capture_span_seconds=capture_span,
                polls=self.polls,admitted_frames=self.accepted,drop_count=self.last_drop_count,poll_errors=self.errors,
                admitted_fps=self.accepted/capture_span if capture_span else 0.,queue_max=self.queue_max,source_hw=self.source_shape,
                main_process_cpu_one_core_pct=cpu_pct,
                memory_start=self.memory_start,
                accounting='Nested stages overlap; worker and callback times overlap capture. Do not sum. CPU excludes FFmpeg child processes. Percentiles use latest12000 samples; count/mean/max are cumulative. Capture span includes pauses; final elapsed includes drain. No acquisition GPU timestamps. Profiling overhead included.')
            if self.complete:
                trace=memoryview(bytes(self.trace))
                trace_stage_names=tuple(self._trace_stage_ids)
                dropped_spans=max(0,self.trace_count-_TRACE_LIMIT)
                trace_split=self.trace_count%_TRACE_LIMIT*_TRACE_RECORD.size if dropped_spans else 0
                result['timing_trace']=dict(clock='perf_counter offset from profile start',
                    span_columns=['stage','thread_id','start_us','duration_us'],
                    dropped_spans=dropped_spans,
                    gap_columns=['previous_capture_ns','capture_ns','previous_offset_us','offset_us'],
                    frame_gaps_over_100ms=list(self.frame_gaps),dropped_gaps=self.frame_gap_count-len(self.frame_gaps))
                if self.capture_transitions:
                    result['timing_trace']['capture_transition_columns']=['offset_us','event','reason']
                    result['timing_trace']['capture_transitions']=list(self.capture_transitions)
                    result['timing_trace']['dropped_capture_transitions']=self.capture_transition_count-len(self.capture_transitions)
                if self.subtitle_inputs is not None:
                    result['timing_trace']['subtitle_inputs']=dict(sample_rate=16000,
                        columns=['mic_start_sample','mic_end_sample_exclusive','decode_start_us','decode_end_us'],
                        first_windows=self.subtitle_inputs)
        if 'timing_trace' in result:
            # Expand the native records only for JSON, after releasing capture's lock.
            ordered_trace=chain(_TRACE_RECORD.iter_unpack(trace[trace_split:]),
                                _TRACE_RECORD.iter_unpack(trace[:trace_split]))
            timing_trace=result['timing_trace']
            timing_trace['spans']=[
                (trace_stage_names[stage_id],thread_id,start_us,duration_us)
                for stage_id,thread_id,start_us,duration_us in ordered_trace
            ]
            timing_trace['gap_callback_columns']=['in_io_callback_us','outside_io_callback_us','longest_outside_callback_us']
            timing_trace['gap_callback_timing']=frame_gap_callback_timing(timing_trace['frame_gaps_over_100ms'],
                                                                       timing_trace['spans'])
        metrics={}
        for name,v in snapshot.items():
            ordered=sorted(v['recent']);n=len(ordered)
            metrics[name]=dict(count=v['count'],mean_ms=v['total']/v['count']*1000,max_ms=v['maximum']*1000,
                p50_ms=ordered[max(0,math.ceil(n*.5)-1)]*1000,p95_ms=ordered[max(0,math.ceil(n*.95)-1)]*1000,percentile_window_samples=n)
        result.update(memory_now=memory_bytes(),stages=metrics,process_io_since_start=None if io_now is None or self.io_start is None else dict(sample_elapsed_seconds=io_elapsed,**{k:io_now[k]-self.io_start[k] for k in io_now}))
        self.path.parent.mkdir(parents=True,exist_ok=True);temp=self.path.with_suffix('.json.tmp')
        with temp.open('w',encoding='utf8') as out:
            json.dump(result,out,indent=2)
        os.replace(temp,self.path)

@contextmanager
def profile_scope(profile):
    token=_current.set(profile)
    try:yield
    finally:_current.reset(token)


@contextmanager
def measure(name):
    p=_current.get()
    if p is None:yield;return
    start=time.perf_counter()
    try:yield
    finally:p.add(name,time.perf_counter()-start,started=start)

def stage(name):
    def decorate(fn):
        @wraps(fn)
        def wrapped(*args,**kwargs):
            owner=getattr(args[0],'__dict__',{}) if args else {}
            p=owner.get('performance') or _current.get()
            if p is None and name=='io_tick_total':
                session=getattr(owner.get('controller'),'session',None)
                p=getattr(session,'performance',None)
            if p is None:return fn(*args,**kwargs)
            token=_current.set(p);start=time.perf_counter();result=None;error=False
            try:
                result=fn(*args,**kwargs);return result
            except BaseException:error=True;raise
            finally:
                label=name
                if name=='capture_backend':label+='.'+owner.get('profile_frame_kind','unknown')
                try:
                    p.add(label,time.perf_counter()-start,started=start)
                    if name=='poll_total':p.tick(start,result,error)
                finally:_current.reset(token)
                if name=='game_audio_finalize':p.save(drop_count=p.last_drop_count,complete=p.complete)
        return wrapped
    return decorate

def current():return _current.get()
