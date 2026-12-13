"""Serial derived-audio lane. Queue entries hold clocks/paths, never PCM or pixels.

One lazy worker per microphone recording; no audio codec work while holding the
condition. Producers enqueue without waiting for an export. Stop/discard alone
may drain before releasing source PCM. Physical disk/CPU limits still apply.
"""
from collections import deque
from contextvars import copy_context
import threading,time
from ..core.recording_profile import current


MAX_SEGMENT_EXPORTS=8


class AudioExportQueue:
    def __init__(self,*,max_pending=MAX_SEGMENT_EXPORTS,defer=None):
        self.condition=threading.Condition();self.jobs=deque();self.active=None
        self.max_pending=max_pending;self.defer=defer
        self.active_since=None;self.deferred=0;self.deferred_since=None
        self.thread=None;self.closing=False;self.finished=False;self.errors=deque(maxlen=8);self.peak=0
    def submit(self,callback,root,episode_id,start_ns,end_ns):
        args=(root,episode_id,start_ns,end_ns)
        queued=time.perf_counter()
        with self.condition:
            if self.closing:raise RuntimeError('audio export queue is closing')
            count=len(self.jobs)+(self.active is not None)
            if count<self.max_pending:
                self.jobs.append((callback,args,copy_context(),queued))
                self.peak=max(self.peak,count+1)
                if self.thread is None:
                    self.thread=threading.Thread(target=self._run,name='legamer-mic-export',daemon=True);self.thread.start()
                self.condition.notify_all()
                return
        if self.defer is None:raise RuntimeError('audio export queue full')
        # Journal on the sealer, outside the lane lock and off microphone capture.
        self.defer(*args)
        with self.condition:
            self.deferred+=1
            if self.deferred_since is None:self.deferred_since=queued
    def _run(self):
        while True:
            with self.condition:
                self.condition.wait_for(lambda:self.jobs or self.closing)
                if not self.jobs:self.finished=True;self.condition.notify_all();return
                callback,args,context,queued=self.jobs.popleft()
                self.active=args;self.active_since=queued
            began=time.perf_counter();profile=context.run(current)
            try:
                if profile is not None:profile.add('audio_queue_wait',began-queued)
                context.run(callback,args[0],args[1],start_ns=args[2],end_ns=args[3])
            except Exception as error:self.record_error(f'{args[1]}: {error}')
            finally:
                try:
                    if profile is not None:
                        profile.add('audio_export_total',time.perf_counter()-began)
                        profile.save(drop_count=profile.last_drop_count,complete=profile.complete)
                except Exception as error:self.record_error(f'{args[1]}: audio profiling: {error}')
                finally:
                    with self.condition:
                        self.active=None;self.active_since=None;self.condition.notify_all()

    def record_error(self,message):
        with self.condition:self.errors.append(message)

    def snapshot(self):
        with self.condition:
            first=self.jobs[0][3] if self.jobs else None
            oldest=min((t for t in (first,self.active_since,self.deferred_since) if t is not None),default=None)
            return dict(pending=len(self.jobs)+(self.active is not None),deferred=self.deferred,
                        oldest_ms=0 if oldest is None else max(0,round((time.perf_counter()-oldest)*1000)))

    def deferred_exported(self):
        with self.condition:self.deferred=0;self.deferred_since=None
    @property
    def pending(self):
        with self.condition:return len(self.jobs)+(self.active is not None)
    def take_errors(self):
        with self.condition:result=list(self.errors);self.errors.clear();return result
    def descriptors(self):
        with self.condition:
            args=([self.active] if self.active is not None else [])+[job[1] for job in self.jobs]
            return [dict(dataset_root=str(a[0]),episode_id=a[1],start_ns=a[2],end_ns=a[3]) for a in args]
    def close(self,*,wait=True):
        with self.condition:
            self.closing=True
            if self.thread is None:self.finished=True
            self.condition.notify_all();worker=self.thread
        if wait and worker is not None:worker.join()
