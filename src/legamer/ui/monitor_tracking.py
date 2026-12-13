"""One read-only desktop metadata query at a time, off the recording owner."""
from concurrent.futures import Future
from contextvars import copy_context
from queue import Full, Queue
from threading import Event, Thread
from time import monotonic
from ..core.recording_profile import measure


class MonitorTrackingProbe:
    def __init__(self):
        self.requests = Queue(maxsize=1)
        self.closed = Event()
        self.worker = Thread(target=self._run, name="legamer-monitor-tracking", daemon=True)
        self.worker.start()

    def _run(self):
        while not self.closed.is_set():
            request = self.requests.get()
            if request is None or self.closed.is_set():
                return
            query, context, result = request
            try:
                result.set_result(context.run(query))
            except Exception as error:
                result.set_exception(error)

    def submit(self, query):
        future = Future()
        self.requests.put_nowait((query, copy_context(), future))
        return future

    def close(self):
        self.closed.set()
        try:
            self.requests.put_nowait(None)
        except Full:
            pass
        self.worker.join(.25)


def _on_monitor(candidate, monitor_rect):
    if candidate is None or monitor_rect is None:
        return candidate
    width,height,x,y=candidate.state.geometry
    left,top,right,bottom=monitor_rect
    return candidate if x < right and y < bottom and x+width > left and y+height > top else None


def query_monitor_target(backend, selected, *, monitor_rect=None):
    """Read desktop metadata. Only the caller can change tracking/session state."""
    import os
    from ..capture.backend import ForegroundWindow, capture_foreground

    with measure("monitor_metadata_query"):
        sample_time = monotonic()
        candidate = None
        selection_invalid = False
        if selected is not None:
            hwnd, pid, title = selected
            try:
                state = backend.status(hwnd)
            except OSError:
                state = None
            selection_invalid = state is None or not state.valid or state.pid != pid or pid <= 0 or pid == os.getpid()
            if not selection_invalid and state.rejection(pid) is None:
                candidate = _on_monitor(ForegroundWindow(state, title, "selected"), monitor_rect)
        if candidate is None and hasattr(backend, "foreground_window"):
            try:
                candidate = _on_monitor(capture_foreground(backend.foreground_window()), monitor_rect)
            except OSError:
                if not hasattr(backend, "topmost_window"):
                    raise
        if candidate is None and hasattr(backend, "topmost_window"):
            candidate = _on_monitor(backend.topmost_window(monitor_rect=monitor_rect), monitor_rect)
        name = None
        if candidate is not None and hasattr(backend, "process_name"):
            try:
                name = backend.process_name(candidate.state.pid) or ""
            except OSError:
                name = ""
    return sample_time, candidate, selection_invalid, name
