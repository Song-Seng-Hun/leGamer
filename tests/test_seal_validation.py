import pytest
from legamer.capture.session import CaptureSession
from legamer.dataset import recorder
from test_step3 import FakeBackend,FakeClock


def test_vfr_bad_pts_cannot_publish_episode(tmp_path,monkeypatch):
    original=recorder._write_vfr
    def bad_expected_pts(*args,**kwargs):
        pts=original(*args,**kwargs)
        return [pts[0]+1,*pts[1:]]
    monkeypatch.setattr(recorder,'_write_vfr',bad_expected_pts)
    clock=FakeClock()
    s=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock)
    assert s.poll()
    raw=s.segment.rgb
    with pytest.raises(ValueError,match='presentation timestamps'):
        s.close()
    assert raw.is_file()
    assert not list((tmp_path/'meta/episodes').glob('*.parquet'))


def test_capture_reuses_task_registration_and_rechecks_next_session(tmp_path, monkeypatch):
    clock = FakeClock()
    task_path = tmp_path / 'meta' / 'tasks.parquet'
    reads = []
    read_table = recorder.pq.read_table

    def track_reads(path, *args, **kwargs):
        if path == task_path:
            reads.append(path)
        return read_table(path, *args, **kwargs)

    monkeypatch.setattr(recorder.pq, 'read_table', track_reads)
    with CaptureSession(tmp_path, 123, backend=FakeBackend(clock), clock=clock,
                        goal_text='goal', segment_max_frames=1, async_seal=True) as session:
        assert session.poll()
        session.drain_seals(wait=True)
        clock.t += 50_000_000
        assert session.poll()
    assert len(list((tmp_path / 'meta' / 'episodes').glob('*.parquet'))) == 2
    assert len(reads) == 0
    assert len(read_table(task_path)) == 1

    # A sealed cache must not authorize a later session after the registry changes.
    rows = read_table(task_path).to_pylist()
    rows[0]['goal_text'] = 'other'
    recorder.write_table(task_path, rows)
    clock = FakeClock()
    session = CaptureSession(tmp_path, 123, backend=FakeBackend(clock), clock=clock,
                             goal_text='goal')
    assert session.poll()
    with pytest.raises(ValueError, match='task identity collision'):
        session.close()
    assert len(reads) == 1
    assert len(list((tmp_path / 'meta' / 'episodes').glob('*.parquet'))) == 2


def test_ui_focus_resume_waits_for_seal_capacity_and_reuses_admission(tmp_path, monkeypatch):
    from dataclasses import replace
    from threading import Event
    from legamer.ui.session import UiCaptureSession

    clock = FakeClock()
    backend = FakeBackend(clock)
    original_state = backend.state
    status = backend.status
    reads = []

    def count_reads(hwnd):
        reads.append(hwnd)
        return status(hwnd)

    monkeypatch.setattr(backend, 'status', count_reads)
    with UiCaptureSession(tmp_path, 123, backend=backend, clock=clock, max_pending_seals=1) as session:
        entered, release = Event(), Event()
        finalize = session._finalize_segment

        def hold_first_segment(segment):
            entered.set()
            assert release.wait(10)
            return finalize(segment)

        monkeypatch.setattr(session, '_finalize_segment', hold_first_segment)
        try:
            assert session.poll() and session._seal() and entered.wait(3)
            clock.t += 50_000_000
            assert session.poll()
            paused = session.segment
            backend.state = replace(original_state, foreground=False)
            assert not session.poll()
            backend.state = original_state
            assert not session.poll()
            assert session.segment is paused and session.resume_split and backend.captures == 2
            release.set()
            session.drain_seals(wait=True)
            clock.t += 50_000_000
            reads.clear()
            assert session.poll()
            assert len(reads) == 3  # Admission, post-capture, and pre-storage.
            assert session.segment is not paused and not session.resume_split
            assert backend.captures == 3
        finally:
            release.set()


def test_ui_focus_resume_readmits_after_inline_seal(tmp_path, monkeypatch):
    from dataclasses import replace
    from legamer.ui.session import UiCaptureSession

    clock = FakeClock()
    backend = FakeBackend(clock)
    original_state = backend.state
    with UiCaptureSession(tmp_path, 123, backend=backend, clock=clock, async_seal=False) as session:
        assert session.poll()
        backend.state = replace(original_state, foreground=False)
        assert not session.poll()
        backend.state = original_state
        finalize = session._finalize_segment

        def steal_focus(segment):
            result = finalize(segment)
            backend.state = replace(original_state, foreground=False)
            return result

        monkeypatch.setattr(session, '_finalize_segment', steal_focus)
        clock.t += 50_000_000
        assert not session.poll()
        assert backend.captures == 1 and session.segment is None
