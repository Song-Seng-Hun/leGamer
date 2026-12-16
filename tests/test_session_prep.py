import json
import pytest

def test_monitor_start_keeps_writer_lock_and_batches_durable_journal(tmp_path,monkeypatch):
    from legamer.capture import session as mod
    from legamer.ui.session import MonitorCaptureSession
    from test_step3 import FakeClock
    from test_step5_monitor_target import FakeMonitors
    clock=FakeClock()
    calls=[]
    real_fsync=mod.os.fsync
    def sync(fd):
        calls.append(fd)
        real_fsync(fd)
    monkeypatch.setattr(mod.os,'fsync',sync)
    session=MonitorCaptureSession(tmp_path,11,backend=FakeMonitors(clock),clock=clock)
    try:
        assert calls==[session.lock_fd,session.journal.fileno()]
        rows=[json.loads(line) for line in session.journal_path.read_text().splitlines()]
        assert [row['kind'] for row in rows]==['start','target']
        assert rows[1]['capture_target']=='monitor'
        assert session.lock.is_file()
        with pytest.raises(FileExistsError):
            mod.open_writer_lease(session.lock)
    finally:
        session.close()
