"""Opt-in real recorder instrumentation with synthetic pixels; no native sources."""
import json,os,threading
import numpy as np
from legamer.core.recording_profile import RecordingProfile,stage,measure,current
from legamer.capture.session import CaptureSession
from test_step3 import FakeBackend,FakeClock

def test_disabled_recorder_produces_no_profile(tmp_path,monkeypatch):
    monkeypatch.delenv('LEGAMER_CAPTURE_PROFILE',raising=False)
    clock=FakeClock();session=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock)
    assert session.performance is None
    session.poll();session.close()
    assert not (tmp_path/'performance').exists()

def test_profiled_pixels_match_and_real_sealer_stages_are_recorded(tmp_path,monkeypatch):
    from test_perf_recorder_20fps import setup_backend
    from legamer.ui.session import MonitorCaptureSession
    raw=np.random.default_rng(11).integers(16,240,(48,64,4),dtype=np.uint8)
    hashes=[]
    for enabled in (False,True):
        monkeypatch.setenv('LEGAMER_CAPTURE_PROFILE','1' if enabled else '0')
        backend,source,_,state,updates,_=setup_backend('monitor',raw)
        clock=FakeClock();folder=tmp_path/str(enabled)
        session=MonitorCaptureSession(folder,123,backend=backend,clock=clock,async_seal=True,segment_max_frames=3)
        try:
            for index in range(3):
                if index==2:updates.append(np.full_like(raw,88))
                clock.t+=50_000_000;assert session.poll()
            session.close()
        finally:
            if not session.closed:session.close()
            backend.close()
        import pyarrow.parquet as pq
        rows=pq.read_table(next((folder/'frames/screen').glob('*.parquet'))).to_pylist()
        hashes.append([row['raw_image_sha256'] for row in rows])
        if enabled:
            report=json.loads(session.performance.path.read_text())
            assert report['complete'] and report['polls']==report['admitted_frames']==3 and report['drop_count']==0
            assert report['source_hw']==[48,64] and report['queue_max']==1
            stages=report['stages']
            assert stages['capture_backend.cached']['count']==1 and stages['capture_backend.fresh']['count']==2
            assert stages['spool_format']['count']==stages['frame_hash']['count']==3
            from legamer.capture.native_vision import available
            resize_stages=('native_letterbox',) if available() else ('resize_filter','canvas_chw_copy')
            for name in (*resize_stages,'dxgi_acquire','video_encode','video_decode_read','quality_verify','parquet_write','asset_hash','seal_worker_total','seal_queue_wait'):
                assert stages[name]['count']>0,name
            trace=report['timing_trace']
            spans=trace['spans']
            assert trace['frame_gaps_over_100ms']==[] and trace['dropped_spans']==0
            capture_thread=next(span[1] for span in spans if span[0]=='poll_total')
            assert any(span[0]=='video_encode' and span[1]!=capture_thread for span in spans)
            names={span[0] for span in spans if span[1]==capture_thread}
            assert {'capture_target_status','capture_source_setup','capture_monitor_enumeration',
                    'capture_source_create','capture_native_probe','dxgi_acquire'} <= names
    assert hashes[0]==hashes[1]
    assert current() is None

def test_context_is_thread_local_and_exceptions_restore_it(tmp_path):
    p=RecordingProfile(tmp_path/'profile.json')
    class Owner:
        performance=p
        def __init__(self):self.performance=p
        @stage('outer')
        def run(self):
            assert current() is p
            result=[];t=threading.Thread(target=lambda:result.append(current()));t.start();t.join()
            assert result==[None]
            with measure('inner'):raise ValueError('expected')
    import pytest
    with pytest.raises(ValueError,match='expected'):Owner().run()
    assert current() is None
    p.save(drop_count=0,complete=True)
    report=json.loads(p.path.read_text());assert report['stages']['inner']['count']==1

def test_timing_storage_is_bounded_and_report_errors_do_not_break_recording(tmp_path):
    p=RecordingProfile(tmp_path/'blocked'/'profile.json')
    for index in range(12005):p.add('stage',index/1000000)
    assert len(p.samples['stage']['recent'])==12000 and p.samples['stage']['count']==12005
    (tmp_path/'blocked').write_text('not a directory')
    import pytest
    with pytest.warns(RuntimeWarning,match='profile write failed'):p.save(drop_count=0)
    assert p.write_error


def test_trace_records_exact_gap_boundary_and_bounds_retained_spans(tmp_path):
    p=RecordingProfile(tmp_path/'profile.json')
    before=p.started+1.
    p.frame(50_000_000,before)
    p.frame(150_000_000,before+.1)
    p.frame(255_000_000,before+.205)
    for i in range(24001):
        name = 'video_encode' if i % 2 == 0 else 'capture_backend.copy'
        p.add(name,.04,started=before+.13+i/1e6)
    p.add('untracked_stage',.002,started=before+.15)
    p.save(drop_count=0,complete=True)
    trace=json.loads(p.path.read_text())['timing_trace']
    assert trace['frame_gaps_over_100ms']==[[150_000_000,255_000_000,1_100_000,1_205_000]]
    assert trace['gap_callback_timing']==[None]
    assert trace['dropped_spans']==1 and len(trace['spans'])==24000
    assert trace['spans'][0][0] == 'capture_backend.copy'
    assert trace['spans'][0][2:] == [1_130_001,40_000]
    assert trace['spans'][-1][0] == 'video_encode'
    assert trace['spans'][-1][2:] == [1_154_000,40_000]

def test_gap_callback_timing_counts_only_top_level_callbacks(tmp_path):
    p=RecordingProfile(tmp_path/'report.json')
    origin=p.started
    p.frame(0,origin+.010)
    p.frame(150_000_000,origin+.160)
    p.add('io_tick_total',.025,started=origin)
    p.add('controller_poll',.020,started=origin)
    p.add('video_encode',.2,started=origin)
    p.add('io_tick_total',.020,started=origin+.050)
    p.add('recording_storage_check',.010,started=origin+.050)
    p.add('io_tick_total',.020,started=origin+.150)
    p.save(drop_count=0,complete=True)
    trace=json.loads(p.path.read_text())['timing_trace']
    assert trace['gap_callback_timing']==[[45000,105000,80000]]
    assert 'recording_storage_check' in {span[0] for span in trace['spans']}


def test_late_audio_report_does_not_revert_capture_completion_or_drop_count(tmp_path,monkeypatch):
    from types import SimpleNamespace
    import legamer.core.recording_profile as mod
    now=[100.];cpu=[0.]
    monkeypatch.setattr(mod,'time',SimpleNamespace(perf_counter=lambda:now[0]))
    monkeypatch.setattr(mod.os,'times',lambda:SimpleNamespace(user=cpu[0],system=0.))
    p=RecordingProfile(tmp_path/'profile.json')
    now[0]=110.;cpu[0]=5.
    p.save(drop_count=3,complete=True)
    first=json.loads(p.path.read_text())
    assert first['elapsed_seconds']==10. and first['main_process_cpu_one_core_pct']==50.
    now[0]=1110.;cpu[0]=6.
    class Audio:
        def __init__(self):self.performance=p
        @stage('game_audio_finalize')
        def finalize(self):
            assert current() is p
            with measure('audio_encode'):pass
    Audio().finalize();p.save(drop_count=0,complete=False)
    result=json.loads(p.path.read_text())
    assert result['complete'] and result['drop_count']==3
    assert result['elapsed_seconds']==first['elapsed_seconds'] and result['main_process_cpu_one_core_pct']==first['main_process_cpu_one_core_pct']
    assert result['stages']['game_audio_finalize']['count']==1 and result['stages']['audio_encode']['count']==1

def test_real_tray_tick_uses_active_session_profile(tmp_path):
    from types import SimpleNamespace
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import IoWorker
    app=QApplication.instance() or QApplication([])
    p=RecordingProfile(tmp_path/'profile.json');calls=[]
    controller=SimpleNamespace(session=SimpleNamespace(performance=p),poll=lambda:calls.append(current()),
        snapshot=lambda:dict(active=True,status='recording',saving=False))
    worker=IoWorker(controller);worker.recording_timer=lambda active:None
    worker.tick()
    assert calls==[p] and p.samples['io_tick_total']['count']==1 and current() is None

def test_non_os_profile_error_does_not_poison_real_video_finalization(tmp_path,monkeypatch):
    import pytest
    monkeypatch.setenv('LEGAMER_CAPTURE_PROFILE','1')
    clock=FakeClock();session=CaptureSession(tmp_path,123,backend=FakeBackend(clock),clock=clock,segment_max_frames=1)
    session.performance.source_shape=[np.int64(256),np.int64(256)]
    try:
        with pytest.warns(RuntimeWarning,match='profile write failed'):assert session.poll()
        assert session.writer_error is None and 'not JSON serializable' in session.performance.write_error
        assert current() is None
        session.performance.source_shape=[256,256];clock.t+=50_000_000
        assert session.poll();session.close()
        from legamer.dataset.replay import list_episodes
        assert len(list_episodes(tmp_path))==2 and session.writer_error is None
        assert json.loads(session.performance.path.read_text())['complete']
    finally:
        if not session.closed:session.close()

def test_record_command_captures_first_frame_without_timer_wait(tmp_path,monkeypatch):
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import IoWorker
    from legamer.ui.state import SessionController
    from test_monitor_tracking import setup,finish
    app=QApplication.instance() or QApplication([])
    monkeypatch.setenv('LEGAMER_CAPTURE_PROFILE','1')
    ctrl,clock,_,monitor=setup(tmp_path)
    worker=IoWorker(ctrl)
    worker.recording_timer=lambda active:None
    try:
        worker.command('record',None)
        assert monitor.captures==1
        profile=ctrl.session.performance
        for name in ('start_chime','start_input','start_session','start_microphone','start_game_audio','record_start','start_to_first_frame'):
            assert profile.samples[name]['count']==1
        worker.command('record',None)
        assert monitor.captures==1
    finally:
        finish(ctrl)


def test_repeated_ui_drops_checkpoint_and_keep_exact_counts(tmp_path):
    import json
    from dataclasses import replace
    from legamer.ui.session import UiCaptureSession
    from test_step3 import FakeBackend,FakeClock

    clock=FakeClock()
    backend=FakeBackend(clock)
    normal=backend.state
    backend.state=replace(normal,foreground=False)
    with UiCaptureSession(tmp_path,123,backend=backend,clock=clock) as session:
        def records():
            return [json.loads(line) for line in session.journal_path.read_text().splitlines()]
        assert not session.poll()
        first=clock.t
        for _ in range(19):
            clock.t+=50_000_000
            assert not session.poll()
        assert [row['count'] for row in records() if row['kind']=='drop']==[1]
        clock.t+=50_000_000
        assert not session.poll()
        repeat=[row for row in records() if row['kind']=='drop'][-1]
        assert (repeat['count'],repeat['first_ns'],repeat['last_ns'],repeat['total'])==(20,first+50_000_000,clock.t,21)
        clock.t+=50_000_000
        assert not session.poll()
        clock.t+=50_000_000
        backend.state=replace(normal,minimized=True)
        assert not session.poll()
        clock.t+=50_000_000
        backend.state=normal
        recovery_capture=clock.t
        before=records()
        assert session.poll()
        clock.t+=50_000_000
        assert session.poll()
        assert records()==before  # Successful recovery and the next frame do no journal I/O.
        clock.t+=50_000_000
        session.record_drop('schedule_lag',count=3)
        recovery=[row for row in records() if row['kind']=='drop_recovered'][-1]
        assert recovery['reason']=='minimized' and recovery['total']==23
        assert recovery['capture_ns']==recovery_capture
        assert recovery_capture<=recovery['ns']<clock.t
        clock.t+=50_000_000
        session.record_drop('schedule_lag',count=2)
    rows=records()
    assert [row['count'] for row in rows if row['kind']=='drop']==[1,20,1,1,3,2]
    assert sum(row['count'] for row in rows if row['kind']=='drop')==rows[-1]['drop_count']==28
    assert rows[-1]['kind']=='stop'
    assert [row['ns'] for row in rows]==sorted(row['ns'] for row in rows)
