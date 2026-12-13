"""Monitor video independent from game/audio tracking; synthetic CPU only."""
import json
from dataclasses import replace
import pytest
from legamer.ui.state import SessionController
from test_active_window_target import Windows,frames,finish
from test_step3 import FakeClock
from test_step5_monitor_target import FakeMonitors

def setup(root,**kw):
    clock=FakeClock();windows=Windows(clock);monitor=FakeMonitors(clock)
    windows.rows={hwnd:replace(row,origin_x=-1000) for hwnd,row in windows.rows.items()}
    ctrl=SessionController(root,backend=windows,monitor_backend=monitor,
        clock_factory=lambda:clock,auto_game_dir=True,**kw)
    return ctrl,clock,windows,monitor

@pytest.mark.parametrize('tracking',['active_window','monitor'])
def test_null_tracking_records_monitor(tmp_path,tracking):
    ctrl,clock,win,monitor=setup(tmp_path)
    getattr(ctrl,'select_'+tracking)() if tracking=='active_window' else ctrl.select_monitor()
    try:
        ctrl.start();frames(ctrl,clock);state=ctrl.snapshot()
        assert state['active'] and state['status']=='recording'
        assert state['target_kind']=='monitor' and state['tracking_pid'] is None
        assert ctrl.session.backend is monitor and monitor.captures==2
        assert state['tracked_target_label']=='모니터 전체'
    finally:finish(ctrl)

def test_selected_background_window_follows_foreground_metadata(tmp_path):
    ctrl,clock,win,monitor=setup(tmp_path)
    win.current=456;ctrl.select_target(123)
    try:
        ctrl.start();frames(ctrl,clock)
        assert ctrl.snapshot()['tracking_pid']==84
        assert ctrl.session.backend is monitor and ctrl.session.hwnd==11
        assert ctrl.feedback_root==tmp_path/'game-b'
        assert ctrl.target==123
        win.current=123
        ctrl.poll();clock.t+=400_000_000;ctrl.poll()
        assert ctrl.snapshot()['tracking_pid']==42
        assert ctrl.session.backend is monitor
    finally:finish(ctrl)

def test_reused_selection_follows_foreground_and_keeps_monitor(tmp_path):
    ctrl,clock,win,monitor=setup(tmp_path)
    ctrl.select_target(123);win.rows[123]=replace(win.rows[123],pid=999);win.current=456
    try:
        ctrl.start();frames(ctrl,clock)
        assert ctrl.snapshot()['tracking_pid']==84 and ctrl.session.backend is monitor
        assert ctrl.snapshot()['tracking_mode']=='active_window'
    finally:finish(ctrl)

def test_tracking_change_seals_owner_not_monitor_or_clock(tmp_path):
    ctrl,clock,win,monitor=setup(tmp_path);win.current=123
    try:
        ctrl.start();frames(ctrl,clock);session=ctrl.session;root=ctrl.feedback_root
        win.current=456;ctrl.poll();clock.t+=200_000_000;ctrl.poll()
        win.current=123;ctrl.poll()
        win.current=456;ctrl.poll();clock.t+=349_000_000;ctrl.poll()
        assert ctrl.snapshot()['tracking_pid']==42
        segment=session.segment
        seal=session._seal
        blocked=[]
        def defer_seal():
            blocked.append(True)
            return False
        session._seal=defer_seal
        try:
            clock.t+=1_000_000;ctrl.poll()
            assert blocked and session.segment is segment and ctrl.snapshot()['tracking_pid']==42
            frame_count=len(segment.frames)
            clock.t+=50_000_000;ctrl.poll()
            assert len(segment.frames)>frame_count and ctrl.snapshot()['tracking_pid']==42
        finally:
            session._seal=seal
        clock.t+=50_000_000;ctrl.poll()
        assert ctrl.snapshot()['tracking_pid']==84
        frames(ctrl,clock)
        assert ctrl.session is session and ctrl.session.clock is clock and ctrl.feedback_root==root
        assert ctrl.snapshot()['tracking_pid']==84
        win.current=800;ctrl.poll();clock.t+=400_000_000;ctrl.poll()
        assert ctrl.snapshot()['tracking_pid'] is None and ctrl.snapshot()['status']=='recording'
        assert ctrl.session.backend is monitor
    finally:finish(ctrl)
    rows=[json.loads(r) for r in session.journal_path.read_text().splitlines()]
    assert [r['pid'] for r in rows if r['kind']=='tracking']==[84,None]
    import pyarrow.parquet as pq
    frame_rows=[r for p in root.glob('frames/screen/*.parquet') for r in pq.read_table(p).to_pylist()]
    assert {json.loads(r['window_tracking_json'])['pid'] for r in frame_rows}=={42,84,None}

@pytest.mark.parametrize(('unavailable','fallback'),[
    ({'visible':False}, True), ({'minimized':True}, True), ({'width':1}, False),
])
def test_unavailable_selection_records_with_topmost_or_monitor(tmp_path, unavailable, fallback):
    from legamer.capture.backend import ForegroundWindow

    ctrl,clock,win,monitor=setup(tmp_path)
    win.current=123
    ctrl.select_target(123)
    win.rows[123]=replace(win.rows[123],**unavailable)
    behind=ForegroundWindow(replace(win.rows[456],foreground=False),'Game B','topmost')
    win.topmost_window=lambda **kw:behind if fallback else None
    try:
        ctrl.start();frames(ctrl,clock)
        state=ctrl.snapshot()
        assert state['status']=='recording' and not state['error']
        assert state['tracking_pid']==(84 if fallback else None)
        assert ctrl.feedback_root.name==('game-b' if fallback else 'monitor_capture')
        assert ctrl.target==123 and ctrl.session.backend is monitor and monitor.captures==2
    finally:finish(ctrl)


def test_window_closed_before_picker_selection_starts_monitor(tmp_path):
    ctrl,clock,win,monitor=setup(tmp_path)
    win.rows[123]=replace(win.rows[123],valid=False)
    ctrl.select_target(123)
    try:
        ctrl.start();frames(ctrl,clock)
        assert ctrl.snapshot()['status']=='recording' and ctrl.target is None
        assert ctrl.session.backend is monitor and ctrl.feedback_root.name=='monitor_capture'
    finally:finish(ctrl)


def test_error_diagnostic_dedup_and_write_failure(tmp_path):
    ctrl,_,_,_=setup(tmp_path)
    state=dict(status='error',error='capture failed',target_kind='monitor',tracking_mode='active_window')
    ctrl.record_error_snapshot(state);ctrl.record_error_snapshot(state)
    path=tmp_path/'diagnostics/recorder_errors.jsonl'
    assert len(path.read_text().splitlines())==1
    ctrl.record_error_snapshot(dict(status='idle'));state['error']='second'
    ctrl.record_error_snapshot(state);assert len(path.read_text().splitlines())==2
    ctrl.output_dir=path;state['error']='unwritable';ctrl.record_error_snapshot(state)
    assert state['error']=='unwritable'


def test_process_audio_owns_only_its_committed_episodes(tmp_path,monkeypatch):
    import wave,threading
    from pathlib import Path
    from legamer.runtime.game_audio import ProcessGameAudio
    from legamer.ui.session import MonitorCaptureSession
    from test_step9g_voice_goals import FakeAudioSource
    games=[];sources=[];entered=threading.Event();release=threading.Event()
    class Capture:
        def __init__(self,**kw):self.path=kw['output_path']
        def start(self):pass
        def stop(self):
            with wave.open(self.path,'wb') as out:
                out.setnchannels(1);out.setsampwidth(2);out.setframerate(16000);out.writeframes(b'\1\0'*32000)
    def game(pid,root,now):
        audio=ProcessGameAudio(pid,root,now,capture_factory=Capture);games.append(audio);return audio
    def mic():
        source=FakeAudioSource();sources.append(source);return source
    original=MonitorCaptureSession._finalize_segment
    def delayed(self,segment):
        entered.set();assert release.wait(15);return original(self,segment)
    monkeypatch.setattr(MonitorCaptureSession,'_finalize_segment',delayed)
    ctrl,clock,win,monitor=setup(tmp_path,record_game_audio=True,game_audio_factory=game,
        record_audio=True,audio_source_factory=mic)
    win.current=123
    try:
        ctrl.start();frames(ctrl,clock);sidecar=ctrl.audio_sidecar
        first=ctrl.session.segment.episode_id
        win.current=456;ctrl.poll();clock.t+=400_000_000;ctrl.poll()
        assert entered.wait(1) and len(games)==2 and games[0].closed
        assert ctrl.audio_sidecar is sidecar and len(sources)==1
        assert ctrl._retired_game_audio==[games[0]]
        frames(ctrl,clock);second=ctrl.session.segment.episode_id
        assert first!=second and ctrl.session.backend is monitor
        release.set();finish(ctrl)
        dataset=tmp_path/'game-a'
        assert {p.stem for p in (dataset/'game_audio').glob('*.flac')}=={first,second}
        import pyarrow.parquet as pq
        for eid,game_audio in zip((first,second),games):
            audio_meta=json.loads((dataset/'game_audio'/f'{eid}.json').read_text())
            assert audio_meta['pid']==game_audio.pid
            marker=pq.read_table(dataset/'meta/episodes'/f'{eid}.parquet',columns=['capture_json'])
            capture=json.loads(marker['capture_json'][0].as_py())
            assert capture['window_tracking']['pid']==game_audio.pid
        assert not ctrl.audio_finalize_errors and not ctrl._retired_game_audio
        clocks=[json.loads(g.job_path.read_text()) if g.job_path.exists() else None for g in games]
        assert not any(clocks)  # successful export cleared the two own-source jobs
    finally:release.set();finish(ctrl)


def test_failed_video_keeps_process_audio_and_pending_clock(tmp_path):
    from types import SimpleNamespace
    ctrl,_,_,_=setup(tmp_path)
    class Audio:
        path=tmp_path/'raw.wav'
        def prepare_finalization(self,segments):self.spans=segments
        def finalize(self,segments):pytest.fail('uncommitted video must not export/unlink raw')
    audio=Audio();audio.path.write_bytes(b'raw')
    segment=SimpleNamespace(owner=SimpleNamespace(process_audio=audio),episode_id='pending',
        meta=SimpleNamespace(start_ns=1),frames=[dict(available_ns=9)])
    ctrl.session=SimpleNamespace(pending_seals=[(segment,None)],segment=None)
    ctrl._queue_audio_finalizer(audio,())
    assert audio.spans==(('pending',1,9),) and audio.path.read_bytes()==b'raw'
    assert ctrl.pending_audio_jobs==0 and 'video not committed' in ctrl.audio_finalize_errors[0]


@pytest.mark.parametrize('foreground',[None,800,801])
def test_tray_foreground_start_names_game_behind_without_binding_audio(tmp_path,foreground):
    ctrl,clock,win,monitor=setup(tmp_path,record_game_audio=True)
    seen=[]
    def behind(*,monitor_rect):seen.append(monitor_rect);return 'game-a.exe'
    win.foreground_process_name=behind;win.current=foreground
    ctrl.set_exe_aliases({'game-a':'뒤쪽 게임'})
    try:
        ctrl.start();frames(ctrl,clock)
        assert ctrl.feedback_root==tmp_path/'뒤쪽_게임'
        assert seen==[(-1280,-200,0,824)]
        assert ctrl.snapshot()['active_exe_key']=='game-a'
        assert ctrl.tracking_pid is None and ctrl.game_audio is None
        assert ctrl.session.backend is monitor and ctrl.snapshot()['status']=='recording'
    finally:finish(ctrl)

def test_tracking_notice_recovers_and_does_not_replace_audio_failure(tmp_path):
    ctrl,clock,win,monitor=setup(tmp_path)
    original=win.foreground_window
    def fail():raise OSError('metadata unavailable')
    win.foreground_window=fail;ctrl._update_monitor_tracking()
    assert ctrl.notice.startswith('창 추적 불가')
    win.foreground_window=original;ctrl._update_monitor_tracking()
    assert ctrl.notice==''
    ctrl.audio_finalize_notice='game audio export failed';ctrl.notice=ctrl.audio_finalize_notice
    win.foreground_window=fail;ctrl._update_monitor_tracking()
    assert ctrl.notice==ctrl.audio_finalize_notice

def test_slow_monitor_metadata_never_blocks_live_frames(tmp_path):
    import threading
    from legamer.ui.monitor_tracking import MonitorTrackingProbe
    ctrl,clock,win,monitor=setup(tmp_path)
    win.current=123
    ctrl.start()
    probe=MonitorTrackingProbe()
    ctrl.monitor_tracking_probe=probe
    original=win.foreground_window
    entered=threading.Event()
    release=threading.Event()
    def blocked():
        entered.set()
        assert release.wait(5)
        return original()
    win.foreground_window=blocked
    try:
        ctrl.poll()
        assert entered.wait(1)
        job=ctrl._monitor_tracking_job
        frames(ctrl,clock)
        assert monitor.captures==3
        assert ctrl._monitor_tracking_job is job
        assert not job[1].done()
        assert ctrl.tracking_pid==42
    finally:
        release.set()
        probe.close()
        finish(ctrl)
    assert not probe.worker.is_alive()


def test_async_tracking_does_not_apply_previous_session_lookup(tmp_path):
    from concurrent.futures import Future
    from types import SimpleNamespace
    import time
    ctrl,clock,win,_=setup(tmp_path)
    win.current=123
    ctrl.start()
    ready=Future()
    win.current=456
    ready.set_result((time.monotonic(),win.foreground_window(),False,'game-b'))
    ctrl._monitor_tracking_job=(('previous','monitor',None,None),ready)
    ctrl.monitor_tracking_probe=SimpleNamespace(submit=lambda _:Future())
    try:
        ctrl.poll()
        assert ctrl.tracking_pid==42
        assert ctrl._tracking_pending is None
        assert ctrl._monitor_tracking_job[0][0]==ctrl.session.session_id
    finally:
        finish(ctrl)


@pytest.mark.parametrize('captured_monitor_has_app',[False,True])
def test_foreground_on_other_monitor_cannot_name_recording(tmp_path,captured_monitor_has_app):
    from legamer.capture.backend import ForegroundWindow

    ctrl,clock,win,monitor=setup(tmp_path)
    win.rows[456]=replace(win.rows[456],origin_x=50)
    win.current=456
    ctrl.select_target(456)
    requested=[]
    def topmost(*,monitor_rect):
        requested.append(monitor_rect)
        row=win.rows[123] if captured_monitor_has_app else win.rows[456]
        return ForegroundWindow(replace(row,foreground=False),'Chrome' if captured_monitor_has_app else 'Other monitor','topmost')
    win.topmost_window=topmost
    try:
        ctrl.start();frames(ctrl,clock)
        state=ctrl.snapshot()
        assert requested and set(requested)=={(-1280,-200,0,824)}
        assert state['recording_monitor_area']==(-1280,-200,1280,1024)
        assert state['tracking_pid']==(42 if captured_monitor_has_app else None)
        assert state['active_game_name']==('game-a' if captured_monitor_has_app else 'monitor_capture')
        assert state['status']=='recording' and monitor.captures==2
    finally:
        finish(ctrl)
