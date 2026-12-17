"""ALIGN2 exact raw timing, physical units, writer ownership and UI privacy."""
import os
import ctypes as C
from dataclasses import replace
import json,threading,wave
import numpy as np
import pytest
from legamer.core.vision_geometry import LetterboxTransform
from legamer.core.window_labels import compile_window_labels,label_coverage
from legamer.core.action import MotionSpec
from legamer.core.action_registry import PHYSICAL_CHANNELS
from legamer.capture.raw_input import RawInputObserver,RawHeader,RawMouse,RawKeyboard
from legamer.capture.modern import BlackFrameDetector,ModernCaptureBackend
from test_step3 import FakeClock,FakeBackend
from test_step6a_input_labels import raw,snapshot,frames

def test_label_writers_keep_frame_order_for_ties_and_delayed_frames():
    from types import SimpleNamespace
    from legamer.capture.session import WindowSegment
    from legamer.dataset.recorder import EpisodeRecorder

    frame_rows = [dict(episode_id='ep', frame_id=str(i), available_ns=ms*1_000_000)
                  for i, ms in enumerate((50, 150, 50, 100, 100, 250))]
    expected = [None, '2', '4', '4', '4', '5']
    stub = SimpleNamespace(frames=frame_rows, raw=[], episode_id='ep', motion=MotionSpec(), label_mask=(False,)*112,
                           meta=SimpleNamespace(start_ns=0), owner=SimpleNamespace(input_enabled=False,motion=MotionSpec()))
    for rows in (WindowSegment._signals(stub), EpisodeRecorder._signals(stub),
                 compile_window_labels([], frame_rows, start_ns=0, input_enabled=False)):
        assert [row['frame_id'] for row in rows] == expected
        assert [row['decision_ns'] for row in rows] == [i*50_000_000 for i in range(6)]


def test_repeat_keeps_raw_but_recovers_held_w_label():
    state=snapshot();state['held']=list(state['held']);state['held'][25]=True
    events=[raw(0,0,'input_state',value=state),raw(1,55,'down','W'),raw(2,60,'down','W')]
    before=tuple(events);rows=compile_window_labels(events,frames(),start_ns=0,input_enabled=True)
    assert rows[1]['loss_mask'] and tuple(events)==before
    assert json.loads(rows[1]['action_json'])['step']['commands'][25]==0
    assert len(json.loads(rows[1]['ordered_subtick_json']))==2
    stats=label_coverage(rows);assert stats['retained']>0 and stats['drop_reasons']['partial_tick']==1

def test_interleaved_subticks_remain_ordered_and_not_false_drag_labels():
    events=[raw(0,0,'input_state',value=snapshot()),raw(1,55,'move',value=(20,0)),raw(2,59,'down','LMB'),raw(3,62,'move',value=(3,1))]
    row=compile_window_labels(events,frames(),start_ns=0,input_enabled=True)[1]
    assert not row['loss_mask'] and row['unsupported_reason']=='interleaved_motion'
    ordered=json.loads(row['ordered_subtick_json'])
    assert [x['kind'] for x in ordered]==['move','down','move']
    assert [x['offset_ns'] for x in ordered]==[5_000_000,9_000_000,12_000_000]

def test_full_screen_ui_motion_preserves_units_and_raw_profile_requires_provenance():
    from legamer.core.schema import RawInputEvent
    state=dict(held=[False]*112,supported=[True]*112,epoch=1,control_source='demo',action_format='action-v2')
    events=[raw(0,0,'input_state',value=state),raw(1,55,'move',value=(1900.,-700.))]
    motion=MotionSpec(axis_range=(8192.,8192.));row=compile_window_labels(events,frames(),start_ns=0,input_enabled=True,action_format='action-v2',motion=motion)[1]
    assert row['loss_mask'] and '1900' in row['action_json']
    game=MotionSpec('GAME_RAW_COUNTS','raw_count',(8192.,8192.),'raw-counts:identity-v1')
    with pytest.raises(ValueError,match='genuine Raw'):compile_window_labels(events,frames(),start_ns=0,input_enabled=True,action_format='action-v2',motion=game)
    state=dict(state,motion_source='raw_input');events[0]=raw(0,0,'input_state',value=state)
    assert compile_window_labels(events,frames(),start_ns=0,input_enabled=True,action_format='action-v2',motion=game)[1]['loss_mask']

def test_geometry_matches_hnet_recipe_without_importing_torch():
    transform=LetterboxTransform.from_source((1080,1920))
    assert transform.resized_hw==(432,768) and transform.pad_ltrb==(0,8,0,8)
    for point in ((0.,0.),(1900.,700.),(1920.,1080.)):
        assert transform.canvas_to_source(*transform.source_to_canvas(*point))==pytest.approx(point)
    image=transform.apply(np.full((3,1080,1920),140,np.uint8))
    assert image.shape==(3,448,768) and not image[:,:8].any() and (image[:,8:440]==140).all()
    from legamer.core.frame_stack import resize_frame
    assert np.array_equal(image,resize_frame(np.full((3,1080,1920),140,np.uint8),(448,768)))

def test_black_detector_rejects_fades_and_recovers_and_target_fov_is_fixed(monkeypatch):
    detector=BlackFrameDetector(consecutive=3);black=np.zeros((3,24,32),np.uint8)
    assert not detector.observe(black) and not detector.observe(black) and detector.observe(black)
    assert not detector.observe(black+30)
    clock=FakeClock();meta=FakeBackend(clock)
    class Source:
        def __init__(self,state,**kwargs):self.closed=False
        def grab(self,state):return np.full((3,state.height,state.width),88,np.uint8)
        def close(self):self.closed=True
    build=LetterboxTransform.from_source
    requested=[]
    def record_transform(source_hw):
        requested.append(source_hw)
        return build(source_hw)
    monkeypatch.setattr(LetterboxTransform,'from_source',record_transform)
    backend=ModernCaptureBackend(meta,source_factory=Source)
    original=build((240,320))
    image=backend.capture_client(meta.state);assert image.shape==(3,448,768) and backend.backend_name=='wgc'
    assert np.array_equal(image,original.apply(np.full((3,240,320),88,np.uint8)))
    assert backend.geometry_metadata==dict(original.metadata(),source_update_age_ms=None)
    assert np.array_equal(backend.capture_client(meta.state),image)
    assert requested==[(240,320)]
    old=backend.source;meta.state=replace(meta.state,width=640);backend.capture_client(meta.state)
    assert old.closed and backend.geometry_metadata['source_hw']==(240,640)
    assert requested==[(240,320),(240,640)]
    backend.close()
    class FailedNative:
        def __init__(self,*a,**kw):raise Exception('native GraphicsCaptureItem failure')
    meta.capture_client=lambda state:np.full((3,448,768),88,np.uint8)
    fallback=ModernCaptureBackend(meta,source_factory=FailedNative)
    assert fallback.capture_client(meta.state).shape==(3,448,768)
    assert fallback.backend_name=='gdi' and 'GraphicsCaptureItem' in fallback.fallback_reason
    assert fallback.geometry_metadata==build((240,640)).metadata()
    assert requested==[(240,320),(240,640),(240,640)]

def packet(kind,value):
    payload=bytes(value);header=RawHeader(kind,C.sizeof(RawHeader)+len(payload),None,0)
    return bytes(header)+payload

def test_raw_counts_hidden_cursor_and_extended_key_xbuttons_horizontal_wheel():
    c=FakeClock();b=FakeBackend(c);b.state=replace(b.state,cursor_visible=False)
    observer=RawInputObserver(123,b,c,enabled=True,action_format='action-v2',motion_profile='GAME_RAW_COUNTS')
    observer.state_reader=lambda:([False]*112,[True]*112)
    observer.poll(b.state,c)
    mouse=RawMouse();mouse.dx=120;mouse.dy=-4;mouse.button.flags=64
    observer.handle_raw(packet(0,mouse))
    key=RawKeyboard(0x57,0,0,0x7a,0x100,0);observer.handle_raw(packet(1,key))
    mouse=RawMouse();mouse.button.flags=0x800;mouse.button.data=120;observer.handle_raw(packet(0,mouse))
    events=observer.poll(b.state,c)
    assert [(e.kind,e.channel,e.value) for e in events[:3]]==[('move','',(120,-4)),('down','X1',None),('down','F11',None)]
    assert any(e.kind=='unsupported' and e.value=={'reason':'horizontal_wheel','detents':1.} for e in events)
    with pytest.raises(ValueError):observer.handle_raw(b'bad')
    observer.close()

def test_async_seal_does_not_block_next_capture_and_bounds_spools(tmp_path):
    from legamer.capture.session import CaptureSession,WindowSegment
    gate=threading.Event();entered=threading.Event()
    class Slow(WindowSegment):
        def finalize(self):entered.set();assert gate.wait(5);return super().finalize()
    c=FakeClock();b=FakeBackend(c)
    session=CaptureSession(tmp_path,123,backend=b,clock=c,async_seal=True,max_pending_seals=1,segment_max_frames=1)
    session.segment_class=Slow
    try:
        assert session.poll();assert entered.wait(1)
        c.t+=50_000_000;assert session.poll();assert not gate.is_set()
        c.t+=50_000_000;assert not session.poll();assert b.captures==2 and session.drop_count==1
        assert session.discontinuity=='seal_backpressure' and len(session.pending_seals)==1
    finally:gate.set();session.close()
    from legamer.dataset import list_episodes
    assert len(list_episodes(tmp_path))==2
    assert (tmp_path/'.writer.lock').exists() == (os.name != 'nt')

@pytest.mark.parametrize('corrupt', [False, True])
def test_async_seal_releases_queued_input_objects_and_checks_spool(tmp_path, corrupt):
    import weakref
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.capture.session import CaptureSession, WindowSegment
    from legamer.dataset.replay import ReplayEnv, list_episodes

    entered = threading.Event()
    gate = threading.Event()
    refs = []

    class Segment(WindowSegment):
        def append(self, *args, **kwargs):
            super().append(*args, **kwargs)
            refs.extend(weakref.ref(row) for row in self.raw[len(refs):])

        def finalize(self):
            entered.set()
            assert gate.wait(5)
            return super().finalize()

    clock = FakeClock()
    backend = FakeBackend(clock)
    observer = BufferedInputObserver(123, backend, clock, state_reader=lambda: ([False]*112, [True]*112))
    session = CaptureSession(tmp_path, 123, backend=backend, clock=clock, observer=observer,
                             segment_max_frames=2, async_seal=True)
    session.segment_class = Segment
    try:
        assert session.poll()
        clock.t += 20_000_000
        observer.emit('move', value=(1, 0))
        clock.t += 30_000_000
        assert session.poll()
        assert entered.wait(2)
        segment, _ = session.pending_seals[0]
        assert len(segment.raw) == len(refs) == 2
        assert all(ref() is None for ref in refs)
        spool = segment.stage/'raw/events'/f'{segment.episode_id}.jsonl'
        if corrupt:
            original = spool.read_bytes()
            changed = original.replace(b'[1, 0]', b'[2, 0]')
            assert original != changed and len(original) == len(changed)
            spool.write_bytes(changed)
    finally:
        gate.set()
        if corrupt:
            with pytest.raises((ValueError, RuntimeError), match='checksum|segment writer'):
                session.close()
        else:
            session.close()
    if corrupt:
        assert spool.exists()
        assert not list_episodes(tmp_path)
    else:
        eid, = list_episodes(tmp_path)
        replay = ReplayEnv(tmp_path, eid)
        assert [event.kind for event in replay.raw] == ['input_state', 'move']
        assert replay.raw[1].value == [1, 0]


def test_native_packets_support112_relative_and_stop_chord_without_dispatch():
    from legamer.exec.driver import Win32SendInputDriver
    from legamer.core.native_channels import PHYSICAL_SCAN_CODES,PHYSICAL_CAPABILITIES
    driver=object.__new__(Win32SendInputDriver);driver.action_format='action-v2';driver.scan_codes=PHYSICAL_SCAN_CODES;driver.mouse_channels=('LMB','RMB','MMB','X1','X2')
    assert all(PHYSICAL_CAPABILITIES)
    assert driver._physical_packet('X2',False).mi.mouseData==2 and driver._physical_packet('X2',True).mi.dwFlags==0x100
    assert driver._physical_packet('Esc',False).ki.wScan==1
    assert driver._physical_packet('NumpadEnter',False).ki.dwFlags&1
    assert driver._physical_packet('Pause',False).ki.wVk==0x13
    packets=[];driver._send=lambda packet,*a,**kw:packets.append(packet)
    driver.move_relative(17,-9)
    assert packets[0].mi.dx==17 and packets[0].mi.dy==-9 and packets[0].mi.dwFlags==1
    class Keys:
        held={0x1b}
        def MapVirtualKeyW(self,*args):return 0
        def GetAsyncKeyState(self,vk):return 0x8000 if vk in self.held else 0
    driver.api=Keys();driver.backend=FakeBackend(FakeClock());driver.hwnd=123;driver.channels=PHYSICAL_CHANNELS
    assert not driver.physical_snapshot()['escape']  # compatibility field now means host STOP
    driver.api.held={0x11,0x12,0x13}
    assert driver.physical_snapshot()['escape'] and driver.physical_snapshot()['stop_binding']=='Ctrl+Alt+Pause'
    driver.api.held={0x11,0x12,0x03}
    assert driver.physical_snapshot()['escape'] and 'Pause' in driver.physical_snapshot()['held']
    driver.api.held={5,6,0x13,0x15,0x19}
    assert {'X1','X2','Pause','Hangul','Hanja'}<=driver.physical_snapshot()['held']

def test_mic_meter_warns_silence_and_game_audio_keeps_separate_raw(tmp_path):
    import time
    from legamer.runtime.voice_capture import RecordingAudioSidecar
    class Mic:
        device_name='Fixture microphone'
        def start(self):pass
        def stop(self):pass
        def read_pcm16(self):return np.zeros(1600,dtype='<i2').tobytes()
    mic=RecordingAudioSidecar(Mic(),spool_dir=tmp_path/'mic',background=False);mic.pump();mic.last_loud_ns=time.monotonic_ns()-4_000_000_000
    assert mic.meter()['too_quiet'] and mic.meter()['device']=='Fixture microphone';mic.discard()
    from legamer.runtime.game_audio import ProcessGameAudio
    class Process:
        def __init__(self,**kw):self.kw=kw;assert kw['mode']==0
        def start(self):pass
        def stop(self):
            with wave.open(self.kw['output_path'],'wb') as f:f.setnchannels(2);f.setsampwidth(2);f.setframerate(48000);f.writeframes(b'\1\0'*9600)
    game=ProcessGameAudio(42,tmp_path,lambda:0,capture_factory=Process)
    marker=tmp_path/'meta/episodes/e.parquet';marker.parent.mkdir(parents=True);marker.touch()
    game.finish([('e',0,50_000_000)])
    assert not game.path.exists() and (tmp_path/'game_audio/e.flac').is_file() and not (tmp_path/'audio/e.flac').exists()

def test_recorder_hides_action_hud_and_shows_only_enabled_mic(tmp_path,monkeypatch):
    from PySide6.QtWidgets import QApplication
    from legamer.ui.app import TrayApp
    app=QApplication.instance() or QApplication([])
    monkeypatch.setattr(QApplication,'beep',lambda:None)
    shell=TrayApp(tmp_path,demo=True,capture_input=False)
    try:
        shell.apply_state(dict(shell.state,status='recording',active=True,input_recording=False,audio_recording=True,
                               mic_meter=dict(device='Fixture mic',rms_db=-20,too_quiet=False)))
        assert not shell.input_hud.isVisible() and shell.mic_hud.isVisible()
        shell.apply_state(dict(shell.state,audio_recording=False))
        assert not shell.mic_hud.isVisible() and not shell.input_hud.isVisible()
        shell.apply_state(dict(shell.state,mic_error='device failed',mic_meter=dict(error='device failed',rms_db=-120,too_quiet=True)))
        assert shell.mic_hud.isVisible()
        shell.apply_state(dict(shell.state,black_frame_active=True));assert shell.black_warned
        shell.apply_state(dict(shell.state,black_frame_active=False));shell.border_tick();assert not shell.black_warned and not shell.border.warning
    finally:shell.cleanup()

def test_border_native_flags_and_exclusion_readback():
    from test_step5 import NativeStub
    from legamer.ui.native import OverlayProtection,WS_EX_LAYERED,WS_EX_TOPMOST,WS_EX_TRANSPARENT,WS_EX_NOACTIVATE
    api=NativeStub();assert OverlayProtection(api).apply(100).ok
    required=WS_EX_LAYERED|WS_EX_TOPMOST|WS_EX_TRANSPARENT|WS_EX_NOACTIVATE
    assert api.get_style(100,-20)&required==required

def test_dxgi_static_surface_is_retained_without_demotion_and_missing_monitor_fails():
    import time
    from legamer.capture.modern import NativeFrames
    from legamer.capture.monitor import MonitorInfo
    class Metadata(FakeBackend):
        def monitors(self):return [MonitorInfo(123,10,20,330,260)]
    class NoChange:
        def acquire_frame(self,**kwargs):return None
    class Static(NativeFrames):
        def __init__(self,state,**kw):
            assert kw['monitor_index']==1
            self.target_kind='monitor';self.latest=np.full((240,320,3),88,np.uint8);self.at=time.monotonic()-100
            self.capture=NoChange();self.closed=False;self.control=None
            self.lock=threading.Lock();self.ready=threading.Event()
    meta=Metadata(FakeClock());backend=ModernCaptureBackend(meta,target_kind='monitor',source_factory=Static)
    for _ in range(3):assert backend.capture_client(meta.state).shape==(3,448,768)
    assert backend.backend_name=='dxgi' and not backend.fallback_reason and backend.geometry_metadata['source_update_age_ms']>250
    backend.close();meta.monitors=lambda:[]
    with pytest.raises(OSError,match='no primary'):backend.capture_client(meta.state)

def test_owned_cleanup_survives_focus_geometry_loss_and_preserves_foreign_holds():
    from test_step4 import Backend,StubAPI
    from legamer.exec.driver import Win32SendInputDriver
    from legamer.core.codec import ActionConflict
    backend=Backend();api=StubAPI();driver=Win32SendInputDriver(hwnd=123,pid=42,geometry=backend.state.geometry,backend=backend,armed=True,api=api,action_format='action-v2')
    driver.key_down('A');driver.key_down('B');driver.foreign.add('B')
    backend.state=replace(backend.state,foreground=False,width=900)
    result=driver.release_channels(('A','B'),foreign=('B',))
    assert not result.pending and not result.errors and result.transferred==('B',)
    assert [r['channel'] for r in result.calls]==['A'] and len(api.packets)==3
    with pytest.raises(ActionConflict):driver.key_down('C')

def test_native_takeover_monitor_handles_tagged_esc_cancel_and_raw_mouse():
    from types import SimpleNamespace
    from legamer.exec.monitor import Win32TakeoverMonitor,KBDLLHOOKSTRUCT,MSLLHOOKSTRUCT
    from legamer.exec.driver import TAG
    class Controller:
        driver=SimpleNamespace(kind='win32',action_format='action-v2')
        stop_event=threading.Event()
        def __init__(self):self.events=[];self.stops=[]
        def notify_user_input(self,**kw):self.events.append(kw)
        def request_stop(self,reason):self.stops.append(reason)
    class Keys:
        def GetAsyncKeyState(self,vk):return 0x8000 if vk in (0x11,0x12) else 0
    ctl=Controller();monitor=Win32TakeoverMonitor(ctl,armed=True,api=Keys())
    monitor.handle_keyboard(0x100,KBDLLHOOKSTRUCT(0x1b,1,0x10,0,TAG))
    assert not ctl.events and not ctl.stops
    monitor.handle_keyboard(0x100,KBDLLHOOKSTRUCT(0x03,0x45,0,0,0));assert ctl.stops==['stopped']
    monitor.handle_keyboard(0x100,KBDLLHOOKSTRUCT(0x15,0xf2,0,0,0));assert ctl.events[-1]['channel']=='Hangul'
    mouse=MSLLHOOKSTRUCT();mouse.mouseData=1<<16;monitor.handle_mouse(0x20b,mouse)
    assert ctl.events[-1]['channel']=='X1'
    monitor.handle_mouse(0x200,mouse);assert ctl.events[-1]=={}

def test_audio_start_failures_are_visible_without_aborting_video(tmp_path):
    from legamer.ui.state import SessionController
    class NativeAudioError(Exception):pass
    def bad_game(*args,**kwargs):raise NativeAudioError('process disappeared')
    def bad_mic():raise OSError('wrong microphone')
    c=FakeClock();b=FakeBackend(c)
    ctrl=SessionController(tmp_path,backend=b,clock_factory=lambda:c,record_audio=True,audio_source_factory=bad_mic,record_game_audio=True,game_audio_factory=bad_game)
    ctrl.select_target(123);ctrl.start()
    try:
        state=ctrl.snapshot();assert state['active'] and not state['game_audio_recording'] and 'process disappeared' in state['notice']
        assert state['mic_error']=='wrong microphone' and state['mic_meter']['error']=='wrong microphone'
    finally:ctrl.stop()

def test_tray_stop_reaches_attached_pipeline_without_blocking():
    from legamer.runtime.async_pipeline import AsyncPipeline
    from legamer.ui.state import SessionController
    pipeline=object.__new__(AsyncPipeline);pipeline.stop_event=threading.Event()
    ctrl=SessionController('unused',executor=pipeline)
    ctrl.request_emergency();assert pipeline.stop_event.is_set() and ctrl.emergency.is_set()
