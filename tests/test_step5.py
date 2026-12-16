"""Step5 state, owned-discard, native stubs and offscreen-only UI checks."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import ctypes as C,sys,subprocess
from ctypes import wintypes as W
from pathlib import Path
from dataclasses import replace
import pytest
from legamer.ui.state import InputHudState,SubtitleState,SessionController,TrayStatus
from legamer.ui.session import UiCaptureSession
from legamer.ui.native import OverlayProtection,GlobalHotkeys,ReadOnlyInputPreview
from legamer.core.schema import TextEvent
from legamer.dataset import list_episodes,ReplayEnv
from test_step3 import FakeClock,FakeBackend


def event(n,status,text,available=10):
    return TextEvent(str(n),'ep','utt',n,'live_stt',status,text,0,available,available,
        supersedes_text_event_id=str(n-1) if n>1 else None)


def test_keys_motion_and_subtitle_revisions():
    keys=InputHudState();keys.press('W');keys.press('LMB');keys.release('W')
    assert keys.pressed=={'LMB'}
    keys.motion(10,-10,100);assert keys.current_vector(100)==(7,-7)
    assert keys.current_vector(250_000_100)==(0,0)
    keys.clear();assert not keys.pressed
    sub=SubtitleState();sub.set_active(True)
    sub.feed(event(1,'partial','hello'),10);assert sub.visible and sub.text=='hello'
    sub.feed(event(2,'final','hello world',20),10);assert sub.status=='partial'
    sub.refresh(20);assert sub.status=='final' and sub.text=='hello world'
    sub.feed(event(3,'corrected','Hello!',30),30);assert sub.text=='Hello!'
    sub.feed(event(4,'retracted','',40),40);assert not sub.visible
    sub.clear();assert not sub.rows and sub.episode_id is None


def test_cancel_preserves_committed_and_focus_pending(tmp_path):
    c=FakeClock();b=FakeBackend(c)
    s=UiCaptureSession(tmp_path,123,backend=b,clock=c,segment_max_frames=2)
    try:
        assert s.poll();c.t+=50_000_000;assert s.poll();c.t+=50_000_000;assert s.poll()
        s.drain_seals(wait=True)  # explicit completion barrier; capture no longer seals synchronously
        committed=list_episodes(tmp_path);assert len(committed)==1
        pending=s.segment.stage;b.state=replace(b.state,foreground=False)
        assert not s.poll() and pending.exists() and len(list_episodes(tmp_path))==1
        discarded=s.cancel_current_segment();assert discarded and not pending.exists()
        assert list_episodes(tmp_path)==committed
        assert ReplayEnv(tmp_path,committed[0]).validate()['frame_count']==2
    finally:s.close()
    assert (tmp_path/'.writer.lock').exists() == (os.name != 'nt')


def test_discard_refuses_unexpected_file(tmp_path):
    c=FakeClock();b=FakeBackend(c);s=UiCaptureSession(tmp_path,123,backend=b,clock=c)
    try:
        s.poll();sentinel=s.segment.stage/'keep.txt';sentinel.write_text('preserve')
        with pytest.raises(ValueError,match='unexpected'):s.cancel_current_segment()
        assert sentinel.read_text()=='preserve' and s.segment.rgb.exists()
    finally:s.close()


def test_session_controller_pause_resume_save_and_cancel(tmp_path):
    c=FakeClock();b=FakeBackend(c)
    ctrl=SessionController(tmp_path,backend=b,clock_factory=lambda:c)
    assert ctrl.status==TrayStatus.IDLE
    ctrl.select_target(123);ctrl.start();ctrl.poll();assert ctrl.status==TrayStatus.RECORDING
    b.state=replace(b.state,foreground=False);ctrl.poll();assert ctrl.status==TrayStatus.PAUSED_FOCUS
    ctrl.stop();assert ctrl.status==TrayStatus.IDLE and len(list_episodes(tmp_path))==1
    b.state=replace(b.state,foreground=True);c.t+=50_000_000;ctrl.start();ctrl.poll()
    ctrl.request_emergency();ctrl.poll();assert ctrl.snapshot()['emergency'] and ctrl.status==TrayStatus.PAUSED_FOCUS
    ctrl.cancel();assert not ctrl.snapshot()['active'] and len(list_episodes(tmp_path))==1


class NativeStub:
    def __init__(self,affinity_ok=True,readback=0x11):self.style=0;self.affinity_ok=affinity_ok;self.readback=readback;self.removed=[]
    def GetWindowThreadProcessId(self,hwnd,out):C.cast(out,C.POINTER(W.DWORD))[0]=os.getpid();return 1
    def get_style(self,*args):return self.style
    def set_style(self,hwnd,index,value):self.style=value;return 1
    def SetWindowPos(self,hwnd,after,x,y,width,height,flags):
        assert after==-1 and flags==0x13
        self.style|=8;return True
    def SetWindowDisplayAffinity(self,hwnd,value):assert value==0x11;return self.affinity_ok
    def GetWindowDisplayAffinity(self,hwnd,out):C.cast(out,C.POINTER(W.DWORD))[0]=self.readback;return True
    def RegisterHotKey(self,hwnd,key,mods,vk):return key!=2
    def UnregisterHotKey(self,hwnd,key):self.removed.append(key);return True
    def MapVirtualKeyW(self,scan,mode):return scan+256
    def GetAsyncKeyState(self,vk):return 0x8000 if vk==1 else 0


@pytest.mark.parametrize('ok,readback,expected',[(True,0x11,True),(False,0x11,False),(True,1,False)])
def test_capture_affinity_stub(ok,readback,expected):
    stub=NativeStub(ok,readback);assert OverlayProtection(stub).apply(100).ok==expected
    assert stub.style&0x08000020==0x08000020


def test_hotkey_owned_cleanup_and_focus_preview():
    stub=NativeStub();hotkeys=GlobalHotkeys(100,stub);assert not hotkeys.register()
    assert hotkeys.errors==[2];hotkeys.close();assert stub.removed==[1,3,4]
    c=FakeClock();b=FakeBackend(c);preview=ReadOnlyInputPreview(b,stub)
    assert preview.poll(123,42)['pressed']=={'LMB'}
    b.state=replace(b.state,foreground=False);assert not preview.poll(123,42)['pressed']


def test_preview_polls_hud_only_keys():
    class Held(NativeStub):
        def GetAsyncKeyState(self,vk):return 0x8000 if vk in (0x14,0x05,0x06,0x74) else 0
    c=FakeClock();b=FakeBackend(c)
    assert ReadOnlyInputPreview(b,Held()).poll(123,42)['pressed']=={'CapsLock','X1','X2','F5'}


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    application=QApplication.instance() or QApplication([])
    yield application


def test_offscreen_tray_icon_hud_and_no_menu_at_startup(app,tmp_path):
    from PySide6.QtCore import Qt
    from PySide6.QtWidgets import QApplication,QMenu
    from legamer.ui.icons import tray_icon
    from legamer.ui.hud import SubtitleOverlay
    from legamer.ui.input_hud import InputOverlay
    from legamer.ui.app import TrayApp
    for status in ('idle','recording','paused_focus','executing','error'):
        image=tray_icon(status).pixmap(32,32).toImage();assert any(image.pixelColor(x,y).alpha() for x in range(32) for y in range(32))
    for hud in (SubtitleOverlay(),InputOverlay()):
        flags=hud.windowFlags()
        for flag in (Qt.WindowTransparentForInput,Qt.FramelessWindowHint,Qt.WindowStaysOnTopHint,Qt.WindowDoesNotAcceptFocus):assert flags&flag
        assert hud.show_protected() and not hud.capture_excluded
        hud.hide();hud.timer.stop()
    shell=TrayApp(tmp_path/'not-created',demo=True)
    try:
        QApplication.processEvents()
        assert not shell.menu.isVisible() and not any(isinstance(w,QMenu) and w.isVisible() for w in QApplication.topLevelWidgets())
        assert shell.tray.contextMenu() is shell.menu
        from PySide6.QtGui import QFontDatabase
        assert QFontDatabase.families(), 'preview must have text fonts'
        shell.export_preview(tmp_path/'preview.png');assert (tmp_path/'preview.png').stat().st_size>1000
        assert not (tmp_path/'not-created').exists()
        shell.action('save');assert shell.state['status']=='idle'
        assert not shell.subtitle_hud.isVisible() and not shell.input_hud.isVisible()
    finally:shell.demo_timer.stop();shell.cleanup()


def alpha_pixels(widget):
    from legamer.ui.preview import widget_image
    image=widget_image(widget);return sum(image.pixelColor(x,y).alpha()>0 for x in range(0,image.width(),2) for y in range(0,image.height(),2))


def test_subtitle_overlay_paints_nothing_when_empty_and_softer_partial(app):
    from legamer.ui.hud import SubtitleOverlay
    sub=SubtitleState();widget=SubtitleOverlay(sub)
    try:
        assert alpha_pixels(widget)==0
        sub.set_active(True);sub.feed(event(1,'partial','다리 건너서'),10);partial=max_alpha(widget)
        sub.feed(event(2,'final','다리 건너서',20),20);final=max_alpha(widget)
        assert alpha_pixels(widget)>0 and partial<final
        sub.feed(event(3,'retracted','',30),30);assert alpha_pixels(widget)==0
    finally:widget.timer.stop();widget.close()


def max_alpha(widget):
    from legamer.ui.preview import widget_image
    image=widget_image(widget);return max(image.pixelColor(x,y).alpha() for x in range(0,image.width(),2) for y in range(0,image.height(),2))


def test_recording_prefs_choose_and_json_round_trip(tmp_path):
    from legamer.ui.prefs import RecordingPrefs,SystemAudioMode,MicMode,WebcamMode,FIELDS,MODES,MODE_TITLES
    prefs=RecordingPrefs()
    assert (prefs.system_audio,prefs.mic,prefs.webcam)==(SystemAudioMode.OFF,MicMode.OFF,WebcamMode.OFF)
    assert set(MODES)==set(MODE_TITLES)==set(FIELDS) and all(set(MODES[f])=={m.value for m in k} for f,k in FIELDS.items())
    assert prefs.choose('system_audio','on')==SystemAudioMode.ON and prefs.system_audio==SystemAudioMode.ON
    with pytest.raises(KeyError):prefs.choose('keyboard','on')
    with pytest.raises(ValueError):prefs.choose('mic','everything')
    prefs=RecordingPrefs();path=tmp_path/'cfg'/'recording_prefs.json';assert RecordingPrefs.load(path)==RecordingPrefs()
    prefs.choose('mic','text_only');prefs.choose('webcam','face_rig_only');prefs.save(path)
    assert RecordingPrefs.load(path)==RecordingPrefs(SystemAudioMode.OFF,MicMode.TEXT_ONLY,WebcamMode.FACE_RIG_ONLY)
    assert '"mic": "text_only"' in path.read_text(encoding='utf-8') and not list(path.parent.glob('*.tmp'))
    path.write_text('{"version": 1, "mic": "everything"}',encoding='utf-8')
    with pytest.raises(ValueError):RecordingPrefs.load(path)
    path.write_text('{"version": 99}',encoding='utf-8')
    with pytest.raises(ValueError,match='version'):RecordingPrefs.load(path)


def test_core_import_boundary_and_demo_cli(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.core.schema,legamer.dataset,legamer.capture.session,legamer.exec,legamer.ui.state;assert 'torch' not in sys.modules;assert not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)"
    r=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    for folder in ('core','dataset','capture','exec'):
        for p in (repo/'src/legamer'/folder).rglob('*.py'):
            source = p.read_text(encoding='utf-8')
            assert 'import torch' not in source and 'PySide6' not in source
    output=tmp_path/'demo.png'
    r=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/legamer_tray.py'),'--demo-hud','--export-preview',str(output),'--quit-after','.3'],capture_output=True,text=True,timeout=20)
    assert r.returncode==0,r.stderr
    assert output.stat().st_size>1000

@pytest.mark.parametrize('module_name,kind',[('hud','SubtitleOverlay'),('input_hud','InputOverlay')])
def test_hud_protection_failure_hides(app,monkeypatch,module_name,kind):
    import importlib
    from legamer.ui import hud
    from legamer.ui.native import ProtectionResult
    class Denied:
        def apply(self,hwnd):return ProtectionResult(False,'test refusal')
    # ProtectedOverlay.show_protected (hud.py) reads native_allowed for both overlays.
    monkeypatch.delenv('QT_QPA_PLATFORM');monkeypatch.setattr(hud,'native_allowed',lambda:True)
    module=importlib.import_module(f'legamer.ui.{module_name}')
    widget=getattr(module,kind)(protection=Denied());failures=[];widget.protection_failed.connect(failures.append)
    try:
        assert not widget.show_protected() and not widget.isVisible() and not widget.capture_excluded
        assert failures==['test refusal']
    finally:widget.timer.stop();widget.close()


def test_selected_pid_replacement_is_rejected(tmp_path):
    c=FakeClock();b=FakeBackend(c);ctrl=SessionController(tmp_path,backend=b,clock_factory=lambda:c)
    ctrl.select_target(123);b.state=replace(b.state,pid=99)
    with pytest.raises(ValueError,match='replaced'):ctrl.start()
    assert ctrl.session is None and not (tmp_path/'.writer.lock').exists()


def test_native_wrapper_ctypes_signatures(monkeypatch):
    import legamer.ui.native as module
    class Function:
        def __call__(self,*args):return 1
    class Library:
        def __init__(self):self.functions={}
        def __getattr__(self,key):return self.functions.setdefault(key,Function())
    library=Library();monkeypatch.setattr(module,'native_allowed',lambda:True)
    monkeypatch.setattr(C,'WinDLL',lambda *args,**kwargs:library)
    api=module.NativeUiApi()
    assert api.SetWindowDisplayAffinity.argtypes==[W.HWND,W.DWORD]
    assert api.GetWindowDisplayAffinity.argtypes==[W.HWND,C.POINTER(W.DWORD)]
    assert api.get_style.restype is C.c_ssize_t and api.set_style.argtypes[-1] is C.c_ssize_t
