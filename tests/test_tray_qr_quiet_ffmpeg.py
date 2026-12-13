"""Tray right-click QR (shown only while the phone remote runs and nothing records) and console-less ffmpeg calls. Offscreen."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import io,socket,subprocess
import pytest
from legamer.dataset import video

URL='http://192.168.0.12:18765/#t=tok-A_0123456789abcdefghijklmnopqrstuv'


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def menu_with(app):
    from legamer.ui.tray_menu import TrayMenu
    return TrayMenu({name:(lambda:None) for name in ('toggle','record','settings','folder','power','pick','monitor')})


def qr_shown(menu):return menu.items['qr'].isVisible() and menu.qr_separator.isVisible()


def test_menu_qr_follows_phone_remote_and_recording(app):
    menu=menu_with(app)
    assert not qr_shown(menu) and menu.actions()[-1] is menu.items['qr']   # bottom of the menu; phone remote off by default
    menu.set_phone_url(URL);assert qr_shown(menu) and menu.qr.text==URL and menu.qr.matrix
    assert menu.qr_caption.text()=='폰 리모컨 · 192.168.0.12:18765'
    menu.set_state(dict(active=True,status='recording'));assert not qr_shown(menu)
    menu.set_state(dict(active=True,status='paused_focus',emergency=True));assert not qr_shown(menu)
    menu.set_state(dict(active=False,status='idle'));assert qr_shown(menu)
    menu.set_phone_url('');assert not qr_shown(menu)


def free_port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]


def test_tray_menu_qr_tracks_the_running_server(app,tmp_path,monkeypatch):
    from legamer.ui.app import TrayApp
    from legamer.ui.prefs import RecordingPrefs
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    try:
        shell.prefs=RecordingPrefs(phone_remote_port=free_port());shell.prefs_path=tmp_path/'prefs.json';shell.phone_host='127.0.0.1';shell.action('save')
        assert not qr_shown(shell.menu)                      # phone remote off
        shell.demo=False;shell.set_phone_remote(True);port=shell.prefs.phone_remote_port
        assert qr_shown(shell.menu) and shell.menu.qr.text==shell.phone.url()==f'http://127.0.0.1:{port}/#t={shell.prefs.phone_remote_token}'
        shell.menu.aboutToShow.emit();assert qr_shown(shell.menu)
        shell.apply_state(dict(shell.state,status='recording',active=True));assert not qr_shown(shell.menu)
        shell.apply_state(dict(shell.state,status='idle',active=False));assert qr_shown(shell.menu)
        shell.set_phone_remote(False);assert not qr_shown(shell.menu)
    finally:shell.cleanup()


# ---- ffmpeg never opens a console window

NO_WINDOW=subprocess.CREATE_NO_WINDOW if os.name=='nt' else None


def no_console(kwargs):return kwargs.get('creationflags')==NO_WINDOW and kwargs.get('stdin')==subprocess.DEVNULL


@pytest.mark.skipif(os.name!='nt',reason='Windows console flag')
def test_ffmpeg_probe_encode_and_decode_pass_create_no_window(tmp_path,monkeypatch):
    calls=[]
    def run(args,**kwargs):
        calls.append(kwargs);option=args[-1]
        responses={
            '-version':b'ffmpeg version 7\n',
            '-encoders':b' V....D libx264    H.264\n',
            'full':b'-fps_mode set framerate mode\n',
        }
        out=responses.get(option,b'')
        return subprocess.CompletedProcess(args,0,out,b'')
    class Process:
        def __init__(self,args,**kwargs):calls.append(kwargs);self.stdout=io.BytesIO(b'');self.code=0
        def wait(self,timeout=None):return 0
        def poll(self):return 0
    monkeypatch.setattr(video.subprocess,'run',run);monkeypatch.setattr(video.subprocess,'Popen',Process)
    exe=tmp_path/'ffmpeg.exe';exe.write_bytes(b'')
    assert video.ffmpeg_path(str(exe))==str(exe.resolve())
    video.encode_video(tmp_path/'raw.rgb',tmp_path/'out.mp4',ffmpeg=str(exe))
    assert list(video.decode_frames(tmp_path/'out.mp4',ffmpeg=str(exe)))==[]
    assert len(calls)==5 and all(no_console(kwargs) for kwargs in calls)
