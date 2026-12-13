"""Record start/stop chimes: valid in-memory WAVs, rising vs falling, silent guards, and never inside the mic recording."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import io,struct,wave
import pytest
from legamer.ui import sound_cues
from legamer.ui.prefs import RecordingPrefs


def pcm(name):
    with wave.open(io.BytesIO(sound_cues.cue_wav(name)),'rb') as wav:
        assert (wav.getnchannels(),wav.getsampwidth(),wav.getcomptype())==(1,2,'NONE')
        frames=wav.readframes(wav.getnframes());return wav.getframerate(),struct.unpack(f'<{len(frames)//2}h',frames)


def pitch(samples,rate):
    """Fundamental from zero crossings (the octave overtone adds none)."""
    crossings=sum((a<0)!=(b<0) for a,b in zip(samples,samples[1:]))
    return crossings/2/(len(samples)/rate)


def halves(name):
    rate,samples=pcm(name);half=len(samples)//2
    return rate,samples,pitch(samples[:half],rate),pitch(samples[half:],rate)


def test_start_rises_stop_falls_and_both_are_short_clear_pcm():
    rate,start,s1,s2=halves('start');_,stop,t1,t2=halves('stop')
    assert 100<=len(start)/rate*1000<=120 and 100<=len(stop)/rate*1000<=120
    assert s2>s1*1.4 and t2<t1/1.25                       # rising fifth vs falling fourth
    assert abs(s1-587)<25 and abs(s2-880)<25 and abs(t1-784)<25 and abs(t2-587)<25
    for samples in (start,stop):
        assert .5*32767<=max(map(abs,samples))<=.65*32767     # clearly audible, never clipped
        assert abs(samples[0])<200 and abs(samples[-1])<200  # faded edges: no click
    assert sound_cues.cue_wav('start')!=sound_cues.cue_wav('stop')


def test_guards_keep_the_os_silent(monkeypatch):
    played=[];monkeypatch.setattr(sound_cues,'_os_play',played.append)
    monkeypatch.setattr(sound_cues.os,'name','nt');monkeypatch.delenv('LEGAMER_TEST_NO_OS_INPUT');monkeypatch.setenv('QT_QPA_PLATFORM','windows')
    assert sound_cues.play('start') and played==[sound_cues.cue_wav('start')]   # all guards open: real playback path
    played.clear()
    assert not sound_cues.play('start',enabled=False) and not sound_cues.play('stop',demo=True)
    for platform in ('offscreen','minimal'):
        monkeypatch.setenv('QT_QPA_PLATFORM',platform);assert not sound_cues.play('start')
    monkeypatch.setenv('QT_QPA_PLATFORM','windows');monkeypatch.setenv('LEGAMER_TEST_NO_OS_INPUT','1');assert not sound_cues.play('stop')
    monkeypatch.delenv('LEGAMER_TEST_NO_OS_INPUT');monkeypatch.setattr(sound_cues.os,'name','posix');assert not sound_cues.play('start')
    assert played==[]


def test_stop_cue_does_not_block_the_caller(monkeypatch):
    import threading
    release=threading.Event();done=[]
    monkeypatch.setattr(sound_cues,'os_sound_allowed',lambda **kw:True)
    monkeypatch.setattr(sound_cues,'_os_play',lambda data:(release.wait(5),done.append(threading.current_thread())))
    assert sound_cues.play('stop') and done==[]   # returned while the chime still "plays"
    release.set()
    for _ in range(100):
        if done:break
        threading.Event().wait(.01)
    assert done and done[0] is not threading.main_thread()


# ---- order against the mic and the session

class Mic:
    def __init__(self,log):self.log=log;self.blocks=[b'\x01\x00'*3200]
    def start(self):self.log.append('mic open')
    def read_pcm16(self):return self.blocks.pop(0) if self.blocks else b''
    def stop(self):self.log.append('mic closed')


def controller(tmp_path,log,**kw):
    from test_step3 import FakeClock,FakeBackend
    from legamer.ui.state import SessionController
    c=FakeClock();ctrl=SessionController(tmp_path,backend=FakeBackend(c),clock_factory=lambda:c,record_audio=True,
        audio_source_factory=lambda:Mic(log),sound_player=lambda name:log.append(f'cue {name}'),**kw)
    ctrl.select_target(123);return ctrl,c


def test_stop_cue_after_mic_stops_before_video_is_saved(tmp_path):
    log=[];ctrl,c=controller(tmp_path,log)
    original=ctrl.sound_player;eid=[]
    def player(name):
        original(name)
        if name=='stop':log.append(('video saved',(tmp_path/'meta/episodes'/f'{eid[0]}.parquet').is_file(),'mic input stopped',ctrl.audio_sidecar.capture_stopped,'saving',ctrl.stop_requested.is_set()))
    ctrl.sound_player=player
    ctrl.start();ctrl.poll();eid.append(ctrl.session.segment.episode_id);c.t+=100_000_000;ctrl.poll()
    assert log[:2]==['cue start','mic open']
    ctrl.stop()
    assert log[2:]==['mic closed','cue stop',('video saved',False,'mic input stopped',True,'saving',True)]
    assert (tmp_path/'meta/episodes'/f'{eid[0]}.parquet').is_file()


def test_idle_and_failed_stops_are_silent(tmp_path):
    log=[];ctrl,c=controller(tmp_path,log)
    ctrl.stop();ctrl.cancel();assert log==[]          # IoWorker.initialize/shutdown with no session
    ctrl.start();ctrl.poll();ctrl.stop();ctrl.stop();assert log.count('cue stop')==1
    log.clear()
    def broken(*args,**kw):raise ValueError('session refused')
    ctrl.session_factory=broken
    with pytest.raises(ValueError):ctrl.start()
    assert log==['cue start'] and 'cue stop' not in log and ctrl.status.value=='error'


def test_a_failing_player_is_a_notice_not_a_failed_recording(tmp_path):
    log=[];ctrl,c=controller(tmp_path,log)
    def player(name):raise RuntimeError('no audio device')
    ctrl.sound_player=player
    ctrl.start();assert ctrl.status.value=='recording' and '알림음' in ctrl.notice
    ctrl.poll();ctrl.stop();assert ctrl.status.value=='idle' and '알림음' in ctrl.notice


# ---- prefs and settings

def test_prefs_default_on_round_trip_and_old_files(tmp_path):
    assert RecordingPrefs().sound_cues is True
    old={'version':1,'system_audio':'off','mic':'off','webcam':'off'}
    assert RecordingPrefs.from_dict(old).sound_cues is True
    prefs=RecordingPrefs();prefs.set_sound_cues(False);prefs.save(tmp_path/'p.json')
    assert RecordingPrefs.load(tmp_path/'p.json').sound_cues is False
    with pytest.raises(ValueError):RecordingPrefs.from_dict({**old,'sound_cues':'yes'})
    with pytest.raises(ValueError):prefs.set_sound_cues(1)


@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


def test_settings_toggle_saves_and_tray_player_stays_silent_offscreen(app,tmp_path,monkeypatch):
    from legamer.ui.app import TrayApp
    played=[];monkeypatch.setattr(sound_cues,'_os_play',played.append)
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    try:
        shell.prefs=RecordingPrefs();shell.prefs_path=tmp_path/'prefs.json';shell.open_settings()
        dialog=shell.settings;assert dialog.sound_choice.buttons['on'].isChecked() and '녹음에는 포함되지 않습니다' in dialog.help['sound_cues'].text()
        dialog.sound_choice.buttons['off'].click()
        assert not shell.prefs.sound_cues and not RecordingPrefs.load(tmp_path/'prefs.json').sound_cues and dialog.sound_choice.buttons['off'].isChecked()
        dialog.sound_choice.buttons['on'].click();assert RecordingPrefs.load(tmp_path/'prefs.json').sound_cues
        assert shell.play_cue('start') is False and shell.play_cue('stop') is False and played==[]   # demo + offscreen
    finally:shell.cleanup()

def test_monitor_start_overlaps_cue_and_writer_but_waits_before_mic(tmp_path):
    import threading
    from concurrent.futures import ThreadPoolExecutor
    from test_monitor_tracking import setup
    from legamer.ui.session import MonitorCaptureSession
    playing=threading.Event()
    permit_end=threading.Event()
    writer_ready=threading.Event()
    log=[]
    def sound(name):
        if name=='start':
            playing.set()
            assert permit_end.wait(5)
            log.append('cue finished')
    def factory(*args,**kwargs):
        session=MonitorCaptureSession(*args,**kwargs)
        writer_ready.set()
        return session
    ctrl,_,win,_=setup(tmp_path,record_audio=True,audio_source_factory=lambda:Mic(log),
                      sound_player=sound,session_factory=factory)
    win.current=123
    with ThreadPoolExecutor(max_workers=1) as runner:
        start=runner.submit(ctrl.start)
        try:
            assert playing.wait(3) and writer_ready.wait(3)
            assert not start.done() and 'mic open' not in log
        finally:
            permit_end.set()
        start.result(timeout=5)
        runner.submit(ctrl.stop,cue=False).result(timeout=10)
    assert log[:2]==['cue finished','mic open']
    assert not any(t.name.startswith('legamer-start-cue') for t in threading.enumerate())
