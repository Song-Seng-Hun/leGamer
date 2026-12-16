"""No devices or network. Privacy, bounded backlog and actual tray/audio entrypoints."""
from queue import Queue
from types import SimpleNamespace
import time
import pytest
from legamer.runtime.live_subtitles import LiveSubtitlePreview,_replace,WINDOW_BYTES,FRAME_BYTES
from legamer.ui.state import SubtitleState,SessionController


def test_latest_queue_replaces_without_backlog():
    q=Queue(maxsize=1)
    for i in range(10000):_replace(q,i)
    assert q.qsize()==1 and q.get_nowait()==9999


def test_bounded_pcm_and_latest_window():
    p=LiveSubtitlePreview();p.process=object();p.inbox=Queue(maxsize=1)
    for _ in range(10):p.feed(b'\x00\x08'*16000)
    assert len(p.buffer)==WINDOW_BYTES and p.inbox.qsize()==1
    stamp,pcm=p.inbox.get_nowait();assert len(pcm)==WINDOW_BYTES and time.monotonic()-stamp<1


def test_silence_skipped_and_short_speech_keeps_tail():
    p=LiveSubtitlePreview();p.process=object();p.inbox=Queue(maxsize=1)
    silence=bytes(FRAME_BYTES)
    p.feed(silence*50);assert p.inbox.empty()
    speech=b'\x00\x08'*(FRAME_BYTES//2)*9
    # Capture chunks need not align to analysis frames.
    p.feed(speech[:100]);p.feed(speech[100:])
    p.feed(silence*12);assert p.inbox.empty()
    p.feed(silence)
    _,pcm=p.inbox.get_nowait()
    assert speech in pcm and pcm.endswith(silence*13)
    p.feed(silence*50);assert p.inbox.empty()


def test_only_first_preview_uses_early_threshold():
    p=LiveSubtitlePreview();p.process=object();p.inbox=Queue(maxsize=1)
    frame=b'\x00\x08'*(FRAME_BYTES//2)
    p.feed(frame*25);assert p.inbox.empty()
    p.feed(frame);p.inbox.get_nowait()
    p.feed(frame*49);assert p.inbox.empty()
    p.feed(frame);p.inbox.get_nowait()
    p.feed(bytes(FRAME_BYTES)*13);assert p.inbox.empty()
    p.feed(frame*26);assert p.inbox.qsize()==1


def test_close_joins_feeder_with_unread_pcm():
    import multiprocessing as mp
    p=LiveSubtitlePreview()
    p.inbox=mp.get_context('spawn').Queue(maxsize=1)
    p.inbox._ignore_epipe=True
    p.inbox.put_nowait((time.monotonic(),bytes(WINDOW_BYTES)))
    feeder=p.inbox._thread
    p.close()
    assert not feeder.is_alive()


def test_stale_results_disappear_and_missing_is_visible(tmp_path):
    p=LiveSubtitlePreview(tmp_path);p.start()
    assert p.process is None and '모델 없음' in p.poll()
    p.outbox=Queue(maxsize=1);p.outbox.put(('text',time.monotonic()-6,'private example'))
    assert p.poll()==''
    p.outbox.put(('text',time.monotonic(),'current'));assert p.poll()=='current'
    p.outbox=None  # injected stdlib Queue is not the production multiprocessing queue
    p.close();assert not p.buffer and p.poll()==''


def test_dead_child_reports_failure_without_restart():
    p=LiveSubtitlePreview();p.process=SimpleNamespace(exitcode=1)
    assert '사용 불가' in p.poll()
    assert p.status=='error'


@pytest.mark.parametrize('stop_while_retiring',[False,True])
def test_idle_retirement_holds_first_phrase_and_prevents_overlapping_child(monkeypatch,stop_while_retiring):
    from threading import Event,Thread
    from legamer.runtime import live_subtitles as mod

    p=LiveSubtitlePreview()
    p.arm_on_speech()
    p.status='ready'
    p.process=old=object()
    entered,released,restarted=Event(),Event(),Event()
    requests=[]

    def close_worker(process,*_):
        if process is old:
            entered.set()
            assert released.wait(2)
        return True

    def launch():
        requests.append(p._pending)
        restarted.set()
        with p._lifecycle:
            p._starting=False

    monkeypatch.setattr(p,'_close_worker',close_worker)
    monkeypatch.setattr(p,'_launch',launch)
    monkeypatch.setattr(mod,'IDLE_PREVIEW_FRAMES',50)
    silence=bytes(FRAME_BYTES)
    p.feed(silence*49)
    assert p.process is old
    p.feed(silence)
    retiring=p._retiring
    assert entered.wait(1) and p.process is None and p.poll()==''
    first=(b'\x00\x08'*(FRAME_BYTES//2))*12
    second=(b'\x00\x10'*(FRAME_BYTES//2))*12
    try:
        p.feed(first+silence*13)
        p.feed(second+silence*13)
        assert not restarted.is_set()
        if stop_while_retiring:
            closer=Thread(target=p.close)
            closer.start()
            deadline=time.monotonic()+1
            while not p.closed and time.monotonic()<deadline:
                time.sleep(.001)
            assert p.closed
        released.set()
        retiring.join(2)
        assert not retiring.is_alive()
        if stop_while_retiring:
            closer.join(2)
            assert not closer.is_alive() and not restarted.is_set() and p._pending is None
        else:
            assert restarted.wait(2)
            p._starter.join(2)
            assert len(requests)==1 and requests[0][3] is True
            assert first in requests[0][1] and second not in requests[0][1]
    finally:
        released.set()
        retiring.join(2)
        p.close()


def test_transcript_never_accumulates_in_text_events():
    s=SubtitleState()
    for i in range(10000):s.show_preview(str(i))
    assert s.rows==[] and s.episode_id is None and s.text=='9999'
    s.clear();assert not s.text and not s.visible


def test_revision_validation_runs_on_feed_and_keeps_causal_display(monkeypatch):
    from legamer.core.schema import TextEvent
    from legamer.ui import state

    validate = state._text_revision_groups
    validated_sizes = []

    def count_validation(rows):
        validated_sizes.append(len(rows))
        return validate(rows)

    monkeypatch.setattr(state, '_text_revision_groups', count_validation)
    subtitle = SubtitleState(active=True)
    initial = TextEvent('a', 'episode', 'utterance', 1, 'live_stt', 'partial', 'hello', 0, 10, 10)
    subtitle.feed(initial, 9)
    assert not subtitle.visible
    subtitle.refresh(10)
    assert subtitle.visible and subtitle.text == 'hello'

    wrong = TextEvent('b', 'episode', 'utterance', 2, 'live_stt', 'final', 'wrong', 0, 20, 20, 'missing')
    with pytest.raises(ValueError, match='invalid supersedes'):
        subtitle.feed(wrong, 10)
    assert subtitle.rows == [initial] and subtitle.text == 'hello'

    retracted = TextEvent('c', 'episode', 'utterance', 2, 'live_stt', 'retracted', '', 0, 20, 20, 'a')
    subtitle.feed(retracted, 10)
    subtitle.feed(retracted, 10)  # Duplicate delivery changes neither state nor validation count.
    subtitle.set_active(False, 19)
    subtitle.set_active(True, 19)
    assert subtitle.visible and subtitle.text == 'hello'
    subtitle.refresh(20)
    assert not subtitle.visible and subtitle.status == 'retracted'
    with pytest.raises(ValueError, match='session time'):
        subtitle.refresh(-1)
    assert validated_sizes == [1, 2, 2]


def test_preview_not_in_controller_snapshot(tmp_path):
    c=SessionController(tmp_path)
    c.audio_sidecar=SimpleNamespace(live_preview=SimpleNamespace(text='PRIVATE_TRANSCRIPT'),meter=lambda:{})
    assert 'PRIVATE_TRANSCRIPT' not in repr(c.snapshot())


def test_microphone_tap_keeps_exact_spool_and_closes(tmp_path,monkeypatch):
    from legamer.runtime.voice_capture import RecordingAudioSidecar
    from legamer.dataset import video
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'not-used')
    class Source:
        def start(self):self.once=False
        def stop(self):pass
        def read_pcm16(self):
            if self.once:return b''
            self.once=True;return b'\1\0'*1600
    class Preview:
        def __init__(self):self.data=[];self.started=False;self.closed=False
        def start(self):self.started=True
        def feed(self,data):self.data.append(data)
        def close(self):self.closed=True
    p=Preview();s=RecordingAudioSidecar(Source(),spool_dir=tmp_path/'spool',background=False,live_preview=p)
    assert s.pump()==1600 and p.started and p.data==[b'\1\0'*1600]
    s.fp.seek(0);assert s.fp.read()==p.data[0]
    s.stop_capture();assert p.closed
    s.discard();assert (tmp_path/'spool').is_dir() and not list((tmp_path/'spool').iterdir())


def test_gui_record_save_pause_and_inference_source_selection(monkeypatch):
    monkeypatch.setenv('QT_QPA_PLATFORM','offscreen')
    from legamer.ui.app import TrayApp
    p=SimpleNamespace(poll=lambda:'live microphone')
    shell=SimpleNamespace(demo=False,controller=SimpleNamespace(audio_sidecar=SimpleNamespace(live_preview=p)),
        state=dict(active=True,status='recording'),subtitle=SubtitleState(),subtitle_hud=SimpleNamespace(update=lambda:None))
    TrayApp.subtitle_preview_tick(shell);assert shell.subtitle.text=='live microphone'
    shell.state['saving']=True;TrayApp.subtitle_preview_tick(shell);assert not shell.subtitle.text
    shell.state=dict(active=True,status='paused_focus');TrayApp.subtitle_preview_tick(shell);assert not shell.subtitle.text
    shell.state=dict(active=True,status='executing');shell.subtitle.show_preview('model output')
    TrayApp.subtitle_preview_tick(shell);assert shell.subtitle.text=='model output'


def test_worker_uses_bounded_cpu_decode_and_no_context(monkeypatch,tmp_path):
    import sys
    from legamer.runtime.live_subtitles import _recognize
    calls={}
    class Model:
        def __init__(self,path,**kw):calls['load']=kw
        def transcribe(self,samples,**kw):
            calls['decode']=kw
            calls['sample_peak']=float(abs(samples).max())
            return iter([SimpleNamespace(text='valid preview')]),None
    monkeypatch.setitem(sys.modules,'faster_whisper',SimpleNamespace(WhisperModel=Model))
    inbox=Queue(maxsize=1);outbox=Queue(maxsize=1);inbox.put((time.monotonic(),b'\x00\x01'*48000,48008))
    flags=iter([False,False,True]);stop=SimpleNamespace(is_set=lambda:next(flags))
    timing=[0]*4
    _recognize(str(tmp_path),inbox,outbox,stop,timing)
    assert calls['load']['device']=='cpu' and calls['load']['compute_type']=='int8'
    assert calls['load']['local_files_only'] and calls['load']['cpu_threads']==2
    assert calls['decode']['max_new_tokens']==48 and calls['decode']['vad_filter']
    assert calls['decode']['condition_on_previous_text'] is False
    assert 256/32768 < calls['sample_peak'] < .1
    assert outbox.get_nowait()[2]=='valid preview'
    assert timing[:2]==[8,48008] and 0<timing[2]<=timing[3]
    from legamer.core.recording_profile import RecordingProfile
    import json
    report=RecordingProfile(tmp_path/'report.json')
    report.record_subtitle_inputs(timing);report.save(drop_count=0,complete=True)
    assert json.loads(report.path.read_text())['timing_trace']['subtitle_inputs']['first_windows'][0][:2]==[8,48008]
    assert 'valid preview' not in report.path.read_text()


def test_quiet_gain_does_not_mutate_pcm_or_clip_peaks():
    import numpy as np
    from legamer.runtime.live_subtitles import _boost_quiet_window
    quiet=np.full(3200,.008,dtype=np.float32)
    quiet[0]=.5
    boosted=_boost_quiet_window(quiet)
    assert float(boosted[1])>float(quiet[1]) and float(boosted[0])<=.850001
    assert quiet[0]==.5 and quiet[1]==np.float32(.008)
    normal=np.full(3200,.04,dtype=np.float32)
    silent=np.zeros(3200,dtype=np.float32)
    assert _boost_quiet_window(normal) is normal
    assert _boost_quiet_window(silent) is silent


def test_source_failure_releases_preview_without_waiting_for_save(tmp_path,monkeypatch):
    from legamer.runtime.voice_capture import RecordingAudioSidecar
    from legamer.dataset import video
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'not-used')
    class Source:
        def start(self):pass
        def stop(self):pass
        def read_pcm16(self):raise OSError('fake device removed')
    p=SimpleNamespace(start=lambda:None,close=lambda:setattr(p,'closed',True),closed=False)
    s=RecordingAudioSidecar(Source(),spool_dir=tmp_path/'spool',background=False,live_preview=p)
    s._run()
    assert p.closed and isinstance(s.error,OSError)
    s.discard()


@pytest.mark.parametrize('failure',['queue','event','start'])
def test_preview_start_fault_is_nonfatal_and_visible(tmp_path,monkeypatch,failure):
    from legamer.runtime import live_subtitles as mod
    for name in ('model.bin','config.json','tokenizer.json'):(tmp_path/name).write_bytes(b'fixture')
    ctx=mod.mp.get_context('spawn')
    def fail(*a,**kw):raise OSError('fixture resource unavailable')
    class Process:
        pid=None
        start=fail
    stub=SimpleNamespace(Queue=fail if failure=='queue' else ctx.Queue,
        Event=fail if failure=='event' else ctx.Event,Process=lambda **kw:Process())
    monkeypatch.setattr(mod.mp,'get_context',lambda _:stub)
    p=LiveSubtitlePreview(tmp_path);p.start()
    assert p.closed and p.status=='error' and '사용 불가' in p.poll()
    p.feed(b'\0'*32000);p.close()


def test_preview_released_when_capture_join_times_out(tmp_path,monkeypatch):
    from legamer.runtime.voice_capture import RecordingAudioSidecar
    from legamer.dataset import video
    monkeypatch.setattr(video,'ffmpeg_path',lambda _: 'not-used')
    class Source:
        def start(self):pass
        def stop(self):pass
        def read_pcm16(self):return b''
    p=SimpleNamespace(start=lambda:None,close=lambda:setattr(p,'closed',True),closed=False)
    s=RecordingAudioSidecar(Source(),spool_dir=tmp_path/'spool',background=False,live_preview=p)
    s.thread=SimpleNamespace(join=lambda timeout:None,is_alive=lambda:True)
    with pytest.raises(RuntimeError,match='spool retained'):s.stop_capture()
    assert p.closed and s.path.exists()
    s.thread=None;s.discard()


@pytest.mark.parametrize('phase',['loading','ready'])
def test_hard_killed_owner_leaves_no_stt_child(tmp_path,phase):
    import sys,subprocess
    psutil=pytest.importorskip('psutil',reason='optional process-lifetime probe')
    from pathlib import Path
    # Standalone spawn owner: fake model blocks in constructor or becomes ready.
    # No mic/model download. The actual production child/sentinel code runs.
    script=tmp_path/'owner.py';marker=tmp_path/'loading';model=tmp_path/'model';model.mkdir()
    for name in ('model.bin','config.json','tokenizer.json'):(model/name).write_bytes(b'fixture')
    script.write_text("""
import sys,time
from pathlib import Path
from types import SimpleNamespace
sys.path.insert(0,sys.argv[4])
class Model:
 def __init__(self,*a,**kw):
  if sys.argv[1]=='loading':
   Path(sys.argv[2]).touch();time.sleep(60)
sys.modules['faster_whisper']=SimpleNamespace(WhisperModel=Model)
from legamer.runtime.live_subtitles import LiveSubtitlePreview
if __name__=='__main__':
 p=LiveSubtitlePreview(sys.argv[3]);p.start();deadline=time.monotonic()+15
 while time.monotonic()<deadline:
  p.poll()
  if (sys.argv[1]=='loading' and Path(sys.argv[2]).exists()) or p.status=='ready':break
  time.sleep(.02)
 else:raise RuntimeError('fixture startup timeout')
 print(p.process.pid,flush=True)
 while True:time.sleep(1)
""",encoding='utf-8')
    owner=subprocess.Popen([sys.executable,'-X','utf8',str(script),phase,str(marker),str(model),str(Path(__file__).resolve().parents[1]/'src')],
        stdout=subprocess.PIPE,stderr=subprocess.DEVNULL,text=True,creationflags=getattr(subprocess,'CREATE_NO_WINDOW',0))
    child=None
    try:
        pid=owner.stdout.readline().strip();assert pid.isdigit(),'fixture owner failed to start'
        child=psutil.Process(int(pid))
        owner.kill();owner.wait(timeout=5)
        child.wait(timeout=5)
        assert not child.is_running()
    finally:
        if owner.poll() is None:owner.kill();owner.wait(timeout=5)
        owner.stdout.close()
        if child is not None and child.is_running():child.kill();child.wait(timeout=5)

@pytest.mark.parametrize('deferred',[False,True])
@pytest.mark.parametrize('stop_during_spawn',[False,True])
def test_async_spawn_keeps_early_speech_or_cleans_aborted_child(tmp_path,monkeypatch,stop_during_spawn,deferred):
    import threading
    from legamer.runtime import live_subtitles as mod
    for name in ('model.bin','config.json','tokenizer.json'):(tmp_path/name).touch()
    ctx=mod.mp.get_context('spawn')
    entered=threading.Event()
    release=threading.Event()
    class Process:
        pid=None
        alive=False
        def __init__(self,**_):pass
        def start(self):
            entered.set()
            assert release.wait(5)
            self.pid=123
            self.alive=True
        def is_alive(self):return self.alive
        def join(self,timeout):pass
        def terminate(self):self.alive=False
    child=Process()
    monkeypatch.setattr(mod.mp,'get_context',lambda _:SimpleNamespace(Queue=ctx.Queue,Event=ctx.Event,Process=lambda **_:child))
    p=LiveSubtitlePreview(tmp_path,deferred=deferred)
    first=(b'\x00\x08'*(FRAME_BYTES//2))*12+bytes(FRAME_BYTES)*13
    if deferred:
        p.feed(first)
        assert p._pending is not None and not entered.is_set()
    p.start_background()
    try:
        assert entered.wait(2) and p.process is None
        p.feed(first if not deferred else (b'\x00\x10'*(FRAME_BYTES//2))*12+bytes(FRAME_BYTES)*13)
        assert p._pending is not None
        if stop_during_spawn:
            p.close()
            assert p.closed and p._pending is None and p._starter.is_alive()
        else:
            release.set()
            p._starter.join(2)
            assert not p._starter.is_alive() and p.process is child
            if deferred:p.feed((b'\x00\x18'*(FRAME_BYTES//2))*12+bytes(FRAME_BYTES)*13)
            _,pcm=p.inbox.get(timeout=2)
            assert b'\x00\x08' in pcm
    finally:
        p.close()
        release.set()
        p._starter.join(2)
    assert not p._starter.is_alive() and not child.alive


def test_speech_trigger_skips_silence_and_keeps_first_batched_phrase(monkeypatch):
    p=LiveSubtitlePreview()
    attempts=[]
    monkeypatch.setattr(p,'start_background',lambda:attempts.append(p._pending))
    p.arm_on_speech()
    p.feed(bytes(WINDOW_BYTES))
    assert not attempts and p.process is None and p.poll()==''
    first=(b'\x00\x08'*(FRAME_BYTES//2))*12
    second=(b'\x00\x10'*(FRAME_BYTES//2))*12
    p.feed(first+bytes(FRAME_BYTES)*13+second+bytes(FRAME_BYTES)*13)
    assert len(attempts)==1 and first in attempts[0][1] and second not in attempts[0][1]
    assert attempts[0][3] is True
    # A newer window may wait behind the first but may not replace it.
    p.feed(second+bytes(FRAME_BYTES)*13)
    assert second in p._queued_latest[1] and p._pending == attempts[0]
    p.inbox=Queue(maxsize=1)
    p.inbox.put_nowait(p._pending)
    p.poll()
    assert p.inbox.get_nowait() == attempts[0]
    p.poll()
    assert second in p.inbox.get_nowait()[1]
    p.inbox=None
    p.close()
    assert p._pending is None and p._queued_latest is None and not p.buffer


@pytest.mark.parametrize('cold',[False,True])
def test_monitor_subtitle_start_order_follows_first_admitted_frame(tmp_path,monkeypatch,cold):
    from test_monitor_tracking import setup,finish
    class Source:
        def start(self):pass
        def stop(self):pass
        def read_pcm16(self):return b''
    ctrl,clock,_,monitor=setup(tmp_path,record_audio=True,live_subtitles=True,audio_source_factory=Source)
    monitor.needs_dxgi_setup=lambda _:cold
    starts=[]
    armed=LiveSubtitlePreview.arm_on_speech
    monkeypatch.setattr(LiveSubtitlePreview,'arm_on_speech',lambda p:(starts.append(monitor.captures),armed(p)))
    poll=None
    try:
        ctrl.start()
        assert starts==([] if cold else [0])
        poll=ctrl.session.poll
        ctrl.session.poll=lambda:False
        ctrl.poll()
        assert starts==([] if cold else [0])
        ctrl.session.poll=poll
        for _ in range(2):
            clock.t+=50_000_000
            ctrl.poll()
        assert starts==([1] if cold else [0])
        assert ctrl.audio_sidecar.live_preview.process is None
    finally:
        if poll is not None:ctrl.session.poll=poll
        finish(ctrl)
