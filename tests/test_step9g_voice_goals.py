"""Voice timeline, fake mic, live override and BC integration; no physical capture."""
from pathlib import Path
import os,sys,json,subprocess,runpy,wave,hashlib,time,threading
import numpy as np
import pytest
from legamer.dataset.voice_goals import GoalSegment,align_transcript_to_goals,resolve_goal_for_tick,write_episode_goals,read_episode_goals
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.runtime.voice_override import JsonFileTranscriptProvider,HttpTranscriptProvider,VoiceOverrideBridge
from legamer.runtime.instruction_slot import InstructionSlot


def test_import_boundary_and_timeline_words_segments():
    repo=Path(__file__).resolve().parents[1];code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.voice_goals,legamer.runtime.voice_capture,legamer.runtime.voice_override;assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules"
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True);assert p.returncode==0,p.stderr
    rows=align_transcript_to_goals({'words':[{'start':0.,'end':.5,'word':'open'},{'start':.6,'end':1.,'word':'door'},{'start':4.,'end':5.,'word':'run'}]},episode_id='e',episode_start_ns=1_000_000_000,hold_ms=15000)
    assert [r.goal_text for r in rows]==['open door','run'] and rows[0].start_ns==1_000_000_000 and rows[0].end_ns==5_000_000_000 and rows[1].end_ns==21_000_000_000
    assert resolve_goal_for_tick(5_000_000_000,rows)=='run' and resolve_goal_for_tick(21_000_000_000,rows,'fallback')=='fallback'
    other=align_transcript_to_goals([{'start':0.,'end':1.,'text':' open door '},{'start':4.,'end':5.,'text':'run'}],episode_id='e',episode_start_ns=1_000_000_000)
    assert rows==other and align_transcript_to_goals({'segments':[]},episode_id='e')==[]
    with pytest.raises(ValueError,match='timed'):align_transcript_to_goals({'text':'untimed instruction'},episode_id='e')
    for path in ('../outside','C:/private','audio\\secret.wav','/absolute.wav'):
        with pytest.raises(ValueError):GoalSegment('e',0,1,'goal','voice_whisper',audio_relpath=path)
    with pytest.raises(ValueError):GoalSegment('e',1,0,'goal','voice_whisper')


def test_alignment_cli_preserves_originals_and_audio_clock(tmp_path):
    from test_step9f_quality_feedback import record,originals
    root=tmp_path/'data';eid=record(root);before=originals(root)
    (root/'audio').mkdir();(root/'audio'/f'{eid}.wav').write_bytes(b'not-read-by-offline-json')
    (root/'audio'/f'{eid}.json').write_text(json.dumps({'audio_start_ns':500_000_000}))
    transcript=tmp_path/'transcript.json';transcript.write_text(json.dumps({'segments':[{'start':.5,'end':1.,'text':'go left'}]}))
    repo=Path(__file__).resolve().parents[1]
    p=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/align_voice_goals.py'),'--dataset-root',str(root),'--episode-id',eid,'--transcript-json',str(transcript)],capture_output=True,text=True)
    assert p.returncode==0,p.stderr
    rows=read_episode_goals(root,eid);assert rows[0]['start_ns']==1_000_000_000 and rows[0]['audio_relpath']==f'audio/{eid}.wav'
    assert originals(root)==before and read_episode_goals(root,'absent')==[]
    with pytest.raises(ValueError):write_episode_goals(root,eid,[GoalSegment('other',0,1,'wrong','manual_timeline')])
    assert len(read_episode_goals(root,eid))==1


class FakeAudioSource:
    def __init__(self):self.started=False;self.stopped=False;self.blocks=[b'\x01\x00'*32000]
    def start(self):self.started=True
    def read_pcm16(self):return self.blocks.pop(0) if self.blocks else b''
    def stop(self):self.stopped=True


def test_audio_flac_commit_crop_discard_and_source_failure(tmp_path):
    from test_step9f_quality_feedback import record
    root=tmp_path/'data';eid=record(root);source=FakeAudioSource()
    audio=RecordingAudioSidecar(source,spool_dir=tmp_path/'spool',clock=lambda:0,background=False);assert source.started
    audio.pump();path=audio.commit(root,eid,start_ns=500_000_000,end_ns=1_000_000_000)
    from legamer.tools.stt_batch import read_mic_audio
    assert path.suffix=='.flac' and len(read_mic_audio(path))==8000
    assert json.loads(path.with_suffix('.json').read_text())['audio_start_ns']==500_000_000
    before=hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):audio.commit(root,eid)
    audio.discard();assert source.stopped and audio.path.is_file() and audio.meta_path.is_file() and hashlib.sha256(path.read_bytes()).hexdigest()==before
    cancelled=RecordingAudioSidecar(FakeAudioSource(),spool_dir=tmp_path/'cancel',background=False);cancelled.pump();cancelled.discard();assert not list((tmp_path/'cancel').iterdir())
    from legamer.runtime.voice_capture import WindowsMicSource
    from types import SimpleNamespace
    native=WindowsMicSource.__new__(WindowsMicSource);native.running=True;native.buffers=[(None,SimpleNamespace(flags=1))]
    with pytest.raises(OSError,match='overrun'):native.read_pcm16()
    class Broken(FakeAudioSource):
        def read_pcm16(self):raise OSError('mic disconnected')
    source=Broken();failed=RecordingAudioSidecar(source,spool_dir=tmp_path/'error')
    assert failed.stop_event.wait(.03)==False
    failed.discard();assert source.stopped and not list((tmp_path/'error').iterdir()) and failed.error is not None


def test_session_fake_mic_optin_commit_cancel_and_disabled(tmp_path):
    from test_step3 import FakeClock,FakeBackend
    from legamer.ui.state import SessionController
    c=FakeClock();b=FakeBackend(c);sources=[]
    def factory():source=FakeAudioSource();sources.append(source);return source
    ctrl=SessionController(tmp_path/'disabled',backend=b,clock_factory=lambda:c,audio_source_factory=factory)
    ctrl.select_target(123);ctrl.start();ctrl.poll();ctrl.stop();assert not sources
    ctrl=SessionController(tmp_path/'enabled',backend=b,clock_factory=lambda:c,record_audio=True,audio_source_factory=factory)
    ctrl.select_target(123);ctrl.start();ctrl.poll();eid=ctrl.session.segment.episode_id;c.t+=100_000_000;ctrl.poll();ctrl.stop()
    assert ctrl.wait_audio_finalizers(15)
    path=tmp_path/'enabled/audio'/f'{eid}.flac';assert path.is_file() and sources[-1].stopped
    from legamer.tools.stt_batch import read_mic_audio
    assert len(read_mic_audio(path))>0
    assert not list((tmp_path/'enabled').glob('.audio-pending/*'))
    ctrl.start();ctrl.poll();eid2=ctrl.session.segment.episode_id;ctrl.cancel();assert not (tmp_path/'enabled/audio'/f'{eid2}.flac').exists() and sources[-1].stopped
    ctrl=SessionController(tmp_path/'unavailable',backend=b,clock_factory=lambda:c,record_audio=True,audio_source_factory=lambda:(_ for _ in ()).throw(OSError('no mic')))
    ctrl.select_target(123);ctrl.start();assert 'Microphone unavailable' in ctrl.notice;ctrl.poll();ctrl.stop()


def test_live_override_silence_priority_ttl_and_http(tmp_path):
    transcript=tmp_path/'transcript.json';transcript.write_text('{"text":" go left "}')
    slot=InstructionSlot();slot.inject('system',source='sys2',now_ns=0)
    bridge=VoiceOverrideBridge(slot,JsonFileTranscriptProvider(transcript),default_ttl_s=2.,clock=lambda:100)
    assert bridge.apply_wav(tmp_path/'unused.wav')=='[USER] go left'
    assert slot.poll(2_000_000_100)=='' and slot.is_autonomous
    transcript.write_text('{"text":"   "}');assert bridge.apply_wav('unused') is None and slot.is_autonomous
    for url in ('file:///private','ftp://example.com','http://user:pass@localhost'):
        with pytest.raises(ValueError):HttpTranscriptProvider(url)
    # Real localhost HTTP confirms the explicit upload API, no LAN/audio device/model.
    from http.server import BaseHTTPRequestHandler,HTTPServer
    bodies=[]
    class Handler(BaseHTTPRequestHandler):
        def do_POST(self):
            bodies.append(self.rfile.read(int(self.headers['Content-Length'])))
            self.send_response(200);self.end_headers();self.wfile.write(b'{"text":"stop"}')
        def log_message(self,*args):pass
    server=HTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=server.serve_forever,daemon=True);thread.start()
    try:
        wav=tmp_path/'utterance.wav';wav.write_bytes(b'RIFFfake-audio')
        provider=HttpTranscriptProvider(f'http://127.0.0.1:{server.server_port}/stt',timeout=2)
        assert provider.transcribe_wav(wav)['text']=='stop' and b'RIFFfake-audio' in bodies[0]
    finally:server.shutdown();server.server_close();thread.join()


def test_voice_trainer_tick_goal_before_dropout_and_defaults(tmp_path):
    import torch
    from test_step9f_quality_feedback import record
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.adapters.trainer import MixedGameTrainer
    root=tmp_path/'data';eid=record(root)
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy'];torch.set_num_threads(1);base,_=setup();policy=HNetBCPolicy(base.lm,max_center_tokens=32)
    plain=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,drop_prob=0.,seed=3)
    _,fallback=plain._next_sample()
    write_episode_goals(root,eid,[GoalSegment(eid,0,10**12,'spoken override','voice_whisper')])
    trainer=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,drop_prob=0.,use_voice_goals=True,seed=3)
    _,sample=trainer._next_sample()
    assert sample['decision_ns']==fallback['decision_ns']
    assert (sample['goal_text'],sample['goal_source'])==('[USER] spoken override','user')
    assert 'spoken override' not in fallback['goal_text']
    row=trainer.train_step();assert np.isfinite(row['loss']) and not any(p.grad is not None for p in policy.lm.parameters())
    dropped=MixedGameTrainer(policy,{'game':root},keep_idle_ratio=1.,drop_prob=1.,use_voice_goals=True)
    _,sample=dropped._next_sample()
    assert (sample['goal_text'],sample['goal_source'])==('',None)
