"""Offline/Fake and loopback-only teacher tests, no weights, cloud or GPU."""
from contextlib import contextmanager
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import base64
import json
import os
import runpy
import subprocess
import sys
import threading

import numpy as np
import pyarrow.parquet as pq
import pytest

from legamer.core.codec import CHANNELS, MOTION, Event
from legamer.dataset.recorder import EpisodeRecorder, digest
from legamer.dataset.replay import list_episodes, ReplayEnv
from legamer.dataset.mixed import MixedGameDataset
from legamer.dataset.window import LeGamerWindowDataset
from legamer.dataset.feedback import FeedbackEvent, write_episode_feedback
from legamer.dataset.voice_goals import GoalSegment, write_episode_goals, read_episode_goals, read_goal_events
from legamer.dataset.lumine2_distill import (DistillConfig, OpenAICompatTeacherClient, parse_lumine2_response,
    distill_relabel, distill_dagger_failures, distill_bootstrap_rollout)
from legamer.envs.synthetic_ui import SyntheticUIEnv

ACK=DistillConfig(ack_teacher_license=True,teacher_model='mock-lumine')
ANSWER='<think>Follow the visible target.</think>'+json.dumps({'steps':[{'dx':1}, {}, {}, {}]})


@pytest.fixture
def source(tmp_path):
    root=tmp_path/'recording'
    for eid in ('failed','normal'):
        env=SyntheticUIEnv();env.reset(73,'eval' if eid=='normal' else 'train','click')
        with EpisodeRecorder(root,env,episode_id=eid) as recorder:
            for t in range(50,651,50):recorder.record_events((Event(t,'move',value=(1,0)),))
            recorder.finalize()
    write_episode_feedback(root,'failed',[
        FeedbackEvent('failed',200_000_000,'hotkey',-1),
        FeedbackEvent('failed',250_000_000,'hotkey',0,event_tag='failure'),
        FeedbackEvent('failed',600_000_000,'hotkey',1)])
    write_episode_goals(root,'failed',[GoalSegment('failed',200_000_000,600_000_000,'switched goal','manual_timeline')])
    return root


@contextmanager
def server(responses=None):
    seen=[]
    class Handler(BaseHTTPRequestHandler):
        def log_message(self,*args):pass
        def do_POST(self):
            data=json.loads(self.rfile.read(int(self.headers['Content-Length'])))
            seen.append((self.path,data,self.headers.get('Authorization')))
            index=len(seen)-1
            text=responses[index] if responses and index<len(responses) else ANSWER
            if isinstance(text,dict) and 'redirect' in text:
                self.send_response(302);self.send_header('Location',text['redirect']);self.end_headers();return
            payload=json.dumps({'choices':[{'message':{'content':text}}]}).encode()
            self.send_response(200);self.send_header('Content-Type','application/json');self.send_header('Content-Length',str(len(payload)));self.end_headers();self.wfile.write(payload)
    http=ThreadingHTTPServer(('127.0.0.1',0),Handler);thread=threading.Thread(target=http.serve_forever,daemon=True);thread.start()
    try:yield f'http://127.0.0.1:{http.server_port}',seen
    finally:http.shutdown();http.server_close();thread.join(timeout=5)


def test_parser_thinking_30_to_20_motion_taps_and_strict_failures():
    rows=[dict(dx=1,keys_down=[65],wheel_y=1),dict(dx=1,keys_up=['A']),
          dict(dx=1,keys_down=['B']),dict(dx=1,keys_up=['B']),
          dict(dx=1,mouse_buttons=['Left']),dict(dx=1,mouse_buttons=[])]
    parsed=parse_lumine2_response('<think>brief</think>```json\n'+json.dumps({'steps':rows})+'\n```')
    assert parsed['thinking_text']=='brief' and parsed['source_hz']==30 and len(parsed['steps'])==4
    assert sum(MOTION.decode(s.dx) for s in parsed['steps'])==6
    assert sum(s.wheel_y for s in parsed['steps'])==1
    assert parsed['steps'][0].commands[CHANNELS.index('A')]==3
    assert parsed['steps'][1].commands[CHANNELS.index('B')]==1 and parsed['steps'][2].commands[CHANNELS.index('B')]==2
    assert not any(parsed['held_after'])
    exact=parse_lumine2_response(json.dumps([dict(dx=5),{},{},{}]),reasoning_content='separate thought')
    assert exact['thinking_text']=='separate thought' and sum(MOTION.decode(s.dx) for s in exact['steps'])==5
    wheels=parse_lumine2_response(json.dumps({'steps':[{'wheel_y':1},{'wheel_y':1},{},{},{},{}]}))
    assert sum(s.wheel_y for s in wheels['steps'])==2
    for text in ('not json','{"steps":[{"dx":NaN},{},{},{}]}','{"steps":[{"dy":1e309},{},{},{}]}',
                 json.dumps({'steps':[{'keys_down':[{}]},{},{},{}]}),
                 json.dumps({'steps':[{'wheel_y':1}]*6}),
                 json.dumps({'steps':[{'keys_down':['A'],'keys_up':['A']}]*6})):
        with pytest.raises(ValueError):parse_lumine2_response(text)


def test_license_guard_no_queries_and_source_output_overlap(source,tmp_path):
    class Never:
        def query(self,*args,**kw):raise AssertionError('must not query')
    with pytest.raises(ValueError,match='license'):distill_relabel(source,tmp_path/'out',Never(),config=DistillConfig())
    assert not (tmp_path/'out').exists()
    with pytest.raises(ValueError,match='overlap'):distill_relabel(source,source/'out',Never(),config=ACK)
    with pytest.raises(ValueError,match='teacher model'):
        distill_relabel(source,tmp_path/'mismatch',OpenAICompatTeacherClient('http://127.0.0.1:1','other'),config=ACK)
    for url in ('file:///secret','ftp://host','http://user:pass@localhost','http://localhost/?key=bad'):
        with pytest.raises(ValueError):OpenAICompatTeacherClient(url,'model')
    with server() as (destination,received),server([{'redirect':destination+'/v1/chat/completions'}]) as (redirect,requests):
        client=OpenAICompatTeacherClient(redirect,ACK.teacher_model,api_key='loopback-test-only')
        with pytest.raises(ValueError,match='redirects'):
            client.query(np.zeros((32,32,3),np.uint8),goal_text='',held_before=(False,)*63,context={})
        assert not received and len(requests)==1


def test_loopback_relabel_dagger_goals_masks_and_readers(source,tmp_path):
    original={p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}
    with server([ANSWER,'malformed JSON',ANSWER,ANSWER]) as (url,seen):
        client=OpenAICompatTeacherClient(url+'/v1',ACK.teacher_model,api_key='loopback-test-only')
        out=tmp_path/'relabel';result=distill_relabel(source,out,client,config=ACK,max_episodes=1)
        assert result['episodes_committed']==1 and result['parse_failures']==1 and result['failed_queries']==1
        assert len(seen)==result['teacher_queries']==4
        path,request,authorization=seen[0];assert path=='/v1/chat/completions' and authorization=='Bearer loopback-test-only'
        image=request['messages'][1]['content'][1]['image_url']['url']
        assert base64.b64decode(image.split(',',1)[1]).startswith(b'\x89PNG\r\n\x1a\n')
        prompt=json.loads(seen[1][1]['messages'][1]['content'][0]['text'])
        assert prompt['goal']=='switched goal'
    eid=list_episodes(out)[0];rows=pq.read_table(out/'signals'/f'{eid}.parquet').to_pylist()
    assert all(not r['loss_mask'] for r in rows[4:8]) and rows[0]['loss_mask']
    goals=read_goal_events(out,eid);assert goals and all(g['speaker']=='self' and g['source']=='lumine2_teacher' for g in goals)
    assert read_episode_goals(out,eid)==goals
    replay=ReplayEnv(out,eid);assert replay.source_kind=='lumine2_distill_relabel' and replay.validate()['frames_valid']
    ds=LeGamerWindowDataset(out,split='train');sample=ds[3]
    assert sample['state'].profile=='game_raw_counts' and sample['action_loss_mask'].tolist()==[True,False,False,False]
    assert MixedGameDataset(out,keep_idle_ratio=1).sample(np.random.default_rng(1)).profile=='game_raw_counts'
    with server() as (url,seen):
        dagger=distill_dagger_failures(source,tmp_path/'dagger',OpenAICompatTeacherClient(url,ACK.teacher_model),config=ACK,pre_s=.1,post_s=.2)
        assert dagger['episodes_committed']==1 and dagger['skipped_episodes']==1 and len(seen)==2
    eid=list_episodes(tmp_path/'dagger')[0]
    marker=pq.read_table(tmp_path/'dagger/meta/episodes'/f'{eid}.parquet').to_pylist()[0]
    provenance=json.loads(marker['lumine2_distill_json'])
    assert (provenance['source_start_tick'],provenance['source_end_tick'])==(2,9)
    assert provenance['ack_teacher_license'] and marker['source_kind']=='lumine2_distill_dagger'
    class Offline:
        def query(self,*args,**kw):return ANSWER
    both=tmp_path/'both_splits';distill_relabel(source,both,Offline(),config=ACK)
    train=LeGamerWindowDataset(both,split='train');evaluation=LeGamerWindowDataset(both,split='eval')
    assert len(train.episodes)==len(evaluation.episodes)==1 and set(train.episodes).isdisjoint(evaluation.episodes)
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.adapters.trainer import MixedGameTrainer
    setup=runpy.run_path(str(Path(__file__).with_name('test_step6b_memory_goal.py')))['setup_policy']
    base,_=setup();policy=HNetBCPolicy(base.lm,vision_backend='conv_precision',action_profile='game_raw_counts',max_center_tokens=32)
    trainer=MixedGameTrainer(policy,both,allowed_profiles=('game_raw_counts',),keep_idle_ratio=1,recon_weight=0)
    assert all(ref.episode_id in train.episodes for refs in trainer.mixed.games.values() for ref in refs)
    assert trainer._next_sample()[1]['split']=='train'
    assert original=={p.relative_to(source).as_posix():digest(p) for p in source.rglob('*') if p.is_file()}


def test_distillation_merges_metadata_once_under_lock(source, tmp_path, monkeypatch):
    from legamer.dataset import lumine2_distill as module
    from legamer.dataset.recorder import write_table

    class Offline:
        def query(self, *args, **kwargs):
            return ANSWER

    out = tmp_path/'destination'
    metadata = module._metadata
    merges = []

    def count_locked_merge(source_root, target):
        assert target == out and (target/'.writer.lock').is_file()
        merges.append(target)
        return metadata(source_root, target)

    monkeypatch.setattr(module, '_metadata', count_locked_merge)
    assert distill_relabel(source, out, Offline(), config=ACK, max_episodes=1)['episodes_committed'] == 1
    assert merges == [out]
    eid, = list_episodes(out)
    assert ReplayEnv(out, eid).validate()['frames_valid']

    info = out/'meta/info.json'
    info_before = info.read_bytes()
    tasks = out/'meta/tasks.parquet'
    task_rows = pq.read_table(tasks).to_pylist()
    task_rows[0]['goal_text'] += ' (conflicting)'
    for error in ('schema/config mismatch', 'task metadata collision'):
        if error.startswith('schema'):
            payload = json.loads(info_before)
            payload['fps'] += 1
            info.write_text(json.dumps(payload), encoding='utf8')
        else:
            info.write_bytes(info_before)
            write_table(tasks, task_rows)
        baseline = {p.relative_to(out): digest(p) for p in out.rglob('*') if p.is_file()}
        merges.clear()
        with pytest.raises(ValueError, match=error):
            distill_relabel(source, out, Offline(), config=ACK, max_episodes=1)
        assert merges == [out]
        assert {p.relative_to(out): digest(p) for p in out.rglob('*') if p.is_file()} == baseline


def test_distillation_rejects_corrupt_signals_before_teacher(source, tmp_path):
    class Never:
        def query(self, *args, **kwargs):
            pytest.fail('corrupt signals reached teacher')

    signal = source/'signals'/'failed.parquet'
    content = signal.read_bytes()
    signal.write_bytes(content[:-1] + bytes([content[-1] ^ 1]))
    out = tmp_path/'corrupt'
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        distill_relabel(source, out, Never(), config=ACK)
    assert not out.exists()


def test_vfr_dagger_seeks_and_matches_sequential_teacher_inputs(tmp_path, monkeypatch):
    from legamer.capture.session import CaptureSession
    from legamer.dataset import lumine2_distill as distill
    from test_step3 import FakeBackend, FakeClock

    class MovingBackend(FakeBackend):
        def capture_client(self, state):
            image = super().capture_client(state)
            image[:, :32, :32] = 3 * self.captures
            return image

    class Teacher:
        def __init__(self):
            self.calls = []

        def query(self, image, *, goal_text, held_before, context):
            self.calls.append((image.shape, image.tobytes(), goal_text, tuple(held_before), context))
            return ANSWER

    root = tmp_path/'vfr'
    clock = FakeClock()
    with CaptureSession(root, 123, backend=MovingBackend(clock), clock=clock,
                        goal_text='frame goal') as capture:
        for i in range(60):
            clock.t += 40_000_000 + (i % 3) * 13_000_000
            assert capture.poll()
        eid = capture.segment.episode_id
    origin = ReplayEnv(root, eid).meta.start_ns
    write_episode_feedback(root, eid, [FeedbackEvent(eid, origin + offset, 'hotkey', -1.)
                                      for offset in (1_000_000_000, 2_400_000_000)])
    write_episode_goals(root, eid, [GoalSegment(eid, origin + 2_000_000_000, origin + 3_000_000_000,
                                              'timeline goal', 'manual_timeline')])

    old, new = Teacher(), Teacher()
    window_ticks = distill._window_ticks
    options = dict(config=ACK, pre_s=.1, post_s=.25)
    with monkeypatch.context() as patch:
        patch.setattr(distill, '_window_ticks', lambda replay, start, end, **_: window_ticks(replay, start, end))
        previous = distill_dagger_failures(root, tmp_path/'sequential', old, **options)

    ranges = []
    read_indexed = ReplayEnv.iter_indexed_images

    def track_range(self, start, stop):
        ranges.append((start, stop))
        return read_indexed(self, start, stop)

    def reject_sequential(self):
        pytest.fail('VFR DAgger started the sequential decoder')

    monkeypatch.setattr(ReplayEnv, 'iter_indexed_images', track_range)
    monkeypatch.setattr(ReplayEnv, 'observations', reject_sequential)
    source_marker = root/'meta/episodes'/f'{eid}.parquet'
    expected_hash = digest(source_marker)
    marker_reads = []
    open_path = type(source_marker).open

    def track_open(path, *args, **kwargs):
        if path == source_marker:
            marker_reads.append(path)
        return open_path(path, *args, **kwargs)

    indexed = tmp_path/'indexed'
    with monkeypatch.context() as patch:
        patch.setattr(type(source_marker), 'open', track_open)
        actual = distill_dagger_failures(root, indexed, new, **options)
    assert marker_reads == [source_marker]
    provenance = [
        json.loads(pq.read_table(marker).to_pylist()[0]['lumine2_distill_json'])
        for marker in (indexed/'meta/episodes').glob('*.parquet')
    ]
    assert len(provenance) == 2
    assert all(row['source_episode_id'] == eid and row['source_marker_sha256'] == expected_hash
               for row in provenance)
    assert len(ranges) == actual['episodes_committed'] == previous['episodes_committed'] == 2
    assert ranges[0][0] > 0 and ranges[0][1] < ranges[1][0] < ranges[1][1] < 60
    assert len(new.calls) == len(old.calls) == actual['teacher_queries'] == 4
    assert new.calls == old.calls
    assert {call[2] for call in new.calls} == {'frame goal', 'timeline goal'}


def test_bootstrap_return_gate_failure_and_atomic_thinking(tmp_path,monkeypatch):
    class Teacher:
        def query(self,*args,**kw):return ANSWER
    class Env:
        def reset(self):self.steps=[];return np.zeros((32,32,3),np.uint8)
        def step(self,action):
            self.steps.append(action)
            return np.full((32,32,3),len(self.steps),np.uint8),1.,len(self.steps)==8,{}
    env=Env();out=tmp_path/'boot'
    rejected=distill_bootstrap_rollout(env,out,Teacher(),config=ACK,min_return=9)
    assert rejected['episodes_rejected']==1 and not out.exists()
    class LongThought:
        def query(self,*args,**kw):return '<think>'+('x'*600)+'</think>'+json.dumps({'steps':[{}, {}, {}, {}]})
    accepted=distill_bootstrap_rollout(env,out,LongThought(),config=ACK,min_return=3)
    assert accepted['episodes_committed']==1 and len(env.steps)==8
    assert [s.offset_ms for s in env.steps]==list(range(0,400,50))
    eid=list_episodes(out)[0];assert read_goal_events(out,eid)[0]['speaker']=='self'
    assert accepted['thinking_truncated']==2 and len(read_goal_events(out,eid)[0]['goal_text'])==512
    assert 'x'*600 in (out/'teacher'/f'{eid}.jsonl').read_text(encoding='utf8')
    assert ReplayEnv(out,eid).source_kind=='lumine2_distill_bootstrap'
    class Broken:
        def query(self,*args,**kw):raise OSError('offline')
    failed=distill_bootstrap_rollout(env,tmp_path/'broken',Broken(),config=ACK)
    assert failed['failed_queries']==1 and failed['episodes_rejected']==1 and not (tmp_path/'broken').exists()
    import legamer.dataset.lumine2_distill as module
    def fail(*args,**kw):raise OSError('injected thinking sidecar failure')
    monkeypatch.setattr(module,'write_episode_goals',fail)
    with pytest.raises(OSError,match='sidecar failure'):
        distill_bootstrap_rollout(env,tmp_path/'sidecar_failed',Teacher(),config=ACK,min_return=3)
    assert not (tmp_path/'sidecar_failed').exists()


def test_cli_real_loopback_and_layer_isolation(source,tmp_path):
    script=Path(__file__).resolve().parents[1]/'scripts/distill_lumine2.py';repo=script.parents[1]
    def cli(*args):return subprocess.run([sys.executable,'-I','-B',str(script),*map(str,args)],capture_output=True,text=True,encoding='utf8',timeout=90)
    assert cli('--help').returncode==0 and cli('bootstrap','--help').returncode==0
    denied=cli('relabel','--source',source,'--output-dir',tmp_path/'denied','--game-name','g','--teacher-url','http://127.0.0.1:1')
    assert denied.returncode!=0 and '--ack-teacher-license required' in denied.stderr and not (tmp_path/'denied').exists()
    with server() as (url,seen):
        run=cli('relabel','--source',source,'--output-dir',tmp_path/'cli','--game-name','g',
                '--teacher-url',url,'--ack-teacher-license','--max-episodes','1')
        assert run.returncode==0,run.stderr
        assert json.loads(run.stdout)['episodes_committed']==1 and seen
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.dataset.lumine2_distill;assert 'torch' not in sys.modules and not any(n.startswith('PyQt') for n in sys.modules)"
    run=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True,timeout=30)
    assert run.returncode==0,run.stderr


def test_recorded_window_first_frame_latency_is_not_future_observation(tmp_path):
    from legamer.capture.session import CaptureSession
    helpers=runpy.run_path(str(Path(__file__).with_name('test_step9c1_multigame_dataset.py')))
    root=tmp_path/'window';backend=helpers['FakeWideBackend'](height=256,width=256);clock=helpers['FakeClock']()
    with CaptureSession(root,1234,backend=backend,clock=clock) as capture:
        for _ in range(10):assert capture.poll()
    class Teacher:
        def query(self,*args,**kw):return ANSWER
    out=tmp_path/'window_labels';result=distill_relabel(root,out,Teacher(),config=ACK)
    assert result['episodes_committed']==1
    eid=list_episodes(out)[0];marker=pq.read_table(out/'meta/episodes'/f'{eid}.parquet').to_pylist()[0]
    assert json.loads(marker['lumine2_distill_json'])['source_start_tick']==1
