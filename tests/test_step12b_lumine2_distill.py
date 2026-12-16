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
    assert exact['thinking_text']=='separate thought'
    assert [MOTION.decode(s.dx) for s in exact['steps']] == [4, 0, 0, 1]
    with pytest.raises(ValueError, match='motion total not representable at 20Hz'):
        parse_lumine2_response(json.dumps([dict(dx=x) for x in (255,256,256,256)]))
    with pytest.raises(ValueError, match='total exceeds four-step codebook'):
        parse_lumine2_response(json.dumps([dict(dx=x) for x in (257,256,256,256)]))
    wheels=parse_lumine2_response(json.dumps({'steps':[{'wheel_y':1},{'wheel_y':1},{},{},{},{}]}))
    assert sum(s.wheel_y for s in wheels['steps'])==2
    for text in ('not json','{"steps":[{"dx":NaN},{},{},{}]}','{"steps":[{"dy":1e309},{},{},{}]}',
                 json.dumps({'steps':[{'keys_down':[{}]},{},{},{}]}),
                 json.dumps({'steps':[{'wheel_y':1}]*6}),
                 json.dumps({'steps':[{'keys_down':['A'],'keys_up':['A']}]*6})):
        with pytest.raises(ValueError):parse_lumine2_response(text)


def test_repeated_motion_solver_reuses_counts_and_respects_held_state():
    from legamer.dataset.lumine2_distill import _solve_motion_counts

    content = json.dumps({'steps': [
        {'dx': 2, 'keys_down': ['W']}, {'dx': 3}, {'keys_up': ['W']}, {}, {}, {},
    ]})
    channel = CHANNELS.index('W')
    held = [False]*63
    _solve_motion_counts.cache_clear()
    try:
        released = parse_lumine2_response(content, held_before=held)
        first = _solve_motion_counts.cache_info()
        held[channel] = True
        pressed = parse_lumine2_response(content, held_before=held)
        second = _solve_motion_counts.cache_info()
        assert first.misses == second.misses == 1 and second.hits == first.hits + 1
        assert sum(MOTION.decode(step.dx) for step in pressed['steps']) == 5
        assert [step.dx for step in released['steps']] == [step.dx for step in pressed['steps']]
        assert released['steps'][0].commands[channel] == 1
        assert pressed['steps'][0].commands[channel] == 0
        assert released['held_after'] == pressed['held_after'] == (False,)*63
    finally:
        _solve_motion_counts.cache_clear()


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


def test_pinned_teacher_cache_reparses_success_and_never_reuses_failures(tmp_path, monkeypatch):
    from legamer.dataset import lumine2_distill
    from legamer.dataset.lumine2_distill import _ask, _stats

    png_calls = []
    original_png = lumine2_distill._png

    def count_png(image):
        png_calls.append(image.shape)
        return original_png(image)

    monkeypatch.setattr(lumine2_distill, '_png', count_png)

    cache = tmp_path/'teacher.sqlite3'
    frames = np.zeros((16, 16, 3), np.uint8)
    held = (False,)*63
    context = {'mode': 'dagger', 'tick': 4}
    stats = _stats(tmp_path)
    with server(['malformed JSON', ANSWER]) as (url, seen):
        client = OpenAICompatTeacherClient(url, ACK.teacher_model, api_key='test-secret',
                                          response_cache=cache, teacher_revision='model-bundle-a')

        def ask(teacher=client, image=frames, goal='goal', buttons=held, context_value=context):
            return _ask(teacher, image, goal, buttons, context_value, stats, cache=teacher.response_cache)

        assert ask()[0] is None
        assert not cache.exists()
        correct = ask()
        assert correct[0] is not None
        assert ask() == correct
        assert len(png_calls) == len(seen) == 2 and stats['teacher_cache_hits'] == 1
        for options in (
            {'image': frames + 1}, {'goal': 'changed'},
            {'buttons': (True,) + held[1:]}, {'context_value': {'mode': 'dagger', 'tick': 5}},
        ):
            assert ask(**options)[0] is not None
        changed = OpenAICompatTeacherClient(url, ACK.teacher_model, response_cache=cache,
                                           teacher_revision='model-bundle-b')
        assert ask(teacher=changed)[0] is not None
        assert len(png_calls) == len(seen) == stats['teacher_queries'] == 7
    assert b'test-secret' not in cache.read_bytes() and b'data:image' not in cache.read_bytes()


def test_legacy_teacher_response_is_promoted_without_network_or_repeat_png(tmp_path, monkeypatch):
    from legamer.dataset import lumine2_distill as module

    image = np.zeros((3,448,768), dtype=np.uint8)
    held = (False,)*63
    context = {'mode': 'relabel', 'tick': 0}
    client = OpenAICompatTeacherClient('http://127.0.0.1:1', ACK.teacher_model,
                                       response_cache=tmp_path/'previous.sqlite', teacher_revision='pinned')
    cache = client.response_cache
    messages = client._messages(image, goal_text='clear', held_before=held, context=context)
    old_key = cache.key(client.url, client.model, messages, temperature=0, max_tokens=None)
    cache.write(old_key, {'content': ANSWER})
    stats = module._stats(tmp_path)
    png = module._png
    calls = []

    def count_png(pixels):
        calls.append(pixels.shape)
        return png(pixels)

    monkeypatch.setattr(module, '_png', count_png)
    contexts = [dict(context, tick=tick) for tick in range(1, 17)]
    for item in contexts:
        messages = client._messages(image, goal_text='clear', held_before=held, context=item)
        cache.write(cache.key(client.url, client.model, messages, temperature=0, max_tokens=None),
                    {'content': ANSWER})
    calls.clear()
    writes = []
    write_many = cache._write_many

    def track_writes(rows):
        rows = list(rows)
        writes.append(len(rows))
        return write_many(rows)

    monkeypatch.setattr(cache, '_write_many', track_writes)

    def ask(item, **kwargs):
        parsed, trace = module._ask(client, image, 'clear', held, item, stats, cache=cache, **kwargs)
        assert parsed['thinking_text'] == 'Follow the visible target.' and trace['response']['content'] == ANSWER

    with pytest.raises(RuntimeError, match='interrupt'):
        with cache.legacy_promotion_session() as (lookup, promote):
            options = dict(cache_lookup=lookup, promote_legacy=promote)
            ask(context, **options)
            ask(context, **options)
            assert writes == [] and len(calls) == 1
            for item in contexts:
                ask(item, **options)
            assert writes == [16]
            # A response obtained during a promotion batch stays durable immediately.
            monkeypatch.setattr(client, '_send', lambda _: {'content': ANSWER})
            fresh = dict(context, tick=99)
            ask(fresh, **options)
            assert writes == [16, 1]
            ask(fresh)
            assert len(calls) == 18  # 17 old keys and one new request.
            raise RuntimeError('interrupt')
    assert writes == [16, 1, 1]
    for item in [context, *contexts]:
        ask(item)
    assert len(calls) == 18
    assert stats['teacher_queries'] == 1 and stats['teacher_cache_hits'] == 36


def test_relabel_batches_legacy_promotions_and_preserves_labels(source, tmp_path, monkeypatch):
    import sqlite3
    from legamer.dataset import lumine2_distill as module

    with server() as (url, requests):
        client = OpenAICompatTeacherClient(url, ACK.teacher_model, response_cache=tmp_path/'teacher.sqlite',
                                           teacher_revision='pinned')
        cache = client.response_cache
        baseline = tmp_path/'baseline'
        expected = distill_relabel(source, baseline, OpenAICompatTeacherClient(url, ACK.teacher_model),
                                   config=ACK, max_episodes=1)
        fresh = OpenAICompatTeacherClient(url, ACK.teacher_model, response_cache=tmp_path/'fresh.sqlite',
                                         teacher_revision='pinned')
        connect = sqlite3.connect
        opened = []

        def track_write(database, *args, **kwargs):
            db = connect(database, *args, **kwargs)
            if database == fresh.response_cache.path:
                opened.append(db)
            return db

        previous_calls = len(requests)
        with monkeypatch.context() as scope:
            scope.setattr(sqlite3, 'connect', track_write)
            first = distill_relabel(source, tmp_path/'fresh', fresh, config=ACK, max_episodes=1)
        assert first['teacher_queries'] == len(requests) - previous_calls == previous_calls > 1
        writer, = opened
        with pytest.raises(sqlite3.ProgrammingError, match='closed'):
            writer.execute('SELECT 1')
        requests = requests[:previous_calls]
    assert expected['teacher_queries'] == len(requests) > 1
    for _, request, _ in requests:
        cache.write(cache.key(client.url, client.model, request['messages'], temperature=0, max_tokens=None),
                    {'content': ANSWER})

    def no_teacher(*args):
        pytest.fail('relabel requested the teacher for a cached response')

    monkeypatch.setattr(client, '_send', no_teacher)
    connect = sqlite3.connect
    writes = []

    def track_connect(database, *args, **kwargs):
        if database == cache.path:
            writes.append(database)
        return connect(database, *args, **kwargs)

    monkeypatch.setattr(sqlite3, 'connect', track_connect)
    migrated = tmp_path/'migrated'
    result = distill_relabel(source, migrated, client, config=ACK, max_episodes=1)
    assert result['teacher_queries'] == 0 and result['teacher_cache_hits'] == len(requests)
    assert len(writes) == 1

    def labels(root):
        signal, = root.glob('signals/*.parquet')
        return pq.read_table(signal, columns=['action_json', 'held_before', 'loss_mask', 'decision_ns'])

    assert labels(migrated).equals(labels(baseline))
    monkeypatch.setattr(module, '_png', no_teacher)
    repeated = tmp_path/'repeated'
    result = distill_relabel(source, repeated, client, config=ACK, max_episodes=1)
    assert result['teacher_queries'] == 0 and result['teacher_cache_hits'] == len(requests)
    assert len(writes) == 1 and labels(repeated).equals(labels(baseline))


def test_distillation_reuses_verified_video_and_regenerates_labels(source, tmp_path, monkeypatch):
    from legamer.dataset import lumine2_distill as module, recorder

    encodes, decodes = [], []
    original_encode = recorder.encode_video
    original_decode = recorder.decode_frames

    def count_decode(*args, **kwargs):
        decodes.append(1)
        return original_decode(*args, **kwargs)

    monkeypatch.setattr(recorder, 'decode_frames', count_decode)

    def count_encode(*args, **kwargs):
        encodes.append(1)
        return original_encode(*args, **kwargs)

    monkeypatch.setattr(recorder, 'encode_video', count_encode)

    class Teacher:
        def __init__(self, dx):
            self.dx = dx
            self.inputs = []

        def query(self, image, *, goal_text, held_before, context):
            self.inputs.append((image.tobytes(), goal_text, list(held_before), context))
            response = '<think>Observed '+str(self.dx)+'</think>'
            response += json.dumps({'steps': [{'dx': self.dx}, {}, {}, {}]})
            return {'content': response}

    def run(name, dx=1, *, prior=None, dagger=False):
        out = tmp_path/name
        teacher = Teacher(dx)
        options = dict(config=ACK, reuse_video_from=prior)
        if dagger:
            stats = distill_dagger_failures(source, out, teacher, pre_s=.1, post_s=.2, **options)
        else:
            stats = distill_relabel(source, out, teacher, max_episodes=1, **options)
        (eid,) = list_episodes(out)
        replay = ReplayEnv(out, eid)
        assert replay.validate()['frames_valid']
        inputs = teacher.inputs
        rows = pq.read_table(out/'signals'/f'{eid}.parquet').drop(['episode_id', 'frame_id'])
        frames = pq.read_table(out/'frames'/'screen'/f'{eid}.parquet').drop(['episode_id', 'frame_id', 'target_version'])
        goals = [(goal['start_ns'], goal['end_ns'], goal['goal_text']) for goal in read_episode_goals(out, eid)]
        return stats, inputs, rows, frames, goals, out/'videos'/'screen'/f'{eid}.mp4'

    prior = tmp_path/'initial'
    reference = run('reference', dx=2)
    monkeypatch.setattr(module, '_DISTILL_STATE_MIN_BYTES', 0)
    cold = run('initial')
    assert (prior / module._DISTILL_STATE_CACHE / 'failed.arrow').is_file()
    cached_source = digest(source / 'signals' / 'failed.parquet')
    decode_signals = module._VerifiedSignalAsset.read
    with monkeypatch.context() as scope:
        def reject_cached_decode(asset, **kwargs):
            if asset.checksum == cached_source:
                pytest.fail('warm signal projection decoded Parquet again')
            return decode_signals(asset, **kwargs)

        scope.setattr(module._VerifiedSignalAsset, 'read', reject_cached_decode)
        reused = run('reused', dx=2, prior=prior)
    assert len(encodes) == len(decodes) == 2
    assert reused[0]['video_reuse_hits'] == reused[0]['video_verification_hits'] == 1
    assert cold[0]['video_reuse_hits'] == cold[0]['video_verification_hits'] == 0
    assert reused[1:5] == reference[1:5]
    assert reused[2]['action_json'] != cold[2]['action_json']
    assert reused[4] != cold[4]
    assert digest(reused[5]) == digest(reference[5]) == digest(cold[5])

    monkeypatch.setattr(module, '_DAGGER_CACHE_MIN_BYTES', 0)
    different = run('short_window', dx=2, prior=prior, dagger=True)
    assert different[0]['video_reuse_hits'] == 0 and len(encodes) == len(decodes) == 3
    window_source = tmp_path / 'short_window'
    assert (window_source / module._DAGGER_WINDOW_CACHE / 'failed.arrow').is_file()
    with monkeypatch.context() as cached_window:
        def reject_feedback_decode(*args, **kwargs):
            pytest.fail('warm DAgger windows decoded feedback again')

        cached_window.setattr(module, '_read_feedback_events', reject_feedback_decode)
        reused_window = run('reused_window', dx=2, prior=window_source, dagger=True)
    assert reused_window[0]['video_reuse_hits'] == reused_window[0]['video_verification_hits'] == 1
    assert reused_window[1:5] == different[1:5] and len(decodes) == 3

    with monkeypatch.context() as scope:
        scope.setattr(module, '_verification_id', lambda: 'changed-verifier')
        stale = run('stale', dx=2, prior=prior)
    assert stale[0]['video_reuse_hits'] == 1 and stale[0]['video_verification_hits'] == 0
    assert stale[1:5] == reference[1:5] and len(encodes) == 3 and len(decodes) == 4

    prior_frames = prior/'frames/screen'/f'{cold[5].stem}.parquet'
    intact = prior_frames.read_bytes()
    prior_frames.write_bytes(intact+b'corruption')
    damaged_evidence = run('damaged_evidence', dx=2, prior=prior)
    assert damaged_evidence[0]['video_reuse_hits'] == 1 and damaged_evidence[0]['video_verification_hits'] == 0
    assert damaged_evidence[1:5] == reference[1:5] and len(encodes) == 3 and len(decodes) == 5
    prior_frames.write_bytes(intact)

    with cold[5].open('ab') as damaged:
        damaged.write(b'corruption')
    repaired = run('reencoded', dx=2, prior=prior)
    assert repaired[0]['video_reuse_hits'] == repaired[0]['video_verification_hits'] == 0
    assert len(encodes) == 4 and len(decodes) == 6
    assert repaired[1:5] == reference[1:5]
    assert digest(repaired[5]) == digest(reference[5])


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

    with monkeypatch.context() as unchanged:
        def reject_metadata_write(*args, **kwargs):
            pytest.fail('unchanged distillation metadata was written')

        unchanged.setattr(module, '_put_bytes', reject_metadata_write)
        assert distill_relabel(source, out, Offline(), config=ACK, max_episodes=1)['episodes_committed'] == 1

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


def test_distillation_rejects_corruption_in_unprojected_signal_columns(source, tmp_path, monkeypatch):
    from legamer.dataset import lumine2_distill as module

    class Offline:
        def query(self, *args, **kwargs):
            return ANSWER

    prior = tmp_path/'prior'
    monkeypatch.setattr(module, '_DISTILL_STATE_MIN_BYTES', 0)
    assert distill_relabel(source, prior, Offline(), config=ACK, max_episodes=1)['episodes_committed'] == 1
    assert (prior / module._DISTILL_STATE_CACHE / 'failed.arrow').is_file()

    class Never:
        def query(self, *args, **kwargs):
            pytest.fail('corrupt signals reached teacher')

    signal = source/'signals'/'failed.parquet'
    from legamer.dataset.recorder import write_table
    rows = pq.read_table(signal).to_pylist()
    rows[0]['action_json'] = 'changed in a non-projected column'
    write_table(signal, rows)
    out = tmp_path/'corrupt'
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        distill_relabel(source, out, Never(), config=ACK, reuse_video_from=prior)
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
    from legamer.dataset.recorder import write_table

    asset = f'signals/{eid}.parquet'
    signal_rows = pq.read_table(root/asset).to_pylist()
    for tick in (18, 46):
        signal_rows[tick]['input_state_known'] = True
        signal_rows[tick]['held_before'][CHANNELS.index('A')] = True
    write_table(root/asset, signal_rows)
    source_marker = root/'meta/episodes'/f'{eid}.parquet'
    marker, = pq.read_table(source_marker).to_pylist()
    assets = json.loads(marker['assets_json'])
    assets[asset] = digest(root/asset)
    marker['assets_json'] = json.dumps(assets)
    write_table(source_marker, [marker])
    write_episode_feedback(root, eid, [FeedbackEvent(eid, origin + offset, 'hotkey', -1.)
                                      for offset in (1_000_000_000, 2_400_000_000)])
    write_episode_goals(root, eid, [GoalSegment(eid, origin + 2_000_000_000, origin + 3_000_000_000,
                                              'timeline goal', 'manual_timeline')])

    old, new = Teacher(), Teacher()
    window_ticks = distill._window_ticks
    options = dict(config=ACK, pre_s=.1, post_s=.25)
    with monkeypatch.context() as patch:
        patch.setattr(distill, '_window_ticks', lambda replay, start, end, **_: window_ticks(replay, start, end))
        patch.setattr(distill, 'load_episode_dialogue',
                      lambda root, eid, **_: (None, read_episode_goals(root, eid)))
        previous = distill_dagger_failures(root, tmp_path/'sequential', old, **options)
    distill.load_episode_dialogue(root, eid)

    ranges = []
    read_indexed = ReplayEnv.iter_indexed_images
    read_sequential = ReplayEnv.observations

    def track_range(self, start, stop):
        ranges.append((start, stop))
        return read_indexed(self, start, stop)

    def reject_sequential(self):
        pytest.fail('VFR DAgger started the sequential decoder')

    monkeypatch.setattr(ReplayEnv, 'iter_indexed_images', track_range)
    monkeypatch.setattr(ReplayEnv, 'observations', reject_sequential)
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
    assert sum(call[3][CHANNELS.index('A')] for call in new.calls) == 4
    assert new.calls == old.calls
    assert {call[2] for call in new.calls} == {'frame goal', 'timeline goal'}

    import sqlite3
    from contextlib import closing
    from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache, FRAME_BLOCK_SIZE

    def outputs(folder):
        results = {}
        for episode_id in list_episodes(folder):
            marker, = pq.read_table(folder/'meta/episodes'/f'{episode_id}.parquet').to_pylist()
            first_tick = json.loads(marker['lumine2_distill_json'])['source_start_tick']
            labels = pq.read_table(folder/'signals'/f'{episode_id}.parquet',
                                   columns=['action_json', 'loss_mask']).to_pylist()
            results[first_tick] = (digest(folder/'videos/screen'/f'{episode_id}.mp4'), labels)
        return results

    expected_outputs = outputs(indexed)
    baseline = Teacher()
    relabel_direct = tmp_path/'vfr-relabel-direct'
    with monkeypatch.context() as patch:
        patch.setattr(ReplayEnv, 'observations', read_sequential)
        assert distill_relabel(root, relabel_direct, baseline, config=ACK)['episodes_committed'] == 1
    db_path = tmp_path/'vfr-frames.sqlite'
    disk = DecodedFrameDiskCache(db_path)
    replay = ReplayEnv(root, eid)
    start = ranges[0][0] // FRAME_BLOCK_SIZE * FRAME_BLOCK_SIZE
    # Seed the block the training loader would write for this source.
    disk.write(replay, start, replay.indexed_images(start, start + FRAME_BLOCK_SIZE))

    def check_cache(name):
        ranges.clear()
        teacher = Teacher()
        dest = tmp_path/name
        result = distill_dagger_failures(root, dest, teacher, frame_disk_cache=db_path, **options)
        assert result['episodes_committed'] == 2
        assert teacher.calls == new.calls
        assert outputs(dest) == expected_outputs
        return ranges.copy()

    assert all(lo != start for lo, _ in check_cache('vfr-prefilled'))
    connect = sqlite3.connect
    readers, closed = [], []

    class Reader(sqlite3.Connection):
        def close(self):
            super().close()
            closed.append(self)

    def count_reads(path, *args, **kwargs):
        if path == db_path.as_uri()+'?mode=ro':
            db = connect(path, *args, factory=Reader, **kwargs)
            readers.append(db)
            return db
        return connect(path, *args, **kwargs)

    with monkeypatch.context() as scope:
        scope.setattr(sqlite3, 'connect', count_reads)
        assert check_cache('vfr-warm') == []
    assert len(readers) == 2 and closed == readers
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute('UPDATE rgb_blocks SET payload=? WHERE key=?', (b'corrupt', disk._key(replay, start)))
    assert check_cache('vfr-repair') == [(start, start + FRAME_BLOCK_SIZE)]
    assert check_cache('vfr-warm-again') == []
    for label in ('vfr-relabel-fill', 'vfr-relabel-warm'):
        ranges.clear()
        teacher = Teacher()
        dest = tmp_path/label
        report = distill_relabel(root, dest, teacher, config=ACK, frame_disk_cache=db_path)
        assert report['episodes_committed'] == 1
        assert teacher.calls == baseline.calls and outputs(dest) == outputs(relabel_direct)
        assert bool(ranges) == (label == 'vfr-relabel-fill')
    with (root/'videos/screen'/f'{eid}.mp4').open('ab') as f:
        f.write(b'damaged')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        distill_dagger_failures(root, tmp_path/'vfr-damaged', Teacher(), frame_disk_cache=db_path, **options)


@pytest.mark.parametrize('indexed', [False, True], ids=['cfr', 'vfr'])
def test_relabel_disk_cache_preserves_noncanonical_observation_timing(tmp_path, monkeypatch, indexed):
    from legamer.capture.session import CaptureSession
    from legamer.dataset.recorder import write_table
    from test_step3 import FakeBackend, FakeClock

    class MovingBackend(FakeBackend):
        def capture_client(self, state):
            image = super().capture_client(state)
            image[:, :32, :32] = 5 * self.captures
            return image

    class Teacher:
        def __init__(self):
            self.calls = []

        def query(self, image, *, goal_text, held_before, context):
            self.calls.append((image.tobytes(), goal_text, tuple(held_before), context))
            return ANSWER

    root = tmp_path/'source'
    if indexed:
        clock = FakeClock()
        with CaptureSession(root, 123, backend=MovingBackend(clock), clock=clock) as capture:
            for i in range(16):
                clock.t += 40_000_000 + (i % 3) * 10_000_000
                assert capture.poll()
            eid = capture.segment.episode_id
    else:
        env = SyntheticUIEnv()
        env.reset(73, 'train', 'click')
        with EpisodeRecorder(root, env) as recorder:
            for tick in range(1, 16):
                recorder.record_events((Event(tick*50, 'move', value=(3, 1)),))
            eid = recorder.finalize()

    asset = f'frames/screen/{eid}.parquet'
    source_marker = root/'meta/episodes'/f'{eid}.parquet'
    rows = pq.read_table(root/asset).to_pylist()
    for i, row in enumerate(rows):
        row['goal_text'] = f'goal {i}'
    rows[1]['env_frame_seq'], rows[2]['env_frame_seq'] = 2, 1
    rows[4]['env_frame_seq'], rows[5]['env_frame_seq'] = 5, 4
    write_table(root/asset, rows)
    marker, = pq.read_table(source_marker).to_pylist()
    assets = json.loads(marker['assets_json'])
    assets[asset] = digest(root/asset)
    marker['assets_json'] = json.dumps(assets)
    write_table(source_marker, [marker])

    from legamer.dataset import lumine2_distill as distill

    replay = ReplayEnv(root, eid)
    assert replay.indexed_video == indexed
    first = (rows[0]['available_ns'] - replay.meta.start_ns + distill.TICK - 1) // distill.TICK
    end = (rows[-1]['available_ns'] - replay.meta.start_ns) // distill.TICK
    legacy_goals = [goal for _, _, goal in distill._window_ticks(replay, first, end)]
    ready = distill._sequential_ready_times(replay)
    assert ready[1] == ready[2] == rows[2]['available_ns']
    physical_goals = [rows[distill._window_frame_range(replay, tick, tick)[0]]['goal_text']
                      for tick in range(first, end + 1)]
    assert legacy_goals != physical_goals

    def run(name, **kwargs):
        target = tmp_path/name
        teacher = Teacher()
        report = distill_relabel(root, target, teacher, config=ACK, **kwargs)
        assert report['episodes_committed'] == 1 and teacher.calls
        output_id, = list_episodes(target)
        signals = pq.read_table(target/'signals'/f'{output_id}.parquet',
                                columns=['action_json', 'loss_mask']).to_pylist()
        return teacher.calls, signals, digest(target/'videos/screen'/f'{output_id}.mp4')

    baseline = run('direct')
    options = dict(frame_disk_cache=tmp_path/'relabel.sqlite')
    assert run('cold', **options) == baseline
    observations = ReplayEnv.observations
    indexed_images = ReplayEnv.iter_indexed_images

    def forbid_source_decode(original):
        def checked(replay, *args):
            if replay.root == root:
                pytest.fail('warm relabel opened the source video decoder')
            return original(replay, *args)
        return checked

    monkeypatch.setattr(ReplayEnv, 'observations', forbid_source_decode(observations))
    monkeypatch.setattr(ReplayEnv, 'iter_indexed_images', forbid_source_decode(indexed_images))
    assert run('warm', **options) == baseline


def test_cfr_dagger_reuses_training_blocks_without_changing_teacher_or_video(source, tmp_path, monkeypatch):
    import os
    import sqlite3
    from contextlib import closing
    from legamer.dataset import replay as replay_module
    from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache
    from legamer.dataset.window import LeGamerWindowDataset
    from legamer.tools import stt_model_hash

    class Teacher:
        def __init__(self):
            self.calls = []

        def query(self, image, *, goal_text, held_before, context):
            self.calls.append((image.tobytes(), goal_text, tuple(held_before), context))
            return ANSWER

    eid = 'failed'
    assert LeGamerWindowDataset(source, split='train').episode_ids == [eid]
    movie = source/'videos'/'screen'/f'{eid}.mp4'
    reads = []

    def measured_hash(digest_file):
        def read(path):
            if path == movie:
                reads.append(path)
            return digest_file(path)
        return read

    monkeypatch.setattr(replay_module, 'digest', measured_hash(replay_module.digest))
    monkeypatch.setattr(stt_model_hash, 'file_sha256', measured_hash(stt_model_hash.file_sha256))
    replay = ReplayEnv(source, eid)
    reads.clear()
    uses_cache = stt_model_hash._on_local_ntfs(movie)
    hash_index = source/'meta/.training-video-hashes-v1.sqlite3'
    original_hash_index = hash_index.read_bytes() if uses_cache else None
    assert not replay.indexed_video
    start = replay.meta.start_ns
    write_episode_feedback(source, eid, [FeedbackEvent(eid, start + offset, 'hotkey', -1.)
                                        for offset in (150_000_000, 500_000_000)])
    db_path = tmp_path/'rgb.sqlite'
    budget = 4*1024**2
    observed = []
    original = ReplayEnv.observations

    def observations(self):
        if self.root == source:
            observed.append(self.episode_id)
        return original(self)

    monkeypatch.setattr(ReplayEnv, 'observations', observations)

    def run(name, **kwargs):
        observed.clear()
        teacher = Teacher()
        dest = tmp_path/name
        receipt = distill_dagger_failures(source, dest, teacher, config=ACK, pre_s=.05, post_s=.10, **kwargs)
        assert receipt['episodes_committed'] == 2
        assets = {}
        for output_id in list_episodes(dest):
            marker = ReplayEnv(dest, output_id).marker
            source_start = json.loads(marker['lumine2_distill_json'])['source_start_tick']
            labels = pq.read_table(dest/'signals'/f'{output_id}.parquet', columns=['loss_mask','action_json']).to_pylist()
            assets[source_start] = (digest(dest/'videos'/'screen'/f'{output_id}.mp4'), labels)
        return teacher.calls, assets, observed.copy()

    expected, outputs, opened = run('direct')
    assert opened == [eid, eid]
    if uses_cache:
        assert reads == [] and hash_index.read_bytes() == original_hash_index
    cache_options = dict(frame_disk_cache=db_path, frame_disk_cache_bytes=budget)
    calls, videos, opened = run('cold', **cache_options)
    assert calls == expected and videos == outputs and opened == [eid]
    calls, videos, opened = run('warm', **cache_options)
    assert calls == expected and videos == outputs and opened == []

    disk = DecodedFrameDiskCache(db_path, budget)
    with closing(sqlite3.connect(db_path)) as db, db:
        db.execute('UPDATE rgb_blocks SET payload=? WHERE key=?', (b'bad pixels', disk._key(replay, 0)))
    calls, videos, opened = run('repair', **cache_options)
    assert calls == expected and videos == outputs and opened == [eid]
    assert run('warm-repaired', **cache_options)[2] == []
    assert db_path.stat().st_size <= budget

    reads.clear()
    before = movie.stat()
    with movie.open('r+b') as f:
        byte = f.read(1)
        f.seek(0)
        f.write(bytes([byte[0] ^ 1]))
    os.utime(movie, ns=(before.st_atime_ns, before.st_mtime_ns))
    assert (movie.stat().st_size, movie.stat().st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        run('bad-source', **cache_options)
    assert reads == [movie] and observed == []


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
        frame_cache_path = tmp_path/'frames.sqlite'
        cache_options = ('--response-cache', tmp_path/'teacher.sqlite', '--teacher-revision', 'cli-fixture',
                         '--frame-disk-cache', frame_cache_path, '--frame-disk-cache-mib', '4')
        run=cli('relabel','--source',source,'--output-dir',tmp_path/'cli','--game-name','g',
                '--teacher-url',url,'--ack-teacher-license','--max-episodes','1',*cache_options)
        assert run.returncode==0,run.stderr
        assert json.loads(run.stdout)['episodes_committed']==1 and seen and frame_cache_path.is_file()
        calls = len(seen)
        resume = cli('relabel','--source',source,'--output-dir',tmp_path/'cli','--game-name','g',
                     '--teacher-url',url,'--ack-teacher-license','--max-episodes','1',*cache_options)
        assert resume.returncode == 0, resume.stderr
        recovered = json.loads(resume.stdout)
        assert recovered['completed_window_hits'] == 1 and recovered['episodes_committed'] == 0
        assert len(seen) == calls
        reuse=cli('relabel','--source',source,'--output-dir',tmp_path/'cli_again','--game-name','g',
                  '--teacher-url',url,'--ack-teacher-license','--max-episodes','1',
                  '--reuse-video-from',tmp_path/'cli'/'g',*cache_options)
        assert reuse.returncode==0,reuse.stderr
        summary = json.loads(reuse.stdout)
        assert summary['video_reuse_hits']==1
        assert len(seen) == calls and summary['teacher_queries'] == 0 and summary['teacher_cache_hits'] == calls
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


def test_relabel_retry_reuses_only_committed_windows(source, tmp_path, monkeypatch):
    from legamer.dataset import lumine2_distill as module

    client = OpenAICompatTeacherClient('http://127.0.0.1:1', ACK.teacher_model,
                                       response_cache=tmp_path/'teacher.sqlite', teacher_revision='pinned')
    monkeypatch.setattr(client, '_send', lambda _: {'content': ANSWER})
    output = tmp_path/'out'
    copy = module._copy_episode
    copies = []

    def interrupt(source_root, target, episode):
        copies.append(episode['episode_id'])
        if len(copies) == 2:
            raise OSError('interrupted before marker publication')
        return copy(source_root, target, episode)

    with monkeypatch.context() as scope:
        scope.setattr(module, '_copy_episode', interrupt)
        with pytest.raises(OSError, match='interrupted'):
            distill_relabel(source, output, client, config=ACK)
    assert list_episodes(output) == copies[:1]
    assert len(list((output/'.distill-completed').glob('*.json'))) == 2
    first_assets = {path: digest(path) for path in output.rglob(f'{copies[0]}.*')}
    windows = []
    frames = module._window_ticks

    def traced(replay, *args, **kwargs):
        windows.append(replay.episode_id)
        return frames(replay, *args, **kwargs)

    monkeypatch.setattr(module, '_window_ticks', traced)
    result = distill_relabel(source, output, client, config=ACK)
    assert result['completed_window_hits'] == result['episodes_committed'] == 1
    assert windows == ['normal'] and len(list_episodes(output)) == 2
    assert {path: digest(path) for path in first_assets} == first_assets
    windows.clear()
    result = distill_relabel(source, output, client, config=ACK, max_episodes=1)
    assert result['completed_window_hits'] == 1 and result['episodes_committed'] == 0 and not windows

    path = output/'teacher'/f'{copies[0]}.jsonl'
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError, match='damaged completed distillation window'):
        distill_relabel(source, output, client, config=ACK, max_episodes=1)
    assert len(list_episodes(output)) == 2 and not windows

    write_episode_goals(source, 'failed', [GoalSegment(
        'failed', 200_000_000, 600_000_000, 'new source goal', 'manual_timeline',
    )])
    result = distill_relabel(source, output, client, config=ACK, max_episodes=1)
    assert result['completed_window_hits'] == 0 and result['episodes_committed'] == 1
    assert windows == ['failed']


def test_completed_resume_rechecks_cached_marker_and_output_info(source, tmp_path, monkeypatch):
    import pyarrow as pa
    from legamer.dataset import lumine2_distill as module

    output = tmp_path/'resume_metadata'
    client = OpenAICompatTeacherClient('http://127.0.0.1:1', ACK.teacher_model,
                                       response_cache=tmp_path/'teacher.sqlite', teacher_revision='pinned')
    monkeypatch.setattr(client, '_send', lambda _: {'content': ANSWER})
    assert distill_relabel(source, output, client, config=ACK, max_episodes=1)['episodes_committed'] == 1

    def forbidden(*args, **kwargs):
        pytest.fail('a completed or invalid window must not call the teacher')

    monkeypatch.setattr(client, '_send', forbidden)
    for _ in range(2):  # Populate and then use the output episode catalog.
        result = distill_relabel(source, output, client, config=ACK, max_episodes=1)
        assert result['completed_window_hits'] == 1 and result['episodes_committed'] == 0
    assert (output/'meta/.episode-catalog.sqlite3').is_file()

    info = output/'meta/info.json'
    metadata = info.read_bytes()
    # Warm the in-process info memo, then change valid JSON without changing size or mtime.
    info_digest = module._completion_info_digest(output)
    assert info_digest() == module.digest(info)
    stamp = info.stat()
    revised = metadata.replace(b'"fps":20', b'"fps":21')
    assert revised != metadata and len(revised) == len(metadata)
    info.write_bytes(revised)
    os.utime(info, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    assert info_digest() == module.digest(info)
    with pytest.raises(ValueError, match='damaged completed distillation window'):
        distill_relabel(source, output, client, config=ACK, max_episodes=1)
    info.write_bytes(metadata)

    marker = next((output/'meta/episodes').glob('*.parquet'))
    stamp = marker.stat()
    row = pq.read_table(marker).to_pylist()[0]
    row['meta_json'] += ' '
    pq.write_table(pa.Table.from_pylist([row]), marker)
    os.utime(marker, ns=(stamp.st_atime_ns, stamp.st_mtime_ns))
    with pytest.raises(ValueError, match='damaged completed distillation window'):
        distill_relabel(source, output, client, config=ACK, max_episodes=1)


def test_dagger_completed_window_requires_all_teacher_chunks_and_revision(source, tmp_path, monkeypatch):
    def teacher(revision):
        return OpenAICompatTeacherClient('http://127.0.0.1:1', ACK.teacher_model,
                                          response_cache=tmp_path/'teacher.sqlite', teacher_revision=revision)

    client = teacher('first')
    output = tmp_path/'dagger'
    options = dict(config=ACK, pre_s=.2, post_s=.4)
    attempts = []

    def partial_answer(messages):
        attempts.append(messages)
        return {'content': 'invalid response' if len(attempts) == 1 else ANSWER}

    monkeypatch.setattr(client, '_send', partial_answer)
    first = distill_dagger_failures(source, output, client, **options)
    assert first['episodes_committed'] == 1 and first['failed_queries'] == 1
    assert not list((output/'.distill-completed').glob('*.json'))
    second = distill_dagger_failures(source, output, client, **options)
    assert second['episodes_committed'] == 1 and second['completed_window_hits'] == 0
    count = len(attempts)
    third = distill_dagger_failures(source, output, client, **options)
    assert third['completed_window_hits'] == 1 and third['episodes_committed'] == 0 and len(attempts) == count

    changed = teacher('second')
    monkeypatch.setattr(changed, '_send', lambda _: {'content': ANSWER})
    revision = distill_dagger_failures(source, output, changed, **options)
    assert revision['teacher_queries'] > 0 and revision['completed_window_hits'] == 0
