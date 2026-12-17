from importlib.util import module_from_spec, spec_from_file_location
import sys

import numpy as np
import pytest

from legamer.dataset.dialogue_augmentation import read_augmentation_run, run_augmentation
from legamer.dataset.lumine2_distill import OpenAICompatTeacherClient, _ask, _stats
from legamer.dataset.teacher_response_cache import ResponseCacheBlocked, TeacherResponseCache
from test_dialogue_augmentation import Fake, profiles, source


def test_response_cache_reports_growth_keeps_hits_and_stops_distill_miss(tmp_path, monkeypatch):
    path = tmp_path/'teacher.sqlite3'
    args = ('http://127.0.0.1:1/v1', 'fake')
    options = dict(response_cache=path, teacher_revision='pinned')
    first = OpenAICompatTeacherClient(*args, **options)
    calls = []

    def answer(messages):
        calls.append(messages)
        return {'content': '{"steps":[{},{},{},{}]}'}

    def ask(teacher, goal):
        return _ask(teacher, np.zeros((8, 8, 3), dtype=np.uint8), goal, (False,)*112,
                    {'mode': 'relabel', 'tick': 0}, stats, cache=teacher.response_cache)

    monkeypatch.setattr(first, '_send', answer)
    stats = _stats(tmp_path)
    expected = ask(first, 'cached')
    assert expected[0] is not None
    initial = first.response_cache.storage_report()
    assert initial['growth_bytes'] == initial['bytes'] > 0
    assert initial['limit_bytes'] == 512 * 1024**2
    capped = OpenAICompatTeacherClient(*args, **options, response_cache_max_bytes=initial['bytes'])
    monkeypatch.setattr(capped, '_send', answer)
    assert ask(capped, 'cached') == expected
    with pytest.raises(ResponseCacheBlocked):
        ask(capped, 'new')
    assert ask(capped, 'cached') == expected
    assert stats['teacher_queries'] == len(calls) == 1
    report = capped.response_cache.storage_report()
    assert report['bytes'] == report['limit_bytes'] == initial['bytes']
    assert report['growth_bytes'] == report['skipped_writes'] == 0 and report['blocked']


def test_dialogue_pauses_before_model_and_resumes_with_same_journal(tmp_path):
    dataset = source(tmp_path/'data')
    run = tmp_path/'run'
    cache = tmp_path/'dialogue.sqlite3'
    cfg = profiles(tmp_path)
    fake = Fake()
    report = {}
    options = dict(model='fake', terms_ref='test', max_requests=7, text_response_cache=cache,
                   model_revision='pinned', storage_report=report)
    paused = run_augmentation(dataset, run, cfg, fake, response_cache_max_bytes=32 * 1024, **options)
    assert paused['status'] == 'response_cache_blocked' and not fake.calls
    assert read_augmentation_run(run) == paused
    assert report['text']['blocked'] and report['text']['bytes'] == 0 and not cache.exists()
    complete = run_augmentation(dataset, run, cfg, fake, **options)
    assert report['text']['limit_bytes'] == 512 * 1024**2
    assert complete['status'] == 'complete' and fake.calls
    assert report['text']['growth_bytes'] > 0 and not report['text']['blocked']
    original_calls = len(fake.calls)
    assert run_augmentation(dataset, run, cfg, fake, response_cache_max_bytes=1, **options) == complete
    assert len(fake.calls) == original_calls and report['text']['growth_bytes'] == 0


def test_deployment_revision_is_fetched_before_response_cache_reuse(tmp_path):
    from http.server import BaseHTTPRequestHandler, HTTPServer
    from threading import Thread
    import json
    from legamer.dataset.teacher_response_cache import (
        DeploymentRevisionChanged, deployment_revision, verify_deployment_revision,
    )

    revision = ['version-1']
    requests = []

    class Handler(BaseHTTPRequestHandler):
        def do_GET(self):
            requests.append(self.path)
            self.send_response(200)
            self.end_headers()
            self.wfile.write(json.dumps({'revision': revision[0]}).encode())

        def log_message(self, *_):
            pass

    with HTTPServer(('127.0.0.1', 0), Handler) as server:
        thread = Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            url = f'http://127.0.0.1:{server.server_port}/v1'
            options = dict(response_cache=tmp_path/'teacher.sqlite', teacher_revision='manual',
                           teacher_revision_path='/revision')
            first = OpenAICompatTeacherClient(url, 'same-name', **options).response_cache
            key = first.request_key('same-input')
            first.write(key, {'answer': 'old'})
            repeat = OpenAICompatTeacherClient(url, 'same-name', **options).response_cache
            assert repeat.read(repeat.request_key('same-input')) == {'answer': 'old'}
            revision[0] = 'version-2'
            with pytest.raises(DeploymentRevisionChanged, match='changed during the request'):
                verify_deployment_revision(url, repeat.revision, '/revision')
            second = OpenAICompatTeacherClient(url, 'same-name', **options).response_cache
            assert second.read(second.request_key('same-input')) is None
            assert second.read(key) == {'answer': 'old'}
            with pytest.raises(ValueError, match='same|configured model server'):
                deployment_revision(url, 'manual', '//different-host/revision')
            revision[0] = None
            with pytest.raises(ValueError, match='verify deployed'):
                OpenAICompatTeacherClient(url, 'same-name', **options)
            assert requests == ['/revision'] * 5
        finally:
            server.shutdown()
            thread.join()


def test_reserved_buffer_flushes_when_pending_answers_need_capacity(tmp_path):
    path = tmp_path/'responses.sqlite'
    cache = TeacherResponseCache(path, 'pinned', max_bytes=96 * 1024)
    with cache.buffered_session(reserve_bytes=32 * 1024) as (lookup, store, reserve):
        reserve()
        store('first', {'answer': 'one'})
        assert lookup('first') == {'answer': 'one'}
        assert not path.exists()
        reserve()
        assert path.is_file() and not cache.blocked
        store('second', {'answer': 'two'})
    assert cache.read('first') == {'answer': 'one'}
    assert cache.read('second') == {'answer': 'two'}


def test_capped_write_reports_failure_and_preserves_old_response(tmp_path):
    path = tmp_path/'responses.sqlite'
    old = TeacherResponseCache(path, 'pinned')
    old.write('old', {'answer': 'retained'})
    size = path.stat().st_size
    capped = TeacherResponseCache(path, 'pinned', max_bytes=size)
    capped.write('large', {'answer': 'a' * (size * 3)})
    assert capped.read('large') is None and capped.read('old') == {'answer': 'retained'}
    report = capped.storage_report()
    assert report['bytes'] == size and report['growth_bytes'] == 0 and report['skipped_writes'] == 1
