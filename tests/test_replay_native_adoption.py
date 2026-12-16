import hashlib
import importlib.util
import json
import sys
from types import SimpleNamespace

import numpy as np
import pyarrow as pa
import pytest

from legamer.core.schema import RAW_INPUT_EVENT_KINDS, RawInputEvent
from legamer.dataset import native_event_index as native
from legamer.dataset import replay
from legamer.dataset.raw_event_index import RawEventIndex,raw_event_table


def test_columnar_replay_reuses_event_ranges_and_terminal(monkeypatch):
    raw = RawEventIndex(raw_event_table([
        RawInputEvent('e0','episode',0,10,20,'move',value=[2,3]),
        RawInputEvent('e1','episode',1,120,130,'up',channel='A'),
    ]))
    rows = []
    for i in range(4):
        rows.append(dict(frame_id=f'f{i}',episode_id='episode',stream_id='s',frame_seq=i,video_index=i,
                         capture_ns=i*100,available_ns=i*100+50,target_version=('A','B','A','A')[i],width=768,
                         height=448,profile='ui_client_px',event_begin=min(i,2),event_stop=min(i+1,2)))
    tape = SimpleNamespace(episode_id='episode',marker={'event_count':2},source_kind='live',video={},
                           frames=rows,_input_events=lambda:raw,
                           outcomes=[dict(frame_id=row['frame_id'],task_done=i==1) for i,row in enumerate(rows)])
    validate = replay.ReplayEnv._validate_frame_metadata
    old_starts,old_terminal = validate(tape)
    tape.frames = replay._ArrowRows(pa.Table.from_pylist(rows))
    with monkeypatch.context() as scoped:
        scoped.setattr(replay,'FrameRecord',lambda **kw:pytest.fail('canonical rows should not materialize frame records'))
        starts,terminal = validate(tape)
    assert terminal == old_terminal == 120
    np.testing.assert_array_equal(starts,old_starts)
    tape.frames = replay._ArrowRows(pa.Table.from_pylist([rows[0],dict(rows[1],available_ns=130),*rows[2:]]))
    with pytest.raises(ValueError,match='post-effect'):
        validate(tape)
    tape.frames = replay._ArrowRows(pa.Table.from_pylist(rows))
    tape.outcomes[1]['frame_id'] = b'f1'
    with pytest.raises(ValueError,match='frame/event/outcome FK'):
        validate(tape)


@pytest.mark.parametrize('damage', [
    'null', 'dtype', 'frame_seq', 'video_index', 'height', 'negative_capture',
    'available_before_capture', 'late_event', 'unreferenced', 'event_count',
])
def test_columnar_corruption_matches_scalar(damage):
    events = RawEventIndex(raw_event_table([
        RawInputEvent('e0', 'e', 0, 10, 20, 'move'),
        RawInputEvent('e1', 'e', 1, 110, 120, 'move'),
    ]))
    rows = [
        dict(frame_id=f'f{i}',episode_id='e',stream_id='s',frame_seq=i,video_index=i,
             capture_ns=i*100,available_ns=i*100+50,target_version='t',width=768,height=448,
             profile='ui_client_px',event_begin=min(i,2),event_stop=min(i+1,2))
        for i in range(3)
    ]
    count=2
    if damage == 'null':
        rows[1]['stream_id']=None
    elif damage == 'dtype':
        for row in rows:
            row['width']=float(row['width'])
    elif damage in ('frame_seq','video_index'):
        rows[1][damage]=0
    elif damage == 'height':
        rows[1]['height']=1
    elif damage == 'negative_capture':
        rows[0]['capture_ns']=-1
    elif damage == 'available_before_capture':
        rows[1]['available_ns']=99
    elif damage == 'late_event':
        rows[0]['available_ns']=20
    elif damage == 'unreferenced':
        for row in rows[1:]:
            row['event_begin']=row['event_stop']=1
    else:
        count=3
    table=pa.Table.from_pylist(rows)
    fixture=SimpleNamespace(episode_id='e',marker={'event_count':count},source_kind='live',
                            video={'timing':'non-vfr'},_input_events=lambda:events,
                            outcomes=[dict(frame_id=row['frame_id'],task_done=False) for row in rows])
    validation=replay.ReplayEnv._validate_frame_metadata
    with pytest.raises((TypeError,ValueError)) as scalar:
        fixture.frames=table.to_pylist()
        validation(fixture)
    with pytest.raises(type(scalar.value)) as arrow:
        fixture.frames=replay._ArrowRows(table)
        validation(fixture)
    assert str(arrow.value)==str(scalar.value)


def test_native_kinds_follow_schema_and_crlf_takes_fast_path(tmp_path,monkeypatch):
    if native._library() is None:
        pytest.skip('build Rust event DLL to exercise native conversion')
    records=[dict(event_id=f'e{i}',episode_id='e',sequence=i,occurred_ns=i,available_ns=i,kind=kind)
             for i,kind in enumerate(RAW_INPUT_EVENT_KINDS)]
    content=b'\r\n'.join(json.dumps(record).encode() for record in records)+b'\r\n'
    path=tmp_path/'events.jsonl'
    path.write_bytes(content)
    fingerprint=hashlib.sha256(content).hexdigest()
    expected=replay.ReplayEnv._parse_raw_records(path,fingerprint)
    table=native.native_event_table(path,fingerprint)
    assert table.equals(raw_event_table(expected))
    monkeypatch.setattr(native,'RAW_INPUT_EVENT_KINDS',RAW_INPUT_EVENT_KINDS[:-1])
    assert native.native_event_table(path,fingerprint) is None
    malformed=content.replace(b', "episode_id"', b',\r"episode_id"',1)
    path.write_bytes(malformed)
    assert native.native_event_table(path,hashlib.sha256(malformed).hexdigest()) is None


def test_vfr_fast_path_and_cache_recipe_follow_helper(tmp_path,monkeypatch):
    class ColumnOnly(replay._ArrowRows):
        def __getitem__(self, key):
            pytest.fail('canonical VFR metadata fell back to rows')

    fields = dict(capture_ns=[0,2000],pts=[0,2],time_base_num=[1,1],time_base_den=[1_000_000,1_000_000])
    replay._validate_vfr_timing(ColumnOnly(pa.table(fields)))
    source = replay.Path(replay.__file__).read_text(encoding='utf8')
    sentinel = "    error = 'VFR index/capture timestamp mismatch'"
    assert source.count(sentinel) == 1
    altered = tmp_path/'altered_recipe.py'
    altered.write_text(source.replace(sentinel,sentinel+'  # Changed validator implementation'),encoding='utf8')
    spec = importlib.util.spec_from_file_location('legamer.dataset.altered_recipe',altered)
    module = importlib.util.module_from_spec(spec)
    monkeypatch.setitem(sys.modules,spec.name,module)
    spec.loader.exec_module(module)
    assert module._frame_validation_recipe() != replay._frame_validation_recipe()


@pytest.mark.parametrize('invalid',[b'bad json',b'["x","e",0,0,1,"move","",null,""]',b'\xff',b'{"event_id":"x","episode_id":"e","sequence":0,"occurred_ns":0,"available_ns":1,"kind":"move"}\r '])
def test_native_raw_event_checksum_priority(tmp_path,invalid):
    if native._library() is None:
        pytest.skip('build Rust event DLL to exercise native conversion')
    path = tmp_path/'events.jsonl'
    path.write_bytes(invalid+b'\n')
    valid_hash = hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError,match='checksum'):
        native.native_event_table(path,'0'*64)
    assert native.native_event_table(path,valid_hash) is None


def test_native_cold_cache_splits_batches_and_preserves_values(tmp_path,monkeypatch):
    if native._library() is None:
        pytest.skip('build Rust event DLL to exercise native conversion')
    monkeypatch.setattr(native,'_BLOCK_BYTES',320)
    monkeypatch.setattr(replay,'_RAW_EVENT_CACHE_MIN_BYTES',1)
    events = [dict(event_id=f'e{i}',episode_id='episode',sequence=i,occurred_ns=i*50,
                   available_ns=i*50+1,kind='text',value={'줄':'한글\n글','a':[1.25,None,False]})
              for i in range(24)]
    path = tmp_path/'events.jsonl'
    path.write_bytes('\n'.join(json.dumps(row,ensure_ascii=False) for row in events).encode())
    digest = hashlib.sha256(path.read_bytes()).hexdigest()
    expected = replay.ReplayEnv._parse_raw_records(path,digest)
    historical = replay.ReplayEnv._parse_raw_records
    calls = []
    decode = native._decode_batch
    def tracked(library,payload):
        calls.append(len(payload))
        return decode(library,payload)
    monkeypatch.setattr(native,'_decode_batch',tracked)
    monkeypatch.setattr(replay.ReplayEnv,'_parse_raw_records',
                        staticmethod(lambda *_:pytest.fail('native cache miss must not parse in Python')))
    env = replay.ReplayEnv.__new__(replay.ReplayEnv)
    env.root,env.episode_id = tmp_path,'episode'
    env._raw_asset = lambda:(path,digest)
    env._cached_file_digest = None
    cold = env._load_raw_records(strict=True)
    assert list(cold) == expected and len(calls)>1 and max(calls)<=640
    calls.clear()
    assert list(env._load_raw_records(strict=True))==expected and not calls
    # A single too-large record uses the authoritative compatibility parser.
    monkeypatch.setattr(native,'_BLOCK_BYTES',32)
    monkeypatch.setattr(replay.ReplayEnv,'_parse_raw_records',staticmethod(historical))
    assert native.native_event_table(path,digest) is None
    assert historical(path,digest)==expected
