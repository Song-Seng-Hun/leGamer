from contextlib import closing
import hashlib
import json
import os
import sqlite3

import pyarrow as pa

from legamer.dataset import aligned_label_cache as arrow
from legamer.dataset.decoded_frame_disk_cache import DecodedFrameDiskCache
from legamer.tools import stt_decode_index, stt_vad_cache


def test_arrow_keeps_recent_entries_without_touching_reads(tmp_path, monkeypatch):
    monkeypatch.setattr(arrow, '_DIRECTORY_ENTRIES', 3)
    monkeypatch.setattr(arrow, '_RECHECK_WRITES', 1)
    table = pa.table({'value': [4, 5]})
    key = b'k'*32
    folder = tmp_path/'cache'
    for index in range(9):
        assert arrow.load_or_compile(folder, str(index), key, lambda: table).equals(table)
        os.utime(folder/f'{index}.arrow', ns=(index + 1, index + 1))
    assert {p.stem for p in folder.glob('*.arrow')} == {'6', '7', '8'}
    file = folder/'6.arrow'
    before = file.stat().st_mtime_ns
    assert arrow.load_or_compile(folder, '6', key).equals(table)
    assert file.stat().st_mtime_ns == before
    assert arrow.load_or_compile(folder, '0', key) is None
    assert arrow.load_or_compile(folder, '0', key, lambda: table).equals(table)


def test_arrow_byte_pressure_and_oversized_entry_return(tmp_path, monkeypatch):
    monkeypatch.setattr(arrow, '_ENTRY_BYTES', 4096)
    monkeypatch.setattr(arrow, '_DIRECTORY_BYTES', 9000)
    monkeypatch.setattr(arrow, '_RECHECK_WRITES', 1)
    folder = tmp_path/'cache'
    key = b'k'*32
    table = pa.table({'value': [b'0'*2200]})
    for index in range(10):
        assert arrow.load_or_compile(folder, str(index), key, lambda: table).equals(table)
    assert sum(path.stat().st_size for path in folder.glob('*.arrow')) <= 9000
    large = pa.table({'value': [b'0'*5000]})
    assert arrow.load_or_compile(folder, 'oversized', key, lambda: large).equals(large)
    assert not (folder/'oversized.arrow').exists()


def test_stt_raw_legacy_pressure_latest_alias_and_no_duplicate_write(tmp_path, monkeypatch):
    limit = 128 * 1024
    monkeypatch.setattr(stt_decode_index, '_CACHE_BYTES', limit)
    index = stt_decode_index.DecodeIndex(tmp_path)
    old_key = b'a'*32
    payload = b'["legacy"]'
    with closing(sqlite3.connect(index.path)) as db, db:
        db.execute('CREATE TABLE decode_rows (key BLOB PRIMARY KEY, payload BLOB, checksum BLOB) WITHOUT ROWID')
        db.execute('CREATE TABLE source_ranges (alias BLOB PRIMARY KEY, pcm_key BLOB, checksum BLOB) WITHOUT ROWID')
        db.execute('INSERT INTO decode_rows VALUES (?,?,?)', (old_key, payload, hashlib.sha256(old_key+payload).digest()))
    assert index.read(key=old_key) == ['legacy']
    assert index.store(old_key, payload)
    for i in range(70):
        key = i.to_bytes(32, 'big')
        alias = b'X'+key[1:]
        value = [str(i)*2000]
        raw = json.dumps(value).encode()
        assert index.store(key, raw)
        index.publish([(alias, key)])
    assert index.read(alias=alias) == value
    assert index.read(key=old_key) is None
    assert index.path.stat().st_size <= limit
    stamp = index.path.stat().st_mtime_ns
    assert index.read(key=key) == value
    assert index.store(key, raw)
    index.publish([(alias, key)])
    assert index.path.stat().st_mtime_ns == stamp


def test_vad_pressure_prioritizes_recent_and_identical_writes_are_clean(tmp_path, monkeypatch):
    limit = 96 * 1024
    monkeypatch.setattr(stt_vad_cache, '_CACHE_BYTES', limit)
    path = tmp_path/'vad.sqlite3'
    with stt_vad_cache.vad_cache_session(path) as (lookup, write, _):
        for i in range(60):
            source = str(i)
            key = i.to_bytes(32, 'big')
            payload = key*190
            write('scores_v1', 'scores', source, key, payload)
        assert lookup('scores_v1', 'scores', str(59), key)[0] == payload
        assert lookup('scores_v1', 'scores', '0', bytes(32)) is None
        stamp = path.stat().st_mtime_ns
        write('scores_v1', 'scores', source, key, payload)
        assert path.stat().st_mtime_ns == stamp
    assert path.stat().st_size <= limit


def test_vad_scores_and_spans_do_not_evict_validated_transcripts(tmp_path, monkeypatch):
    limit = 96 * 1024
    monkeypatch.setattr(stt_vad_cache, '_CACHE_BYTES', limit)
    path = tmp_path/'vad.sqlite3'
    with stt_vad_cache.vad_cache_session(path, pair_scores=True) as (lookup, write, _):
        key = b'key'
        write('validated_stt_v1', 'proof', 'transcript', key, b'verified')
        write('spans_v1', 'payload', 'existing-spans', key, b'existing')
        for i in range(12):
            write('scores_v1', 'scores', str(i), key, b'x' * (12 * 1024))
        assert lookup('spans_v1', 'payload', 'existing-spans', key)[0] == b'existing'
        for i in range(12):
            write('spans_v1', 'payload', 'paired-spans-' + str(i), key, b's' * (12 * 1024))
        assert lookup('validated_stt_v1', 'proof', 'transcript', key)[0] == b'verified'
        assert lookup('spans_v1', 'payload', 'paired-spans-11', key) is not None
    assert path.stat().st_size <= limit


def test_frame_disk_identical_payload_does_not_rewrite_or_age_entry(tmp_path):
    path = tmp_path/'rgb.sqlite3'
    cache = DecodedFrameDiskCache(path)
    cache._write_many(((b'first', b'abc'), (b'second', b'def')))
    stamp = path.stat().st_mtime_ns
    cache._write(b'first', b'abc')
    assert path.stat().st_mtime_ns == stamp
    with closing(sqlite3.connect(path)) as db:
        assert db.execute('SELECT key FROM rgb_blocks ORDER BY rowid').fetchall() == [(b'first',), (b'second',)]
    cache._write(b'first', b'repaired')
    assert cache._read(b'first') == b'repaired'
