import json
import os
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from legamer.runtime import game_audio
from legamer.runtime.native_game_audio import pcm_parts
from test_audio_flac import decode,marker


@pytest.mark.parametrize('mode', ['same_session', 'changed', 'restart', 'unsupported'])
def test_closed_part_reclaim_needs_verified_media_and_preserves_stopped_tail(tmp_path,monkeypatch,mode):
    track=game_audio.ProcessGameAudio.__new__(game_audio.ProcessGameAudio)
    track.root=tmp_path.resolve();track.folder=track.root/'game_audio';track.folder.mkdir()
    track.path=track.folder/('raw-session-'+'a'*32+'.parts');track.path.mkdir()
    track.job_path=track.path.with_suffix('.pending.json')
    track._part_bytes=128;track.ffmpeg=game_audio.ffmpeg_path();track.pid=42
    track.clock_owner=SimpleNamespace(origin_ticks=0,frequency=10_000_000)
    track.origin_ns=1_000_000_000;track.activation_begin_ns=track.origin_ns-10_000
    track.activation_end_ns=track.origin_ns+10_000;track.clock_basis='wasapi-first-sample-qpc'
    track.native=True;track.closed=False;track.finalization_started=False;track._live_executor=None
    track.native_status=None;track.source_error=None
    track._live_output_hashes = {}
    monkeypatch.setattr(game_audio, '_on_local_ntfs', lambda _: mode != 'unsupported')
    samples=(np.arange(120,dtype='<f4')/100).reshape(60,2)
    for i in range(2):(track.path/f'{i:08}.pcm').write_bytes(samples[i*16:(i+1)*16].tobytes())
    writable=track.path/'00000002.writing';writable.write_bytes(samples[32:48].tobytes())
    (track.path/'clock.txt').write_text('10000000\n')
    def at(i):return track.origin_ns+(i*1_000_000_000+47_999)//48_000
    spans=[(eid,at(first),at(last)) for eid,first,last in [('a',2,25),('b',28,46),('c',49,59)]]
    for eid,_,_ in spans:marker(track.root,eid)

    with monkeypatch.context() as patch:
        def fail(*args,**kwargs):raise ValueError('injected PCM verification failure')
        patch.setattr(game_audio,'_verify_existing',fail)
        with pytest.raises(ValueError,match='verification failure'):track._export_live(spans[:1])
    assert (track.path/'00000000.pcm').is_file() and not track.path.with_suffix('.live.json').exists()
    if mode == 'changed':
        stamps = iter(('before', 'after'))
        with monkeypatch.context() as patch:
            patch.setattr(game_audio, 'archive_stamp', lambda _: next(stamps))
            with pytest.raises(ValueError, match='output changed during verification'):
                track._export_live(spans[:1])
        assert (track.path/'00000000.pcm').is_file() and not track.path.with_suffix('.live.json').exists()
        assert not track._live_output_hashes
    assert not track._export_live(spans[:2])
    ledger=track.path.with_suffix('.live.json')
    assert json.loads(ledger.read_bytes())['head']==1 and not (track.path/'00000000.pcm').exists()
    scans = []
    with monkeypatch.context() as patch:
        def count_parts(*args, **kwargs):
            scans.append(1)
            return pcm_parts(*args, **kwargs)

        patch.setattr(game_audio, 'pcm_parts', count_parts)
        assert not track._export_live(spans[:2])
        assert not track._export_live(spans[:2])
    assert scans == [1] and not (track.folder/'b.wv').exists() and writable.exists()
    writable.rename(writable.with_suffix('.pcm'))
    if mode == 'same_session':
        older_part = track.path/'00000001.pcm'
        originals = older_part.read_bytes()
        saved_ledger = ledger.read_bytes()
        older_part.write_bytes(originals[:-1])
        with pytest.raises(ValueError, match='invalid game PCM part length'):
            track._export_live(spans[:2])
        assert ledger.read_bytes() == saved_ledger and not (track.folder/'b.wv').exists()
        assert writable.with_suffix('.pcm').exists()
        older_part.write_bytes(originals)
    assert not track._export_live(spans[:2])
    assert json.loads(ledger.read_bytes())['head']==2 and (track.path/'00000002.pcm').exists()
    assert pcm_parts(track.path,start_index=2,part_bytes=128)[1]==48
    (track.path/'00000003.pcm').write_bytes(samples[48:].tobytes())
    track.native_status=dict(frames=60,discontinuities=0,max_clock_error_100ns=10)
    track.closed=True
    first_out=track.folder/'a.wv';mtime=first_out.stat().st_mtime_ns
    track.prepare_finalization(spans)
    reads = []
    hash_file = game_audio._sha256

    def counted(path):
        reads.append(path.name)
        return hash_file(path)

    monkeypatch.setattr(game_audio, '_sha256', counted)
    if mode == 'changed':
        payload = first_out.read_bytes()
        stat = first_out.stat()
        first_out.write_bytes(bytes([payload[0] ^ 1]) + payload[1:])
        os.utime(first_out, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        with pytest.raises(ValueError, match='reclaimed game audio output or receipt changed'):
            track.finalize(spans)
        assert reads == ['a.wv'] and track.job_path.is_file() and track.path.is_dir()
        first_out.write_bytes(payload)
        os.utime(first_out, ns=(stat.st_atime_ns, stat.st_mtime_ns))
        reads.clear()

    if mode == 'restart':
        count = game_audio.resume_pending_game_audio(track.job_path, ffmpeg=track.ffmpeg)
    else:
        count = track.finalize(spans)
        assert not track._live_output_hashes
    expected_reads = {'same_session': ['c.wv'], 'changed': ['a.wv', 'c.wv'],
                      'restart': ['a.wv', 'b.wv', 'c.wv'], 'unsupported': ['a.wv', 'b.wv', 'c.wv']}
    assert reads == expected_reads[mode]
    assert count==3 and first_out.stat().st_mtime_ns==mtime
    assert not track.path.exists() and not ledger.exists() and not track.job_path.exists()
    for eid,first,last in [('a',2,25),('b',28,46),('c',49,59)]:
        assert decode(track.folder/f'{eid}.wv','float32')==samples[first:last].tobytes()
