import json
from pathlib import Path

import numpy as np
import pytest

from legamer.core.audio_clock import sample_timestamp_ns
from legamer.runtime import game_audio
from test_audio_flac import decode, marker


def test_rotated_game_audio_preserves_seams_and_resumes_after_failed_receipt(tmp_path,monkeypatch):
    samples=np.column_stack([np.arange(96,dtype=np.float32)/100,-np.arange(96,dtype=np.float32)/100])
    samples[20,0]=-0.
    origin=900_000_000
    rate=48_000
    # Round up to the first ns in the selected sample's bin.
    def at(i):return origin+(i*1_000_000_000+rate-1)//rate
    folder=tmp_path/'game_audio';folder.mkdir()
    basename='raw-session-'+'a'*32
    parts=folder/(basename+'.parts');parts.mkdir()
    for i,begin in enumerate(range(0,len(samples),16)):
        (parts/f'{i:08d}.pcm').write_bytes(samples[begin:begin+16].tobytes())
    spans=[dict(episode_id=eid,start_ns=at(first),end_ns=at(stop))
           for eid,first,stop in [('first',9,37),('second',37,84),('third',84,95)]]
    for segment in spans:marker(tmp_path,segment['episode_id'])
    job=folder/(basename+'.pending.json')
    job.write_text(json.dumps(dict(format='legamer-game-audio-pending-v2',raw_file=parts.name,pid=42,
                                  origin_ns=origin,activation_begin_ns=origin-1000,activation_end_ns=origin+500,
                                  native_status=dict(frames=96,discontinuities=0,max_clock_error_100ns=17),
                                  clock_basis='wasapi-first-sample-qpc',segments=spans)))
    real=game_audio.write_json_atomic
    def fail_second(path,value):
        if path.name=='second.json':raise OSError('injected receipt failure')
        real(path,value)
    with monkeypatch.context() as patch:
        patch.setattr(game_audio,'write_json_atomic',fail_second)
        with pytest.raises(OSError,match='receipt failure'):game_audio.resume_pending_game_audio(job)
    assert job.is_file() and len(list(parts.glob('*.pcm')))==6
    first=folder/'first.wv';second=folder/'second.wv'
    snapshots={p:p.stat().st_mtime_ns for p in (first,second)}
    # The first clip is complete and the second is a verified recoverable orphan.
    encode=game_audio._encode_float_wavpack
    def only_remaining(source,dest,**kwargs):
        assert dest.stem=='third' and source.name=='00000005.pcm' and kwargs['offset']==32
        return encode(source,dest,**kwargs)
    monkeypatch.setattr(game_audio,'_encode_float_wavpack',only_remaining)
    assert game_audio.resume_pending_game_audio(job)==3
    assert all(p.stat().st_mtime_ns==modified for p,modified in snapshots.items())
    assert not job.exists() and not parts.exists()
    assert decode(first,'float32')+decode(second,'float32')==samples[9:84].tobytes()
    assert decode(folder/'third.wv','float32')==samples[84:95].tobytes()
    first_meta=json.loads(first.with_suffix('.json').read_bytes())
    second_meta=json.loads(second.with_suffix('.json').read_bytes())
    assert first_meta['sample_count']==28 and second_meta['sample_count']==47
    assert first_meta['audio_start_ns']==sample_timestamp_ns(9,origin,rate)
    assert second_meta['audio_start_ns']==sample_timestamp_ns(37,origin,rate)
    assert first_meta['video_end_ns']==second_meta['video_start_ns']==at(37)


def test_cross_part_encode_keeps_originals_and_existing_output_on_short_input(tmp_path):
    from legamer.dataset.video import ffmpeg_path

    first = tmp_path / 'first part.pcm'
    last = tmp_path / 'last part.pcm'
    first.write_bytes(bytes(128))
    last.write_bytes(bytes(64))
    parts = [(first, 0, 16), (last, 16, 32)]
    dest = tmp_path / 'clip.wv'
    dest.write_bytes(b'prior output')

    with pytest.raises(RuntimeError, match='changed the sample count'):
        game_audio._encode_part_span(parts, 4, 30, dest, ffmpeg_path())

    assert first.read_bytes() == bytes(128)
    assert last.read_bytes() == bytes(64)
    assert dest.read_bytes() == b'prior output'
    assert set(tmp_path.iterdir()) == {first, last, dest}
