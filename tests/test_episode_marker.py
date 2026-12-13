"""A finalized marker is shared across replay, STT and microphone recovery."""
import json

import pyarrow as pa
import pyarrow.parquet as pq
import pytest

from legamer.dataset.replay import _read_marker, _read_marker_with_digest
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.tools.stt_batch import _marker
from test_step9g_voice_goals import FakeAudioSource


@pytest.mark.parametrize('invalid', ('extra_row', 'episode_id', 'finalized'))
def test_malformed_marker_rejected_before_audio_export(tmp_path, invalid):
    path = tmp_path / 'meta/episodes/clip.parquet'
    path.parent.mkdir(parents=True)
    row = dict(episode_id='clip', finalized=True, meta_json=json.dumps(dict(start_ns=500_000_000, end_ns=1_000_000_000)))
    rows = {
        'extra_row': [row, row],
        'episode_id': [dict(row, episode_id='different')],
        'finalized': [dict(row, finalized=False)],
    }[invalid]
    pq.write_table(pa.Table.from_pylist(rows), path)
    with pytest.raises(ValueError, match='invalid episode commit marker'):
        _read_marker(path)
    with pytest.raises(ValueError, match='invalid committed episode marker'):
        _marker(tmp_path, 'clip')
    assert _marker(tmp_path, 'clip', dry_run=True) is None
    audio = RecordingAudioSidecar(FakeAudioSource(), spool_dir=tmp_path/'spool', clock=lambda: 0, background=False)
    try:
        audio.pump()
        with pytest.raises(ValueError, match='invalid episode commit marker'):
            audio.commit(tmp_path, 'clip', replay=True)
        assert not (tmp_path / 'audio').exists()
        assert audio.path.is_file()

        pq.write_table(pa.Table.from_pylist([row]), path)
        assert _read_marker_with_digest(path)[0] == row
        assert _marker(tmp_path, 'clip') == json.loads(row['meta_json'])
        dest = audio.commit(tmp_path, 'clip', replay=True)
        result = json.loads(dest.with_suffix('.json').read_text(encoding='utf-8'))
        assert (result['audio_start_ns'], result['frames']) == (500_000_000, 8000)
    finally:
        audio.discard()
