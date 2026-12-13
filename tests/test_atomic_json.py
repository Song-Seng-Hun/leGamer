"""Failure of a post-processing write must preserve the last complete document."""
import pytest

from legamer.core import atomic_json


@pytest.mark.parametrize('failure', ['serialize', 'replace'])
def test_atomic_json_preserves_previous_file_and_removes_partial(tmp_path, monkeypatch, failure):
    path = tmp_path / 'result.json'
    previous = b'{"status": "complete"}'
    path.write_bytes(previous)
    payload = {'status': '대기'}
    if failure == 'replace':
        def fail_replace(temp, dest):
            assert dest == path
            assert temp.read_text(encoding='utf8') == '{"status": "대기"}'
            raise OSError('replace failed')

        monkeypatch.setattr(atomic_json.os, 'replace', fail_replace)
        expected = OSError
    else:
        payload['score'] = float('nan')
        expected = ValueError

    with pytest.raises(expected):
        atomic_json.write_json_atomic(path, payload)
    assert path.read_bytes() == previous
    assert list(tmp_path.iterdir()) == [path]
