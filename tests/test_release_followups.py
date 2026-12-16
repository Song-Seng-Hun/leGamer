import json
import os
from collections import deque
from pathlib import Path
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
import pytest

from legamer.core.writer_lease import close_writer_lease, open_writer_lease
from legamer.core.deployment import DeploymentContract, LEGACY_SPATIAL_RECIPE
from legamer.core.vision_geometry import CANVAS_HW, LEGACY_SQUARE_HW
from legamer.runtime.async_pipeline import AsyncPipeline
from legamer.runtime.voice_capture import RecordingAudioSidecar
from legamer.ui.recording_storage import pending_capture_usage


def test_deployment_spatial_defaults():
    modern = DeploymentContract()
    assert modern.frame_size == CANVAS_HW
    legacy = DeploymentContract(frame_size=LEGACY_SQUARE_HW)
    assert legacy == DeploymentContract(spatial_recipe=LEGACY_SPATIAL_RECIPE)
    for contract in (legacy, modern):
        contract.require_native()
        assert DeploymentContract.from_dict(contract.to_dict()) == contract
    incompatible = DeploymentContract(frame_size=CANVAS_HW, spatial_recipe=LEGACY_SPATIAL_RECIPE)
    with pytest.raises(ValueError, match='spatial recipe mismatch'):
        DeploymentContract.from_dict(incompatible.to_dict()).require_native()
    with pytest.raises(ValueError, match='explicit spatial fields'):
        DeploymentContract.from_dict(dict(legacy.to_dict(), spatial_recipe=None))


def test_invalid_tuning_tray_exits_before_recorder(tmp_path):
    pytest.importorskip('PySide6')
    repo = Path(__file__).resolve().parents[1]
    profile = tmp_path / 'invalid.json'
    profile.write_text('{"preview_pool_ms": 20}')
    output = tmp_path / 'recordings'
    env = dict(os.environ, QT_QPA_PLATFORM='offscreen', LEGAMER_TEST_NO_OS_INPUT='1',
               LEGAMER_RUNTIME_TUNING=str(profile))
    result = subprocess.run(
        [sys.executable, '-B', str(repo/'scripts/legamer_tray.py'), '--demo-hud',
         '--output-dir', str(output)], env=env, capture_output=True, timeout=30)
    assert result.returncode == 2, result.stderr
    assert b'preview_pool_ms' in result.stderr
    assert not output.exists()


def test_stop_retry_never_drains_a_forcibly_stopped_writer():
    roles = []
    class Process:
        alive = True
        exitcode = None
        def is_alive(self):
            return self.alive
        def join(self, timeout):
            pass
        def terminate(self):
            roles.append('terminate')
        def kill(self):
            roles.append('kill')

    runtime = AsyncPipeline.__new__(AsyncPipeline)
    proc = Process()
    closed = []
    runtime.closed = False
    runtime._terminated = set()
    runtime._killed = set()
    runtime.stop_event = SimpleNamespace(set=lambda: None)
    runtime.config = SimpleNamespace(join_timeout_s=0)
    runtime.processes = {'model': proc}
    runtime.slots = [SimpleNamespace(close=lambda *, unlink: closed.append(unlink))]
    runtime.events = SimpleNamespace(close=lambda: closed.append('queue'), join_thread=lambda: None)
    runtime._drain = lambda: pytest.fail('forced queue must not be drained')
    runtime.counters = [0, 0, 0, 0]
    runtime.history = deque()
    runtime.shared_names = ('slot',)
    runtime.cleanup_ack = SimpleNamespace(is_set=lambda: False)

    with pytest.raises(RuntimeError, match='shared memory retained: model'):
        runtime.stop()
    assert closed == []
    runtime.config.join_timeout_s = 10
    proc.alive, proc.exitcode = False, -9
    receipt = runtime.stop()
    assert runtime.stop() is receipt
    assert roles == ['terminate', 'kill'] and closed == [True, 'queue']
    assert receipt['terminated'] == receipt['killed'] == ['model']


def test_pending_capture_usage_counts_only_raw_files(tmp_path):
    for parent, data in [(tmp_path, b'123'), (tmp_path/'game', b'4567')]:
        spool = parent/'.pending'/'episode'/'frames.rgb'
        spool.parent.mkdir(parents=True)
        spool.write_bytes(data)
    (tmp_path/'.pending'/'metadata-only').mkdir()
    background = tmp_path/'unrelated'/'backup'/'.pending'/'episode'
    background.mkdir(parents=True)
    (background/'frames.rgb').write_bytes(b'ignore')
    assert pending_capture_usage(tmp_path) == (2, 7)
    assert pending_capture_usage(tmp_path/'missing') == (0, 0)
    assert (tmp_path/'.pending'/'episode'/'frames.rgb').read_bytes() == b'123'


@pytest.mark.parametrize('matches', [True, False])
def test_mic_orphan_sidecar_recovery(tmp_path, matches):
    sf = pytest.importorskip('soundfile')
    samples = np.arange(32,dtype='<i2')
    marker = tmp_path/'meta/episodes/e.parquet'
    marker.parent.mkdir(parents=True)
    marker.touch()
    spool = tmp_path/'mic.pcm'
    spool.write_bytes(samples.tobytes())
    orphan = tmp_path/'audio/e.flac'
    orphan.parent.mkdir()
    sf.write(orphan, samples if matches else -samples, 16000, subtype='PCM_16')
    baseline = orphan.read_bytes()
    mic = RecordingAudioSidecar.__new__(RecordingAudioSidecar)
    mic.path, mic.closed, mic.thread, mic.error = spool, False, None, None
    mic.origin_ns, mic.frames, mic.episode_exports = 0, len(samples), []
    crop = dict(start_ns=0, end_ns=2_000_000)
    with pytest.raises(ValueError, match='already committed'):
        mic.commit(tmp_path, 'e', replay=False, **crop)
    if matches:
        assert mic.commit(tmp_path, 'e', replay=True, **crop) == orphan
        assert json.loads(orphan.with_suffix('.json').read_text())['frames'] == len(samples)
        assert mic.commit(tmp_path, 'e', replay=True, **crop) == orphan
        assert len(mic.episode_exports) == 1
    else:
        with pytest.raises(ValueError, match='PCM does not match'):
            mic.commit(tmp_path, 'e', replay=True, **crop)
        assert not orphan.with_suffix('.json').exists()
    assert orphan.read_bytes() == baseline and spool.read_bytes() == samples.tobytes()


def test_writer_lease_excludes_process_then_releases_after_exit(tmp_path):
    source = Path(__file__).resolve().parents[1]/'src'
    lock = tmp_path/'.writer.lock'
    code = ('import os,sys; sys.path.insert(0,sys.argv[1]); '
            'from legamer.core.writer_lease import open_writer_lease; '
            'fd=open_writer_lease(sys.argv[2]); print("ready",flush=True); sys.stdin.readline(); os._exit(7)')
    with subprocess.Popen([sys.executable,'-I','-B','-c',code,str(source),str(lock)],
                          stdin=subprocess.PIPE,stdout=subprocess.PIPE) as child:
        try:
            assert child.stdout.readline().strip() == b'ready'
            with pytest.raises(FileExistsError):
                open_writer_lease(lock)
            result, _ = child.communicate(b'go\n', timeout=15)
            assert child.returncode == 7, result
        finally:
            if child.poll() is None:
                child.kill()
    assert lock.exists() == (os.name != 'nt')
    fd = open_writer_lease(lock)
    close_writer_lease(lock, fd)


def test_dagger_manual_summary_suppresses_automatic_loss(tmp_path):
    from legamer.dataset import feedback, lumine2_distill

    eid = 'e'
    marker = tmp_path/'meta/episodes/e.parquet'
    marker.parent.mkdir(parents=True)
    marker.touch()
    output = tmp_path/'output'
    auto = feedback.FeedbackEvent(eid, 300_000_000, 'auto_grade', -1., outcome='loss', window_ms=100, event_tag='failure')
    human = feedback.FeedbackEvent(eid, 400_000_000, 'posthoc', 1., outcome='win', event_tag='episode_summary')
    def windows(events):
        feedback.write_episode_feedback(tmp_path, eid, events)
        return lumine2_distill._dagger_windows(
            tmp_path, eid, 20, 0, output, None, reward_threshold=0., pre_s=.1, post_s=.15)[0]
    assert windows([auto])
    assert windows([auto, human]) == []
