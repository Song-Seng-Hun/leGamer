"""Recorded video context is causal and excludes evaluator-only fields."""
import base64
from test_step12b_lumine2_distill import source as replay_source
from legamer.dataset.dialogue_context import RecordedDialogueContext

def test_real_video_context_only_prior_frames_actions_and_no_outcomes(replay_source):
    from legamer.dataset.replay import ReplayEnv
    env=ReplayEnv(replay_source,'failed');t=env.frames[6]['available_ns']
    context=RecordedDialogueContext(replay_source)('failed',t)
    assert context and all(v<=t for v in context['frame_times'])
    assert all(v['available_ns']<=t for v in context['actions'])
    assert base64.b64decode(context['image_url'].split(',',1)[1]).startswith(b'\x89PNG')
    assert not any(k in context for k in ('outcomes','reward','target','state_json'))
    assert RecordedDialogueContext(replay_source)('failed',env.frames[-1]['available_ns']+2_000_000_000) is None


def test_context_time_window_preserves_ties_event_cap_and_redaction(tmp_path):
    from types import SimpleNamespace
    import hashlib
    import io
    import numpy as np
    from PIL import Image

    tick = 4_000_000_000
    first = tick - 2_000_000_000
    earlier = tick - 500_000_000
    earlier_tie = [first - 1, first, earlier, earlier, tick, tick + 1]
    frames = [dict(available_ns=t, capture_ns=t, video_index=i)
              for i, t in enumerate(earlier_tie)]
    raw = [
        SimpleNamespace(available_ns=t, occurred_ns=t, kind='text' if i == 130 else 'key',
                        channel=i, value=f'event-{i}')
        for i, t in enumerate([first - 1, first] + [tick] * 130 + [tick + 1])
    ]
    images = [np.full((3, 4, 4), i, dtype=np.uint8) for i in range(len(frames))]
    context = RecordedDialogueContext(tmp_path)
    context.sources['e'] = SimpleNamespace(
        frames=frames, raw=raw, indexed_video=True,
        indexed_images=lambda start, stop: images[start:stop],
    )
    result = context('e', tick)
    assert result['frame_times'] == [earlier, tick]
    expected = Image.new('RGB', (8, 4))
    expected.paste((3, 3, 3), (0, 0, 4, 4))
    expected.paste((4, 4, 4), (4, 0, 8, 4))
    buffer = io.BytesIO()
    expected.save(buffer, format='PNG')
    assert result['image_sha256'] == hashlib.sha256(buffer.getvalue()).hexdigest()
    assert result['action_events_total'] == 131 and result['actions_truncated']
    assert result['actions'] == [
        dict(available_ns=tick, kind=e.kind, channel=e.channel,
             value=None if e.kind == 'text' else e.value)
        for e in raw[4:132]
    ]
    edge = context('e', first)
    assert edge['action_events_total'] == 2 and not edge['actions_truncated']
    assert context('e', tick + 1_000_000_002) is None


def test_vfr_context_matches_sequential_and_keeps_frame_verification(tmp_path, monkeypatch):
    import pytest
    from legamer.capture.session import CaptureSession
    from legamer.dataset.replay import ReplayEnv
    from test_step3 import FakeBackend, FakeClock, FakeObserver

    clock = FakeClock()

    class MovingBackend(FakeBackend):
        def capture_client(self, state):
            image = super().capture_client(state)
            image[:, :16, :16] = self.captures * 8
            return image

    with CaptureSession(tmp_path, 123, backend=MovingBackend(clock), clock=clock,
                        observer=FakeObserver()) as capture:
        for i in range(24):
            clock.t += 40_000_000 + (i % 3) * 13_000_000
            assert capture.poll()
        eid = capture.segment.episode_id

    replay = ReplayEnv(tmp_path, eid)
    assert replay.indexed_video
    context = RecordedDialogueContext(tmp_path)
    context.sources[eid] = replay
    ticks = [replay.frames[i]['available_ns'] for i in (0, 23)]
    with monkeypatch.context() as patch:
        patch.setattr(replay, 'indexed_video', False)
        expected = [context(eid, tick) for tick in ticks]
    assert [len(row['frame_times']) for row in expected] == [1, 2]
    assert expected[-1]['actions']

    calls = []
    indexed_images = replay.indexed_images

    def tracked_range(start, stop):
        calls.append((start, stop))
        return indexed_images(start, stop)

    def reject_sequential():
        pytest.fail('indexed context must not start the sequential decoder')

    monkeypatch.setattr(replay, 'indexed_images', tracked_range)
    monkeypatch.setattr(replay, 'observations', reject_sequential)
    assert [context(eid, tick) for tick in ticks] == expected
    assert calls[0] == (0, 1)
    assert 0 < calls[1][0] < calls[1][1] == 24

    replay.frames[23]['decoded_image_sha256'] = '0' * 64
    with pytest.raises(ValueError, match='decoded frame checksum mismatch'):
        context(eid, ticks[-1])
