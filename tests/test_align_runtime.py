"""ALIGN1 actual record/policy/fake actuator and spawn startup authority boundaries."""
from dataclasses import asdict, replace
from pathlib import Path
import json,os,time
import pytest
from legamer.core.deployment import DeploymentContract,ActuatorSnapshot,format_goal
from legamer.core.action import ActionState,ActionChunk,ActionStep,MotionSpec
from legamer.runtime.async_pipeline import AsyncPipeline,AsyncConfig,BackendSpec
from test_temporal_runtime import FakeCapture


SQUARE_RECIPE = dict(frame_size=(256,256),spatial_recipe='full-target-bilinear-square-v1')


@pytest.mark.parametrize('contract', [
    DeploymentContract(),
    DeploymentContract.for_capture(
        'monitor', action_profile='game_raw_counts',
        motion=MotionSpec('GAME_RAW_COUNTS', 'raw_count', (8192, 4096.5), 'raw-counts:게임'),
        capability_limits=(False,) * 112, frame_size=(448, 768),
        spatial_recipe='aspect-letterbox-448x768-v1', recording_encoding='lossless_rgb', recording_crf=0,
    ),
])
def test_deployment_dict_matches_persisted_json(contract):
    legacy_json = json.dumps(asdict(contract))
    exported = contract.to_dict()
    assert json.dumps(exported) == legacy_json
    assert DeploymentContract.from_dict(exported) == contract
    assert isinstance(exported['frame_size'], list)
    assert isinstance(exported['capability_limits'], list)
    assert isinstance(exported['motion']['axis_range'], list)
    exported['frame_size'][0] = 1
    exported['capability_limits'][0] = not exported['capability_limits'][0]
    exported['motion']['axis_range'][0] = 0
    assert contract.to_dict() == json.loads(legacy_json)


class AlignCapture(FakeCapture):
    def __init__(self,deployment_contract=None):super().__init__()

class AlignPolicy:
    def __init__(self,audit='',deployment_contract=None,action_format='action-v2',action_profile='ui_client_px',policy_checkpoint=None,valid=True):
        self.audit=audit;self.action_format=action_format;self.deployment_contract=DeploymentContract.from_dict(deployment_contract);self.validated_artifact=valid
    def prewarm(self,sample):
        assert type(sample['state']) is ActionState and len(sample['state'].held)==112
        assert sample['state'].cursor_uv[0]==100/1919 and sample['state_valid'] is True
        assert 0<sample['state_sampled_ns']<=time.monotonic_ns()
        Path(self.audit).write_text(json.dumps(dict(prewarmed_ns=time.monotonic_ns(),sampled_ns=sample['state_sampled_ns'])))
    def predict_chunk(self,sample,*,commit_prefix):
        return ActionChunk('align',tuple(ActionStep(str(i),i*50) for i in range(commit_prefix)),commit_prefix)
    def close(self):pass

class AlignActuator:
    def __init__(self,audit,deployment_contract=None,allow_os_input=False,learned_artifact_ready=False):
        assert not allow_os_input or learned_artifact_ready
        time.sleep(.12);self.audit=audit;Path(audit).write_text('constructed')
    def state(self):return ActionState(width=1920,height=1080,cursor_uv=(100/1919,100/1079),supported=DeploymentContract().capability_limits)
    def execute_step(self,*a,**kw):return True
    def submit_plan(self,*a,**kw):return True
    def tick(self):return True
    def stop(self,reason):pass
    def close(self):return True


def specs(tmp_path,*,armed=False,valid=True):
    c=DeploymentContract();artifact=tmp_path/'artifact';artifact.write_text('fake protected loader boundary')
    return c,BackendSpec('test_align_runtime:AlignCapture',{}),BackendSpec('test_align_runtime:AlignPolicy',dict(audit=str(tmp_path/'model'),action_format='action-v2',action_profile='ui_client_px',policy_checkpoint=str(artifact),valid=valid)),BackendSpec('test_align_runtime:AlignActuator',dict(audit=str(tmp_path/'actuator'),allow_os_input=armed))


def test_spawn_slow112_state_before_prewarm_and_invalid_artifact_before_actuator(tmp_path):
    for armed,valid in ((False,True),(True,False)):
        folder=tmp_path/str(armed);folder.mkdir();c,cap,model,act=specs(folder,armed=armed,valid=valid)
        runtime=AsyncPipeline(cap,model,act,config=AsyncConfig(deployment_contract=c.to_dict()))
        try:
            runtime.start()
            if valid:
                assert runtime.ready.wait(10),'prewarm readiness timeout'
                runtime.wait(.3)
            else:
                assert runtime.stop_event.wait(10),'invalid artifact was not rejected'
        finally:result=runtime.stop()
        if valid:
            proof=json.loads((folder/'model').read_text());assert proof['sampled_ns']<=proof['prewarmed_ns']
            assert result['inferences']>0 and result['cleanup_confirmed']
        else:
            assert not (folder/'actuator').exists() and not (folder/'model').exists()
            assert any(e.get('role')=='model' and e.get('kind')=='error' for e in result['events'])


def _write_state_history(slot, snapshots):
    from legamer.runtime.async_pipeline import _publish_state

    try:
        for snapshot in snapshots:
            _publish_state(slot, snapshot)
    finally:
        slot.close()


def test_builtin_platon_state_history_capacity_roundtrip_and_cleanup():
    from multiprocessing.shared_memory import SharedMemory
    from legamer.runtime.async_backends import HNetPolicyBackend, SafeActuatorBackend
    from legamer.runtime.async_pipeline import _publish_state, _read_state

    contract = DeploymentContract()
    config = AsyncConfig(deployment_contract=contract.to_dict())
    capture = BackendSpec(AlignCapture)
    policy = BackendSpec('legamer.runtime.async_backends:HNetPolicyBackend',
                         dict(architecture='unified_platon', action_format='action-v2'))
    actuator = BackendSpec(SafeActuatorBackend)
    compact = AsyncPipeline(capture, policy, actuator, config=config)
    custom = AsyncPipeline(capture, BackendSpec(AlignPolicy, policy.kwargs), actuator, config=config)
    legacy = AsyncPipeline(capture, BackendSpec(HNetPolicyBackend, dict(policy.kwargs, architecture='unified_haru')),
                           actuator, config=config)
    child = None
    try:
        slot, generic_slot, legacy_slot = (pipeline.slots[2] for pipeline in (compact, custom, legacy))
        assert slot.history == generic_slot.history == legacy_slot.history == 160
        assert slot.capacity == 8192 and generic_slot.capacity == legacy_slot.capacity == 16384
        assert generic_slot._attach().size - slot._attach().size == 160 * 8192
        state = ActionState(cursor_uv=(0.12345678901234567, 0.9876543210123456),
                              width=2147483647, height=2147483647, dt=0.12345678901234567,
                              last_executed=(-1.7976931348623157e308, -1.7976931348623157e308, -1.))
        step = ActionStep('3', 150, dx=-1.7976931348623157e308, dy=-1.7976931348623157e308,
                            commands=(3,) * 112, wheel_y=-1)
        start = time.monotonic_ns() - 1_000_000_000
        snapshots = [ActuatorSnapshot(state, start + i, i % 2 == 0, step, (.49999999999999994, -.5))
                     for i in range(170)]
        child = compact.context.Process(target=_write_state_history, args=(slot, snapshots))
        child.start()
        child.join(15)
        assert child.exitcode == 0
        assert _read_state(slot, at_ns=start + 9) is None
        assert _read_state(slot, at_ns=start + 10) == snapshots[10]
        assert _read_state(slot, at_ns=start + 15) == snapshots[15]
        assert _read_state(slot) == snapshots[-1]
        long_step = ActionStep('custom-' + 'a' * 9000, 50)
        wide_snapshot = ActuatorSnapshot(state, start, True, long_step)
        _publish_state(generic_slot, wide_snapshot)
        assert _read_state(generic_slot) == wide_snapshot
    finally:
        if child is not None and child.is_alive():
            child.terminate()
            child.join(5)
        for pipeline in (compact, custom, legacy):
            pipeline.stop()
            for name in pipeline.shared_names:
                with pytest.raises(FileNotFoundError):
                    SharedMemory(name=name)


def test_native_prearm_refusals_and_observed_cursor_seed(monkeypatch,tmp_path):
    from legamer.runtime.async_backends import SafeActuatorBackend
    from legamer.capture.backend import WindowState
    binding=dict(hwnd=123,pid=42,geometry=[1920,1080,50,70],obs_id='host',lease_until_ms=time.monotonic_ns()//1_000_000+10000,action_format='action-v2')
    class Backend:
        state=WindowState(123,42,width=1920,height=1080,origin_x=50,origin_y=70,cursor_x=150,cursor_y=170,cursor_visible=True)
        def status(self,hwnd):return self.state
    monkeypatch.setattr('legamer.capture.backend.Win32Backend',Backend)
    with pytest.raises(ValueError,match='artifact readiness'):SafeActuatorBackend(binding,allow_os_input=True)
    wide=DeploymentContract(motion=MotionSpec(axis_range=(768.,448.)))
    with pytest.raises(ValueError,match='deployment binding mismatch'):
        SafeActuatorBackend(dict(binding,axis_range=(256.,256.)),deployment_contract=wide.to_dict())
    backend=SafeActuatorBackend(binding,deployment_contract=wide.to_dict())
    assert backend.binding.axis_range==(768.,448.)
    try:
        assert backend.controller.cursor==(100,100) and backend.state().cursor_uv==(100/1919,100/1079) and not any(backend.state().owned)
        owner=backend.controller.backend;before=backend.controller.core.snapshot()
        owner.state=replace(owner.state,cursor_x=250,cursor_visible=False)
        hidden=backend.state();assert not hidden.cursor_visible and not hidden.cursor_position_valid
        owner.state=replace(owner.state,cursor_visible=True)
        assert backend.state().cursor_uv==(200/1919,100/1079)
        assert backend.controller.core.snapshot().held==before.held and backend.controller.core.snapshot().owned==before.owned
        owner.state=replace(owner.state,width=1900)
        with pytest.raises(ValueError,match='geometry'):backend.state()
        owner.state=replace(owner.state,width=1920)
    finally:backend.close()
    c,cap,model,act=specs(tmp_path,armed=True);Path(model.kwargs['policy_checkpoint']).unlink()
    with pytest.raises(ValueError,match='policy_checkpoint'):AsyncPipeline(cap,model,act,config=AsyncConfig(deployment_contract=c.to_dict()))
    for bad in (replace(c,capture_target='monitor',view_transform='monitor-full-v1'),replace(c,frame_size=(128,128)),replace(c,action_profile='game_raw_counts',motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:fake'))):
        with pytest.raises(ValueError):bad.require_native()
    for key,value in (('action_format','action-v1'),('action_profile','game_raw_counts'),('motion',dict(motion_profile='UI_PIXEL',motion_unit='physical_px',axis_range=[128.,256.],coordinate_transform_id='client-physical:identity-v1'))):
        kw=dict(model.kwargs);kw[key]=value
        with pytest.raises(ValueError):AsyncPipeline(cap,BackendSpec(model.factory,kw),replace(act,kwargs=dict(act.kwargs,allow_os_input=False)),config=AsyncConfig(deployment_contract=c.to_dict()))


def test_aligned_training_tick_cache_preserves_mixed_sampling(tmp_path, monkeypatch):
    import numpy as np
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.capture.session import CaptureSession
    from legamer.core.action_timing import LatencyReplay
    from legamer.dataset.mixed import MixedGameDataset
    from legamer.dataset.window import LeGamerWindowDataset
    from test_step3 import FakeBackend, FakeClock

    clock = FakeClock()
    backend = FakeBackend(clock)
    observer = BufferedInputObserver(123, backend, clock, state_reader=lambda:([False]*112,[True]*112),
                                     action_format='action-v2')
    with CaptureSession(tmp_path, 123, backend=backend, clock=clock, observer=observer,
                        action_format='action-v2', deployment_contract=DeploymentContract(**SQUARE_RECIPE).to_dict(),
                        segment_max_frames=100) as capture:
        origin = clock.t
        for tick in range(32):
            clock.t = origin + tick*50_000_000
            if tick in (4, 9, 16, 23):
                observer.emit('move', value=(5., .3))
            capture.poll()

    def load(seed, ratio, latency=None):
        def window(root, info, inputs):
            return LeGamerWindowDataset(root, split='train', action_format='action-v2', frame_stack=4,
                                        _dataset_info=info, _episode_inputs=inputs,
                                        _executable_suffix=latency is not None, latency_replay=latency)

        return MixedGameDataset({'paint': tmp_path}, keep_idle_ratio=ratio, seed=seed, action_format='action-v2',
                                _training_index=True, _window_split='train', _window_factory=window)

    def matches(actual, expected):
        assert actual.games == expected.games
        assert actual.stats == expected.stats
        a, b = np.random.default_rng(91), np.random.default_rng(91)
        assert [actual.sample(a) for _ in range(12)] == [expected.sample(b) for _ in range(12)]
        for source, target in zip(actual.games['paint'][:3], expected.games['paint'][:3], strict=True):
            samples = []
            for dataset, ref in ((actual, source), (expected, target)):
                ds = dataset._windows['paint']
                indexed = ds.tick_lookup[(ref.episode_id, ref.tick_index)]
                samples.append(ds[indexed])
            current, old = samples
            for name in ('frame_ids', 'state', 'target_steps', 'action_anchor_ns'):
                assert current[name] == old[name]
            for name in ('action_loss_mask', 'images'):
                np.testing.assert_array_equal(current[name], old[name])

    settings = ((19, .4, None), (71, .7, None), (19, .4, LatencyReplay(25, 25)))
    with monkeypatch.context() as patch:
        patch.setattr(LeGamerWindowDataset, '_cached_training_candidates', lambda *_: None)
        expected = [load(*args) for args in settings]

    assert expected[0].stats['paint']['active'] > 0 and expected[0].stats['paint']['idle_total'] > 0
    matches(load(*settings[0]), expected[0])
    (cache,) = (tmp_path/'.aligned-label-cache').glob('*.training-ticks.arrow')
    standard_key = cache.read_bytes()[:32]
    with monkeypatch.context() as patch:
        def unexpected(*_):
            pytest.fail('reclassified cached training ticks')
        patch.setattr(LeGamerWindowDataset, '_aligned_training_rows', unexpected)
        matches(load(*settings[0]), expected[0])
        matches(load(*settings[1]), expected[1])

    matches(load(*settings[2]), expected[2])
    assert cache.read_bytes()[:32] != standard_key
    cache.write_bytes(b'corrupt')
    matches(load(*settings[2]), expected[2])


    class UncachedReplay(LatencyReplay):
        pass

    def schedule(mixed):
        return mixed._windows['paint']

    uncached = load(19, .4, UncachedReplay(25, 25))
    schedule_file, = (tmp_path/'.aligned-label-cache').glob('*.latency-schedule.arrow')
    previous_key = schedule_file.read_bytes()[:32]

    def same_schedule(actual, reference):
        matches(actual, reference)
        for eid, item in schedule(actual).episodes.items():
            old = schedule(reference).episodes[eid]
            assert item['ticks'] == old['ticks']
            assert item['state_boundaries'] == old['state_boundaries']
            np.testing.assert_array_equal(item['replay_action_windows'], old['replay_action_windows'])

    with monkeypatch.context() as patch:
        def unexpected(*args, **kwargs):
            pytest.fail('rebuilt a cached latency schedule')
        patch.setattr(LatencyReplay, 'arrivals', unexpected)
        patch.setattr(LatencyReplay, 'windows_for_arrivals', unexpected)
        same_schedule(load(*settings[2]), uncached)

    moved = LatencyReplay(65, 65)
    reference = load(19, .4, UncachedReplay(65, 65))
    same_schedule(load(19, .4, moved), reference)
    assert schedule_file.read_bytes()[:32] != previous_key
    schedule_file.write_bytes(b'broken')
    same_schedule(load(19, .4, moved), reference)

    eid = next(iter(schedule(reference).episodes))
    raw = tmp_path/'raw/events'/f'{eid}.jsonl'
    raw.write_bytes(raw.read_bytes() + b' ')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        load(19, .4, moved)


def test_raw_v2_mask_cache_preserves_samples_and_source_checks(tmp_path, monkeypatch):
    from hashlib import sha256
    import numpy as np
    import pyarrow as pa
    import pyarrow.parquet as pq
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.capture.session import CaptureSession
    from legamer.dataset import window
    from test_step3 import FakeClock, FakeBackend

    clock = FakeClock()
    backend = FakeBackend(clock)
    observer = BufferedInputObserver(123, backend, clock, state_reader=lambda: ([False]*112, [True]*112),
                                    action_format='action-v2')
    with CaptureSession(tmp_path,123,backend=backend,clock=clock,observer=observer,
                        action_format='action-v2') as capture:
        for i in range(8):
            if i in (1, 3):
                observer.emit('down' if i == 1 else 'up', 'W')
            capture.poll()
            clock.t += 50_000_000
    options = dict(split='train', action_format='action-v2', frame_stack=1, seed=38)
    direct = window.LeGamerWindowDataset(tmp_path, **options)
    eid, = direct.episode_ids
    cache = tmp_path/'.aligned-label-cache'/f'{eid}.raw-v2-masks.arrow'
    assert not cache.exists()
    monkeypatch.setattr(window, '_RAW_ACTION_MASK_CACHE_MIN_ROWS', 1)
    cold = window.LeGamerWindowDataset(tmp_path, **options)
    assert cache.exists()
    with monkeypatch.context() as gate:
        def reject_pack(*args, **kwargs):
            pytest.fail('repacked validated source masks')
        gate.setattr(window, '_pack_action_window_masks', reject_pack)
        warm = window.LeGamerWindowDataset(tmp_path, **options)
    assert list(warm.index) == list(direct.index)
    for other in (cold, warm):
        np.testing.assert_array_equal(other.episodes[eid]['packed_masks'], direct.episodes[eid]['packed_masks'])
        for a, b in zip(other.load_chunk(range(len(other))), direct.load_chunk(range(len(direct))), strict=True):
            assert a['state'] == b['state'] and a['target_steps'] == b['target_steps']
            np.testing.assert_array_equal(a['action_loss_mask'], b['action_loss_mask'])
            np.testing.assert_array_equal(a['images'], b['images'])

    original_key = cache.read_bytes()[:32]
    cache.write_bytes(b'broken')
    recovered = window.LeGamerWindowDataset(tmp_path, **options)
    np.testing.assert_array_equal(recovered.episodes[eid]['packed_masks'], direct.episodes[eid]['packed_masks'])
    assert cache.read_bytes()[:32] == original_key

    signal = tmp_path/'signals'/f'{eid}.parquet'
    saved = signal.read_bytes()
    signal.write_bytes(saved + b'broken')
    with pytest.raises(ValueError, match='asset checksum/path mismatch'):
        window.LeGamerWindowDataset(tmp_path, **options)
    signal.write_bytes(saved)
    table = pq.read_table(signal)
    labeler = table.schema.get_field_index('labeler_version')
    new = table.set_column(labeler, table.schema.field(labeler), pa.array(['invalid']*len(table)))
    pq.write_table(new, signal)
    marker = tmp_path/'meta/episodes'/f'{eid}.parquet'
    meta = pq.read_table(marker)
    assets = json.loads(meta['assets_json'][0].as_py())
    assets[f'signals/{eid}.parquet'] = sha256(signal.read_bytes()).hexdigest()
    field = meta.schema.get_field_index('assets_json')
    pq.write_table(meta.set_column(field, meta.schema.field(field), pa.array([json.dumps(assets)])), marker)
    with pytest.raises(ValueError, match='Action window label contract mismatch'):
        window.LeGamerWindowDataset(tmp_path, **options)


def test_recorded_v2_h264_recipe_to_policy_codec_and_fake_actuator(tmp_path, monkeypatch):
    import numpy as np
    import torch
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.dataset.window import LeGamerWindowDataset
    from legamer.core.codec import encode_chunk,decode_chunk
    from test_step3 import FakeClock,FakeBackend
    from test_action_head import make_policy
    from test_action_execution import setup
    from legamer.runtime.async_backends import SafeActuatorBackend
    c=DeploymentContract(**SQUARE_RECIPE);clock=FakeClock();b=FakeBackend(clock)
    observer=BufferedInputObserver(123,b,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
    with CaptureSession(tmp_path,123,backend=b,clock=clock,observer=observer,action_format='action-v2',goal_text='press W',deployment_contract=c.to_dict(),segment_max_frames=100) as capture:
        origin=clock.t;capture.poll();clock.t=origin+60_000_000;observer.emit('move',value=(5.,.3));observer.emit('down','W');capture.poll()
        for at in (110,130,210,260):clock.t=origin+at*1000000;capture.poll()
    data=LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2',frame_stack=4)
    eid = data.episode_ids[0]
    cache_path = tmp_path / '.aligned-label-cache' / f'{eid}.arrow'
    assert cache_path.is_file()
    import pyarrow as pa
    from legamer.dataset import window as window_module

    with pa.ipc.open_file(pa.BufferReader(cache_path.read_bytes()[64:])) as cached:
        table = cached.read_all()
        assert table['held_before'].type == table['supported'].type == pa.binary(14)
        assert table['packed_action'].type == pa.binary(window_module._ALIGNED_ACTION.size)
        assert pa.types.is_dictionary(table['compiler_config_id'].type)

    projection = cache_path.with_name(f'{eid}.aligned-signal-decisions.arrow')
    assert projection.is_file()
    signal_path = tmp_path / 'signals' / f'{eid}.parquet'
    original_signal = signal_path.read_bytes()
    with monkeypatch.context() as patch:
        def unexpected_compile(*args, **kwargs):
            pytest.fail('warm aligned label cache recompiled or parsed the original signals')

        patch.setattr(window_module, 'iter_window_labels', unexpected_compile)
        patch.setattr(window_module._VerifiedSignalAsset, 'read', unexpected_compile)
        warm = LeGamerWindowDataset(tmp_path, split='train', action_format='action-v2', frame_stack=4)
        try:
            signal_path.write_bytes(original_signal + b'changed')
            with pytest.raises(ValueError, match='asset checksum/path mismatch'):
                LeGamerWindowDataset(tmp_path, split='train', action_format='action-v2', frame_stack=4)
        finally:
            signal_path.write_bytes(original_signal)

    warm_receipt = projection.read_bytes()
    projection.write_bytes(b'corrupt receipt')
    repaired = LeGamerWindowDataset(tmp_path, split='train', action_format='action-v2', frame_stack=4)
    assert repaired.index == data.index and projection.read_bytes() == warm_receipt
    assert warm.index == data.index
    warm_view, warm_masks, warm_times = warm.episodes[eid]['aligned']
    cold_view, cold_masks, cold_times = data.episodes[eid]['aligned']
    assert warm_view.table.equals(cold_view.table)
    np.testing.assert_array_equal(warm_masks, cold_masks)
    np.testing.assert_array_equal(warm_times, cold_times)
    del warm

    # A corrupted cache must rebuild. A batch of one also isolates nullable fields.
    cache_path.write_bytes(b'corrupt cache')
    raw = tmp_path / 'raw' / 'events' / f'{eid}.jsonl'
    original_raw = raw.read_bytes()
    try:
        raw.write_bytes(original_raw + b' ')
        with pytest.raises(ValueError, match='asset checksum/path mismatch'):
            LeGamerWindowDataset(tmp_path, split='train', action_format='action-v2', frame_stack=4)
    finally:
        raw.write_bytes(original_raw)
    monkeypatch.setattr('legamer.dataset.window._ALIGNED_LABEL_BATCH_ROWS', 1)
    batched = LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2',frame_stack=4)
    assert batched.index == data.index
    actual, actual_masks, actual_times = batched.episodes[eid]['aligned']
    expected, expected_masks, expected_times = data.episodes[eid]['aligned']
    assert actual.table.to_pylist() == expected.table.to_pylist()
    np.testing.assert_array_equal(actual_masks, expected_masks)
    np.testing.assert_array_equal(actual_times, expected_times)
    del batched
    episode = data.episodes[eid]
    assert episode['packed_masks'] is None
    compact = episode['aligned'][0].table['compiler_config_id']
    assert compact.type.value_type == episode['signals'].table['compiler_config_id'].type
    signal_path = tmp_path / 'signals' / f'{eid}.parquet'
    original = signal_path.read_bytes()
    try:
        signal_path.write_bytes(original + b'changed')
        # Training can read its verified aligned rows without reopening labels.
        assert data.load_chunk([0])[0]['action_format'] == 'action-v2'
        with pytest.raises(ValueError, match='asset checksum/path mismatch'):
            _ = episode['signals'][0]
    finally:
        signal_path.write_bytes(original)
    positions = episode['cursor_indices']
    candidates = [i for i, position in enumerate(positions) if position >= 0]
    distinct = [i for i in candidates if i == candidates[0] or positions[i] != positions[i - 1]]
    assert len(distinct) < len(candidates)
    assert [tick for _, tick in data.index] == distinct
    assert [row['tick_index'] for row in data.training_signal_rows(eid)] == distinct
    clips = data.load_chunk(range(len(data)))
    anchors = [sample['action_anchor_ns'] for sample in clips]
    assert all(a < b for a, b in zip(anchors, anchors[1:]))
    assert episode['image_index'] is None
    frame_id = clips[0]['frame_ids'][-1]
    np.testing.assert_array_equal(data.frame_image(eid, frame_id), clips[0]['images'][-1])
    assert frame_id in episode['image_index']
    # Two publications fall between fixed ticks. The live reader can consume
    # the first of them, even though the fixed-grid dataset never sees it.
    from legamer.core.action_timing import LatencyReplay
    replayed = LeGamerWindowDataset(tmp_path, split='train', action_format='action-v2',
                                   frame_stack=4, _executable_suffix=True,
                                   latency_replay=LatencyReplay(25, 25))
    frames = replayed.episodes[eid]['frame_records']
    assert frames[2].available_ns not in anchors
    samples = replayed.load_chunk(range(len(replayed)))
    sample_by_anchor = {item['action_anchor_ns']: item for item in samples}
    assert list(sample_by_anchor) == [frames[i].available_ns for i in (0, 1, 2, 3, 4, 5)]
    early = sample_by_anchor[frames[2].available_ns]
    assert early['frame_ids'][-1] == frames[2].frame_id and early['first_executable_action'] == 1
    s=next(data[i] for i in range(len(data)) if data[i]['action_loss_mask'].any())
    assert s['goal_source']=='user' and s['goal_text'].startswith('[USER]')
    assert not any(s['state'].supported) and s['ownership_observed'] is False
    info=json.loads((tmp_path/'meta/info.json').read_text());assert info['video_profile']=='h264_yuv420p' and info['crf']==20
    p=make_policy().eval();p.bind_deployment_contract(c)
    with torch.no_grad():
        d=p.action.decoder;d.xy_head.weight.zero_();d.xy_head.bias.fill_(-20);d.xy_head.bias[40]=20;d.residual_head.weight.zero_();d.residual_head.bias.copy_(torch.tensor([5.,.3]));d.channel_head.weight.zero_();d.channel_head.bias.view(112,4).fill_(-20);d.channel_head.bias.view(112,4)[:,0]=20
        chunk=p.predict_chunk(s,commit_prefix=1)
    chunk=decode_chunk(encode_chunk(chunk));assert chunk.steps[0].dx==5.
    controller,*_=setup()
    try:
        a=object.__new__(SafeActuatorBackend);a.controller=controller;a.binding=controller.binding
        assert a.execute_step(chunk.steps[0],chunk,start_ms=0) and controller.tick() and controller.cursor[0]==85
    finally:controller.close()
    p.training_capabilities=c.capability_limits;p.successful_updates=1;payload=p.checkpoint_payload()
    restored=make_policy();restored.bind_deployment_contract(c);restored.load_policy_checkpoint(payload);assert restored.artifact_verified
    p.training_capabilities=(False,)+(True,)*111
    with pytest.raises(ValueError,match='equal deployment'):p.checkpoint_payload()
    p.training_capabilities=(False,)*112
    with pytest.raises(ValueError,match='equal deployment'):p.checkpoint_payload()
    forged=dict(payload,metadata=dict(payload['metadata'],training_capabilities=[False]+[True]*111))
    with pytest.raises(ValueError,match='equal deployment'):restored.load_policy_checkpoint(forged)
    wrong=replace(c,capture_target='monitor',view_transform='monitor-full-v1');restored.bind_deployment_contract(wrong);assert not restored.artifact_verified
    with pytest.raises(ValueError):restored.load_policy_checkpoint(payload)
    legacy=make_policy();legacy.training_capabilities=c.capability_limits;old=legacy.checkpoint_payload();old['metadata'].pop('deployment_contract');old['metadata'].pop('successful_updates')
    with pytest.raises(ValueError):p.load_policy_checkpoint(old)
    legacy.load_policy_checkpoint(old);assert not legacy.artifact_verified
    assert format_goal('[SELF] think')==('[SELF] think','self')
    assert format_goal('instruction','sys2')[0].startswith('[SYS2]')


@pytest.mark.parametrize('target',['window','active_window','monitor'])
def test_v2_tray_controller_and_cli_expose_same_recording_contract(tmp_path,target,monkeypatch):
    from legamer.ui.state import SessionController
    from legamer.capture.input_observer import BufferedInputObserver
    from test_step3 import FakeClock
    from legamer.core.vision_geometry import CANVAS_HW,RECIPE
    import numpy as np
    from legamer.dataset.window import LeGamerWindowDataset
    from test_step10b_tray_input_mic import MonitorFake
    from test_active_window_target import Windows
    clock=FakeClock();window=Windows(clock);monitor=MonitorFake(clock);observers=[]
    window.current=123
    window.rows[123] = replace(window.rows[123], cursor_x=40, cursor_y=50, cursor_visible=True)
    motion=MotionSpec(axis_range=(768.,768.))
    recipe=dict(frame_size=CANVAS_HW,spatial_recipe=RECIPE,motion=motion)
    for backend in (window,monitor):
        capture=backend.capture_client
        backend.spatial_recipe=RECIPE
        backend.capture_client=lambda state,capture=capture: np.pad(capture(state),((0,0),(96,96),(256,256)))
    monitor_video=target=='monitor'
    if target=='window':
        old_info=tmp_path/'meta'/'info.json'
        old_info.parent.mkdir()
        old_bytes=json.dumps(dict(action_format='action-v2',deployment_contract=DeploymentContract.for_capture('monitor',**recipe).to_dict()))
        old_info.write_text(old_bytes,encoding='utf8')
    def factory(handle,backend,clock,*,enabled,monitor_mode,action_format):
        assert action_format=='action-v2'
        assert monitor_mode is monitor_video
        assert backend is (monitor if monitor_video else window)
        observer=BufferedInputObserver(handle,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format=action_format)
        observer.start=lambda:None;observers.append(observer);return observer
    ctrl=SessionController(tmp_path,backend=window,monitor_backend=monitor,clock_factory=lambda:clock,capture_input=True,observer_factory=factory,action_format='action-v2',motion=motion)
    if target=='window':ctrl.select_target(123)
    if target=='active_window':ctrl.select_active_window()
    ctrl.start()
    try:
        assert ctrl.snapshot()['target_kind']==target
        assert (ctrl.snapshot()['recording_monitor_area'] is not None) is monitor_video
        origin=clock.t;ctrl.poll();clock.t=origin+60000000;observers[0].emit('down','W');ctrl.poll()
        for at in (110,160,210):
            window.rows[123] = replace(window.rows[123], cursor_visible=at != 110)
            clock.t=origin+at*1000000;ctrl.poll()
    finally:ctrl.stop()
    if target=='window':
        assert old_info.read_text(encoding='utf8')==old_bytes
        tmp_path=tmp_path/'window-client'
    data=LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2',frame_stack=4)
    assert data.deployment_contract==DeploymentContract.for_capture('monitor' if monitor_video else 'window_client',**recipe)
    if not monitor_video:data.deployment_contract.require_native()
    from legamer.dataset import ReplayEnv,list_episodes
    marker=json.loads(ReplayEnv(tmp_path,list_episodes(tmp_path)[0]).marker['capture_json'])
    assert marker.get('capture_target','window_client')==data.deployment_contract.capture_target
    if not monitor_video:
        assert any(ep['state_boundaries'] for ep in data.episodes.values())
    for (eid, tick), sample in zip(data.index, data.load_chunk(range(len(data))), strict=True):
        ep = data.episodes[eid]
        available_ns = ep['frame_records'][ep['cursor_indices'][tick]].available_ns
        assert sample['action_anchor_ns'] == sample['decision_ns'] == available_ns
        if not monitor_video:
            assert sample['state'].cursor_position_valid
            if tick in ep['state_boundaries']:
                assert sample['discontinuity'] and sample['state'].dt == .05
        for index, step in enumerate(sample['target_steps']):
            assert step.offset_ms == 50 * index
    import subprocess,sys
    root=Path(__file__).resolve().parents[1]
    if target=='window':
        import runpy
        import torch
        from legamer.adapters.hnets import HNetBCPolicy
        from legamer.adapters.trainer import MixedGameTrainer

        class WidePolicy(torch.nn.Module):
            architecture='unified_platon'
            action_format='action-v2'
            frame_size=CANVAS_HW
            frame_stack=4
            horizon=4
            def __init__(self,contract):
                super().__init__()
                self.lm=torch.nn.Linear(1,1)
                self.action=torch.nn.Linear(1,1)
                self.deployment_contract=contract
                self.motion=contract.motion
            def checkpoint_metadata(self,capabilities):
                assert capabilities==self.deployment_contract.capability_limits

        def build_policy(_,**kwargs):
            assert kwargs['motion'] is None
            if os.name == 'nt':
                assert kwargs['_offline_lm_hash_cache'] == tmp_path/'legamer'
            contract=DeploymentContract.from_dict(kwargs['deployment_contract'])
            assert contract==data.deployment_contract and contract.motion.axis_range==(768.,768.)
            return WidePolicy(contract)

        checked=[]
        disk_cache=tmp_path/'frame-cache.sqlite'
        def check_save(self,path):
            dataset = self.datasets[tmp_path.name]
            assert dataset.motion==self.policy.motion
            assert dataset.frame_disk_cache.path == disk_cache and dataset.frame_disk_cache.budget == 8*1024**2
            checked.append(path)
            return path

        monkeypatch.setenv('LOCALAPPDATA', str(tmp_path))
        monkeypatch.setattr(HNetBCPolicy,'from_checkpoint',build_policy)
        monkeypatch.setattr(MixedGameTrainer,'save_checkpoint',check_save)
        report=tmp_path/'policy.pt'
        cli=root/'scripts'/'train_step9c_multigame.py'
        monkeypatch.setattr(sys,'argv',[str(cli),'--data-root',str(tmp_path),'--checkpoint','unused',
            '--output',str(report),'--architecture','unified_platon','--action-format','action-v2',
            '--device','cpu','--steps','0','--keep-idle-ratio','1',
            '--frame-disk-cache',str(disk_cache),'--frame-disk-cache-mib','8'])
        runpy.run_path(str(cli),run_name='__main__')
        assert checked==[report]
    for script in ('record_window.py','legamer_tray.py'):
        result=subprocess.run([sys.executable,'-B',str(root/'scripts'/script),'--help'],capture_output=True,text=True)
        assert result.returncode==0 and '--action-format' not in result.stdout


@pytest.mark.parametrize('axes', [None, [], [8192, 4096], [0, 256]])
def test_runtime_motion_configuration_matches_model_input(tmp_path, monkeypatch, axes):
    from dataclasses import asdict
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_backends import HNetPolicyBackend

    contract, capture, policy, actuator = specs(tmp_path)
    config = None if axes is None else {'axis_range': axes} if axes else {}

    def inspect_motion(*args, motion, **kwargs):
        assert asdict(motion) == asdict(contract.motion)
        raise LookupError('reached model boundary')

    monkeypatch.setattr(HNetBCPolicy, 'from_checkpoint', inspect_motion)
    policy = replace(policy, kwargs=dict(policy.kwargs, motion=config))
    if axes == [0, 256]:
        with pytest.raises(ValueError):
            AsyncPipeline(capture, policy, actuator, config=AsyncConfig(deployment_contract=contract.to_dict()))
        with pytest.raises(ValueError):
            HNetPolicyBackend('fake', device='cpu', motion=config)
        return

    if axes:
        contract = replace(contract, motion=MotionSpec(axis_range=tuple(axes)))
    runtime = AsyncPipeline(capture, policy, actuator, config=AsyncConfig(deployment_contract=contract.to_dict()))
    try:
        with pytest.raises(LookupError, match='reached model boundary'):
            HNetPolicyBackend('fake', device='cpu', motion=runtime.specs['model'].kwargs['motion'],
                action_format='action-v2',deployment_contract=runtime.specs['model'].kwargs['deployment_contract'])
    finally:
        runtime.stop()


def test_cuda_debug_diagnostic_preserves_caller_and_legacy_missing_state(monkeypatch):
    from legamer.runtime.async_backends import HNetPolicyBackend
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_pipeline import SharedLatest,_read_state
    import multiprocessing as mp,os
    def reject(*a,**kw):raise RuntimeError('stop before any CUDA use')
    monkeypatch.setattr(HNetBCPolicy,'from_checkpoint',reject);monkeypatch.setenv('CUDA_LAUNCH_BLOCKING','1')
    with pytest.warns(RuntimeWarning,match='CUDA_LAUNCH_BLOCKING=1'):
        with pytest.raises(RuntimeError,match='stop before'):HNetPolicyBackend('fake',device='cuda')
    assert os.environ['CUDA_LAUNCH_BLOCKING']=='1'
    slot=SharedLatest(65536,mp.get_context('spawn'))
    try:
        assert _read_state(slot) is None
        from dataclasses import asdict
        slot.write(json.dumps(dict(state=asdict(ActionState()))).encode())
        with pytest.raises(ValueError,match='timestamped'):_read_state(slot)
    finally:slot.close(unlink=True)


def test_supported_authority_is_not_a_neural_input():
    import torch
    from test_action_head import make_policy
    p=make_policy().eval();central=torch.randn(1,33,p.action.cfg.d_center)
    off=ActionState();on=replace(off,supported=DeploymentContract().capability_limits)
    with torch.no_grad():
        d=p.action.decoder;d.channel_head.weight.zero_();bias=d.channel_head.bias.view(112,4);bias.fill_(-20);bias[:,0]=20
        from legamer.core.action_registry import PHYSICAL_CHANNELS
        w=PHYSICAL_CHANNELS.index('W');bias[w,0]=-20;bias[w,1]=30
        a=p.action(central,[p._state(off)]);b=p.action(central,[p._state(on)])
    for key in ('coarse_logits','residual','unclamped_motion','raw_channel_logits','hidden','wheel_logits','text_commit_gate'):
        assert torch.equal(a[key],b[key]),key
    assert not a['commands'].any() and b['commands'][0,0,w]==1


def test_actual_tiny_backend_artifact_load_and_source_curriculum(tmp_path):
    import torch
    import pickle
    from unittest.mock import patch
    from dataclasses import asdict
    from test_action_head import make_policy,sample
    from legamer.runtime.async_backends import HNetPolicyBackend
    from legamer.adapters.trainer import apply_condition_dropout
    c=DeploymentContract(**SQUARE_RECIPE);p=make_policy().eval();p.bind_deployment_contract(c);p.training_capabilities=c.capability_limits;p.successful_updates=1
    lm=tmp_path/'tiny-lm.pt';policy=tmp_path/'tiny-policy.pt'
    torch.save(dict(config=asdict(p.lm.cfg),model=p.lm.state_dict(),step=0),lm);torch.save(p.checkpoint_payload(),policy)
    backend=HNetPolicyBackend(lm,device='cpu',vision_config=asdict(p.vision.cfg),policy_checkpoint=policy,action_format='action-v2',deployment_contract=c.to_dict())
    try:
        assert backend.validated_artifact and backend.policy.artifact_verified
        s=sample();s['deployment_contract']=c.to_dict();s['goal_source']='user'
        with patch.object(DeploymentContract,'from_dict',wraps=DeploymentContract.from_dict) as parse:
            backend.prewarm(s)
            assert backend.predict_chunk(s,commit_prefix=1).action_format=='action-v2'
            assert not parse.called
        assert s['deployment_contract']==c.to_dict()
        wrong=c.to_dict();wrong['capability_limits']=[int(value) for value in c.capability_limits]
        assert wrong==s['deployment_contract']
        with pytest.raises(ValueError,match='capability limits'):
            backend.predict_chunk(dict(s,deployment_contract=wrong),commit_prefix=1)
        with pytest.raises(ValueError,match='deployment contract mismatch'):
            backend.prewarm(dict(s,deployment_contract=replace(c,recording_crf=21).to_dict()))
    finally:backend.close()
    assert apply_condition_dropout('legacy',drop_prob=0)=='[SYS2] legacy'
    assert apply_condition_dropout('[USER] move',drop_prob=0)=='[USER] move'
    assert apply_condition_dropout('[USER] move',stage='thinking',drop_prob=0)=='[SELF] move'
    raw=c.to_dict();raw['frame_size']=tuple(raw['frame_size']);raw['capability_limits']=tuple(raw['capability_limits']);raw['motion']['axis_range']=tuple(raw['motion']['axis_range'])
    config=AsyncConfig(deployment_contract=raw)
    assert config.deployment_contract==c.to_dict()
    restored=pickle.loads(pickle.dumps(config))
    assert restored.checked_deployment==c
    assert restored.deployment_contract==c.to_dict()


@pytest.mark.parametrize('case', ['warmup_format', 'expired', 'one_ns_before_expiry'])
def test_model_loop_keeps_warmup_format_and_live_expiry_boundaries(monkeypatch, case):
    from threading import Event
    from types import SimpleNamespace
    from legamer.core.action import ActionState
    from legamer.runtime import async_pipeline as owned

    now = 1_000_000_000
    max_age = 60_000_000
    age = max_age - int(case == 'one_ns_before_expiry')
    state = SimpleNamespace(action_format='unsupported') if case == 'warmup_format' else ActionState()
    snapshot = ActuatorSnapshot(state, now - age)
    stop, ready = Event(), Event()
    calls = []

    def prewarm(sample):
        calls.append('prewarm')

    def predict(sample, **kwargs):
        calls.append('predict')
        assert sample['state_sampled_ns'] == now - age
        stop.set()

    backend = SimpleNamespace(action_format='action-v2', prewarm=prewarm, predict_chunk=predict)
    frames = SimpleNamespace(read=lambda *a, **kw: (1, dict(decision_ns=now, frame_capture_ns=(now,))))
    monkeypatch.setattr(owned, '_read_state', lambda _: snapshot)
    monkeypatch.setattr(owned, '_instruction', lambda *a: dict(goal_text='', goal_source=None, instruction_version=0))
    monkeypatch.setattr(owned, 'time', SimpleNamespace(monotonic_ns=lambda: now))
    args = (backend, AsyncConfig(width=8, height=8, deadman_ms=60), (frames, None, None, None),
            stop, ready, SimpleNamespace(put_nowait=lambda _: None), [0]*4)

    if case == 'warmup_format':
        with pytest.raises(ValueError, match='initial actuator typed format mismatch'):
            owned._model_loop(*args)
        assert calls == [] and not ready.is_set()
    elif case == 'expired':
        with pytest.raises(ValueError, match='stale actuator state'):
            owned._model_loop(*args)
        assert calls == ['prewarm'] and ready.is_set()
    else:
        owned._model_loop(*args)
        assert calls == ['prewarm', 'predict'] and ready.is_set()


def test_transient_state_contention_retries_without_fabricated_state(monkeypatch):
    import numpy as np,multiprocessing as mp
    from types import SimpleNamespace
    import legamer.runtime.async_pipeline as owned
    from legamer.runtime.instruction_slot import InstructionSlot
    from legamer.core.frame_stack import RecentFrameStack
    now=time.monotonic_ns();clip=RecentFrameStack(frame_size=(8,8)).push(np.zeros((3,8,8),dtype=np.uint8),capture_ns=now,available_ns=now,frame_seq=0)
    packet=dict(clip,frame_seq=0,capture_ts_ns=now,dt_ms=50,deployment_contract=None)
    class Slot:
        def read(self,*a,clip_cache=None):return (1,packet)
    class Backend:
        def prewarm(self,sample):pass
        def predict_chunk(self,sample,**kw):stop.set();self.called=True
    stop=owned.SharedSignal(mp.get_context('spawn'));ready=owned.SharedSignal(mp.get_context('spawn'));backend=Backend();backend.called=False
    snap=ActuatorSnapshot(ActionState(),now);reads=iter((snap,None,snap))
    monkeypatch.setattr(owned,'_read_state',lambda slot:next(reads))
    class Events:
        def put_nowait(self,event):pass
    instruction=json.dumps(InstructionSlot().snapshot(now)).encode()
    slots=(Slot(),None,None,SimpleNamespace(read=lambda:(1,instruction)))
    owned._model_loop(backend,AsyncConfig(width=8,height=8),slots,stop,ready,Events(),[0]*4)
    assert backend.called


@pytest.mark.parametrize(('latest_valid', 'skip_plan'), [(True, False), (False, False), (True, True)])
def test_model_uses_state_as_of_frame_while_validating_latest(monkeypatch, latest_valid, skip_plan):
    import multiprocessing as mp
    from threading import Event
    from types import SimpleNamespace
    from legamer.core.action import ActionChunk, ActionStep
    from legamer.runtime import async_pipeline as ap

    anchor = 1_000_000_000
    now = anchor + 30_000_000
    ns = 1_000_000
    stop, ready = Event(), Event()
    states = ap.SharedLatest(8192, mp.get_context('spawn'), history=3)
    observed = ActionState(cursor_uv=(.2, .3), cursor_position_valid=True, cursor_visible=True)
    after = replace(observed, cursor_uv=(.9, .8), held=(True,) + (False,) * 111)
    completed = ActionStep('before', 0, dx=1.)
    newer = ActionStep('after', 0, dx=2.)
    calls = []
    try:
        for snapshot in (ActuatorSnapshot(observed, anchor - 20 * ns),
                         ActuatorSnapshot(observed, anchor - ns, True, completed, (.25, -.25)),
                         ActuatorSnapshot(after, anchor + ns, True, newer, (.1, .1)),
                         ActuatorSnapshot(after, anchor + 2 * ns, True, newer, (.1, .1))):
            ap._publish_state(states, snapshot)
        assert ap._read_state(states, at_ns=anchor - 2 * ns) is None  # overwritten
        assert ap._read_state(states, at_ns=anchor).committed_step == completed

        def predict(sample, **kwargs):
            calls.append(sample)
            if skip_plan:
                return None
            steps = tuple(ActionStep(str(i), i*50) for i in range(4))
            return ActionChunk('model', steps, 4)

        frames = SimpleNamespace(read=lambda *a, **kw: (1, dict(
            decision_ns=anchor, frame_capture_ns=(anchor,), frame_seq=1,
        )))
        def prewarm(_):
            if not latest_valid:
                ap._publish_state(states, ActuatorSnapshot(after, anchor + 3 * ns, False, newer))

        plans = []
        events = []
        backend = SimpleNamespace(action_format='action-v2', prewarm=prewarm, predict_chunk=predict,
                                  forecast_start_index=1, forecast_checked_ns=now, boundary_releases=(0,),
                                  after_plan_publish=stop.set)
        monkeypatch.setattr(ap, '_instruction', lambda *a: dict(goal_text='', goal_source=None, instruction_version=0))
        monkeypatch.setattr(ap, 'time', SimpleNamespace(monotonic_ns=lambda: now))
        args = (backend, AsyncConfig(width=8, height=8, timing_policy='live_suffix'),
                (frames, SimpleNamespace(write=plans.append), states, None),
                stop, ready, SimpleNamespace(put_nowait=events.append), [0]*4)
        if not latest_valid:
            with pytest.raises(ValueError, match='actuator state invalid'):
                ap._model_loop(*args)
            assert ready.is_set() and not calls
        else:
            ap._model_loop(*args)
            assert calls[0]['decision_ns'] == now
            assert calls[0]['state_sampled_ns'] == anchor - ns
            assert calls[0]['state'].cursor_uv == observed.cursor_uv
            assert calls[0]['state'].held == observed.held
            assert calls[0]['committed_step'] == completed
            assert calls[0]['motion_carry'] == (.25, -.25)
            kind = 'plan_out_of_bounds' if skip_plan else 'plan'
            event, = [event for event in events if event['kind'] == kind]
            assert event['forecast_start_index'] == 1 and event['start_to_forecast_ns'] == 0
            if skip_plan:
                assert not plans and stop.is_set()
            else:
                packet, = map(json.loads, plans)
                assert packet['forecast_start_index'] == 1
                assert packet['observed_buttons'] == '0'*112  # Latest, post-frame state has LMB down.
                assert packet['observed_motion'] == [51, 76, .25, -.25]
                assert packet['boundary_releases'] == [0]
    finally:
        states.close(unlink=True)
