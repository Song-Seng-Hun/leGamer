"""T3 observable execution and real capture/storage/IPC path; all drivers are fake."""
import json,multiprocessing as mp
from dataclasses import asdict,replace
import pytest
from legamer.core.codec import encode_chunk,decode_chunk
from legamer.core.action_v2 import *
from legamer.exec.controller import SafeExecutionController,IntentBinding
from legamer.exec.driver import RecordingFakeDriver,RecordingRelativeDriver,Win32SendInputDriver
from legamer.runtime.chunk_runner import ChunkExecutionController
from legamer.runtime.async_pipeline import SharedLatest,_read_state
from legamer.runtime.async_backends import SafeActuatorBackend
from test_step4 import Backend,Clock,StubAPI

def cmds(name,command):
    x=[0]*112;x[CHANNELS_V2.index(name)]=command;return tuple(x)

def setup(*,game=False,x=80,driver=None):
    b=Backend();clock=Clock();clock.ms=0
    d=driver or (RecordingRelativeDriver() if game else RecordingFakeDriver(action_format='action-v2'))
    motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:test-source') if game else MotionSpec()
    state=ActionStateV2(cursor_uv=(x/319,60/239),cursor_position_valid=not game,supported=TRUE112,profile=motion.profile)
    binding=IntentBinding(123,42,b.state.geometry,'f0',1000,profile=motion.profile,action_format='action-v2',coordinate_transform_id=motion.coordinate_transform_id)
    c=SafeExecutionController(binding,backend=b,clock=clock,driver=d,state=state,allow_os_input=d.kind=='win32')
    return c,b,clock,d,motion

def chunk(motion,*steps,start=0,name='c'):
    return ActionChunkV2(name,tuple(steps),len(steps),motion=motion,profile=motion.profile,capabilities=TRUE112,start_ms=start)

@pytest.mark.parametrize('late_ms', (0, 15, 30, 31))
def test_tap_keeps_full_pulse_after_delayed_button_down(late_ms):
    c, _, clock, driver, motion = setup()
    try:
        assert c.submit(chunk(motion, ActionStepV2('tap', 0, commands=cmds('LMB', 3)), start=50))
        clock.ms = 50 + late_ms
        if late_ms == 31:
            assert not c.tick() and c.reason == 'late_chunk' and not driver.calls
            return
        assert c.tick() and driver.owned == {'LMB'}
        clock.ms = 50 + late_ms + 39
        assert c.tick() and driver.owned == {'LMB'}
        clock.ms += 1
        assert c.tick() and not driver.owned
        assert [call['kind'] for call in driver.calls] == ['down', 'up']
    finally:
        c.close()


@pytest.mark.parametrize(('first_delay','second_down'), [(0,100), (15,105), (30,120)])
@pytest.mark.parametrize('replacement', (False, True))
def test_adjacent_taps_wait_for_release_within_original_deadline(first_delay, second_down, replacement):
    c, _, clock, driver, motion = setup()
    c.timing_policy = 'live_suffix'
    first = ActionStepV2('first', 0, commands=cmds('LMB',3))
    second = ActionStepV2('second', 50, dx=1., commands=cmds('LMB',3))
    try:
        queued = (first,) if replacement else (first, second)
        assert c.submit(chunk(motion,*queued,start=50))
        clock.ms = 50 + first_delay
        assert c.tick() and driver.owned == {'LMB'}
        if replacement:
            assert c.submit(chunk(motion,replace(second,offset_ms=0),start=100,name='next'))
        if first_delay:
            clock.ms = 100
            assert c.tick() and [r['kind'] for r in driver.calls] == ['down']
        else:
            clock.ms = 90
            assert c.tick() and not driver.owned
        clock.ms = second_down
        assert c.tick() and driver.owned == {'LMB'}
        assert [r['kind'] for r in driver.calls] == ['down','up','move','down']
        clock.ms = second_down + 40
        assert c.tick() and not driver.owned
        assert driver.calls[-1]['kind'] == 'up'
    finally:
        c.close()


def test_delayed_tap_does_not_extend_original_lateness_limit():
    c, _, clock, driver, motion = setup()
    c.timing_policy = 'live_suffix'
    try:
        tap = ActionStepV2('first',0,commands=cmds('LMB',3))
        assert c.submit(chunk(motion,tap,replace(tap,step_id='second',offset_ms=50),start=50))
        clock.ms = 80
        assert c.tick()
        clock.ms = 100
        assert c.tick() and driver.owned == {'LMB'}
        clock.ms = 131
        assert not c.tick() and c.reason == 'late_chunk'
        assert not driver.owned and [r['kind'] for r in driver.calls] == ['down','up']
    finally:
        c.close()


def test_tap_rounds_submission_time_up_without_delaying_safety_cleanup(monkeypatch):
    c, _, clock, driver, motion = setup()
    sub_ms = 0
    original_down = driver.button_down

    def submit_then_return(channel):
        nonlocal sub_ms
        call = original_down(channel)
        sub_ms = 250_000
        return call

    monkeypatch.setattr(clock, 'now_ns', lambda: clock.ms * 1_000_000 + sub_ms)
    monkeypatch.setattr(driver, 'button_down', submit_then_return)
    try:
        assert c.submit(chunk(motion, ActionStepV2('tap', 0, commands=cmds('LMB', 3)), start=50))
        clock.ms = 80
        assert c.tick() and driver.owned == {'LMB'}
        clock.ms = 120
        sub_ms = 0
        assert c.tick() and driver.owned == {'LMB'}
        c.request_stop('priority_stop')
        assert c.stopped.wait(1.) and not driver.owned and not c.core._pending
        assert [call['kind'] for call in driver.calls] == ['down', 'up']
    finally:
        c.close()


@pytest.mark.parametrize('repress', (False, True))
def test_trimmed_hold_releases_at_cut_even_after_new_plan(repress):
    c, _, clock, driver, motion = setup()
    c.timing_policy = 'live_suffix'
    try:
        hold = chunk(motion, ActionStepV2('down',0,commands=cmds('LMB',1)), start=50)
        assert c.submit(hold, boundary_releases=())
        clock.ms = 50
        assert c.tick() and 'LMB' in driver.owned
        if repress:
            next_plan = chunk(motion, ActionStepV2('up',0,commands=cmds('LMB',2)), start=60, name='next')
        else:
            next_plan = chunk(motion, ActionStepV2('idle',0), start=80, name='next')
        assert c.submit(next_plan)
        if repress:
            clock.ms = 60
            assert c.tick() and not driver.owned
            again = chunk(motion, ActionStepV2('repress',0,commands=cmds('LMB',1)), start=75, name='repress')
            assert c.submit(again)
            clock.ms = 75
            assert c.tick() and 'LMB' in driver.owned
        clock.ms = 99
        assert c.tick() and 'LMB' in driver.owned
        clock.ms = 100
        assert c.tick() and not c.stop_event.is_set()
        if repress:
            assert 'LMB' in driver.owned
            assert [row['kind'] for row in driver.calls] == ['down', 'up', 'down']
        else:
            assert not driver.owned
            assert [row['kind'] for row in driver.calls] == ['down', 'up']
    finally:
        c.close()


def test_cut_release_cleans_existing_owned_channel_and_preserves_foreign_hold():
    c, _, clock, driver, motion = setup()
    c.timing_policy = 'live_suffix'
    try:
        assert c.submit(chunk(motion,ActionStepV2('down',0,commands=cmds('LMB',1)))) and c.tick()
        foreign = CHANNELS_V2.index('RMB')
        c.core.held[foreign] = True
        c.foreign.add('RMB')
        driver.foreign.add('RMB')
        releases = (CHANNELS_V2.index('LMB'), foreign)
        assert c.submit(chunk(motion,ActionStepV2('idle',0),start=50,name='short'),boundary_releases=releases)
        clock.ms = 50
        assert c.tick() and driver.owned == {'LMB'}
        clock.ms = 100
        assert c.tick() and not driver.owned and c.core.held[foreign]
        assert [(call['kind'],call['channel']) for call in driver.calls] == [('down','LMB'),('up','LMB')]
    finally:
        c.close()


def test_actual_carry_replacement_and_edge_rounding():
    c,b,t,d,m=setup()
    try:
        assert c.submit(chunk(m,ActionStepV2('0',0,.3),ActionStepV2('discarded',50,100.)))
        assert c.carry==(0.,0.) and not d.calls
        assert c.tick() and c.carry==(.3,0.) and not d.calls
        t.ms=50;assert c.submit(chunk(m,ActionStepV2('new',0,.3),start=50,name='new'))
        assert c.tick() and c.cursor[0]==81 and c.carry[0]==pytest.approx(-.4)
        assert not any(row.get('x',0)>81 for row in d.calls)
        motion=[z['motion'] for r in c.ledger.rows for z in r['driver_calls'] if 'motion' in z]
        assert motion[0]['requested']==(.3,0.) and motion[0]['quantized']==(0,0)
    finally:c.close()
    c,b,t,d,m=setup(x=0)
    try:
        assert c.submit(chunk(m,ActionStepV2('zero',0,-.3))) and c.tick()
        assert c.cursor[0]==0 and c.carry[0]==-.3
        t.ms=50;assert not c.submit(chunk(m,ActionStepV2('outside',0,-.3),start=50,name='outside'))
        assert c.carry==(0.,0.) and not d.calls
    finally:c.close()

@pytest.mark.parametrize('reason',['stop','takeover','focus','lease','profile','reject'])
def test_carry_resets_on_safety_boundaries(reason):
    driver=RecordingFakeDriver(action_format='action-v2',supported=tuple(name!='F5' for name in CHANNELS_V2)) if reason=='reject' else None
    c,b,t,d,m=setup(driver=driver)
    try:
        assert c.submit(chunk(m,ActionStepV2('0',0,.3))) and c.tick() and c.carry[0]==.3
        if reason=='stop':c.stop()
        elif reason=='takeover':c.notify_user_input(channel='F5');assert c.stopped.wait(.5)
        elif reason=='focus':b.state=replace(b.state,foreground=False);assert not c.tick()
        elif reason=='lease':t.ms=1000;assert not c.tick()
        elif reason=='profile':
            other=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:test-source');assert not c.submit(chunk(other,ActionStepV2('1',0),name='wrong'))
        else:assert not c.submit(chunk(m,ActionStepV2('blocked',0,commands=cmds('F5',1)),name='blocked'))
        assert c.carry==(0.,0.) and not d.owned
    finally:c.close()

def test_partial_submission_and_clip_reset_without_false_execution():
    for failure in ('after_move','clip','unknown','final_gate'):
        d=RecordingFakeDriver(action_format='action-v2');c,b,t,d,m=setup(driver=d)
        try:
            assert c.submit(chunk(m,ActionStepV2('first',0,.3))) and c.tick()
            previous=c.carry;cancel_seen=[];original_cancel=c._cancel
            def inspect_before_cancel(reason):
                if not cancel_seen:
                    assert c.carry==previous  # Must pass BEFORE reset can hide a premature commit.
                    cancel_seen.append(reason)
                return original_cancel(reason)
            c._cancel=inspect_before_cancel
            t.ms=50
            if failure=='after_move':d.fail_once='down';step=ActionStepV2('partial',0,.3,commands=cmds('F5',3))
            else:
                original=d.move_client
                def broken(x,y):
                    result=original(x,y)
                    if failure=='unknown':raise OSError('unknown submission outcome')
                    if failure=='final_gate':b.state=replace(b.state,foreground=False);return result
                    return dict(result,x=x-1)
                d.move_client=broken;step=ActionStepV2('partial',0,.3)
            assert c.submit(chunk(m,step,start=50,name='partial')) and not c.tick()
            assert cancel_seen and c.carry==(0.,0.) and not d.owned
            assert any(r['reason']=='uncertain_or_partial_submission' for r in c.ledger.rows)
        finally:c.close()

def test_fake_fps_signed_counts_and_native_support_guard():
    c,b,t,d,m=setup(game=True)
    try:
        for i in range(10):
            t.ms=i*50;assert c.submit(chunk(m,ActionStepV2(str(i),0,.3,-.3),start=t.ms,name=str(i))) and c.tick()
        assert sum(x['dx'] for x in d.calls)==3 and sum(x['dy'] for x in d.calls)==-3
        t.ms=500;assert c.submit(chunk(m,ActionStepV2('diag',0,256,256),start=500,name='diag')) and c.tick()
        assert d.calls[-1]['dx']==256 and d.calls[-1]['dy']==256
    finally:c.close()
    fake_native=RecordingFakeDriver(action_format='action-v2');fake_native.kind='win32'
    with pytest.raises(ValueError,match='native GAME_RAW_COUNTS'):setup(game=True,driver=fake_native)
    b=Backend();api=StubAPI();native=Win32SendInputDriver(hwnd=123,pid=42,geometry=b.state.geometry,backend=b,armed=True,api=api,action_format='action-v2')
    assert sum(native.supported)==112 and all(native.supported[63:]) and native.supported[CHANNELS_V2.index('Esc')]
    binding=IntentBinding(123,42,b.state.geometry,'f0',1000,action_format='action-v2')
    with pytest.raises(ValueError,match='observed cursor'):
        SafeExecutionController(binding,backend=b,clock=Clock(),driver=RecordingFakeDriver(action_format='action-v2'),state=ActionStateV2(cursor_position_valid=False))
    c,b,t,d,m=setup(driver=native)
    try:
        assert c.cursor==(80,60)
        assert c.submit(chunk(m,ActionStepV2('native',0,1.))) and c.tick()
        assert c.cursor==(81,60) and c.carry==(0.,0.) and len(api.packets)==1
    finally:c.close()

def test_v2_arrow_masks_validate_bits_and_label_contract():
    import numpy as np
    import pyarrow as pa
    from legamer.core.action_registry import CHANNEL_TABLE_HASH
    from legamer.dataset.window import _pack_v2_window_masks

    held = [i in (0, 63, 111) for i in range(112)]
    supported = [i not in (0, 63, 111) for i in range(112)]
    row = dict(labeler_version='window-labeled-v2', action_format='action-v2',
               channel_table_hash=CHANNEL_TABLE_HASH, compiler_config_id='config',
               loss_mask=True, input_state_known=True)
    def table(**change):
        base = dict(row, held_before=held, supported=supported)
        return pa.Table.from_pylist([base, {**base, **change}])

    positive = table(held_before=supported, supported=held)
    packed = _pack_v2_window_masks(pa.concat_tables([positive.slice(0, 1), positive.slice(1)]), 'config')
    np.testing.assert_array_equal(packed[0], np.packbits([held, supported], axis=1))
    np.testing.assert_array_equal(packed[1], np.packbits([supported, held], axis=1))

    for key, bad, message in (
        ('held_before', held[:-1], 'held state'),
        ('held_before', None, 'held state'),
        ('supported', supported[:-1] + [None], 'supported mask'),
        ('input_state_known', False, 'without observed state'),
        ('channel_table_hash', 'foreign', 'window label contract'),
        ('compiler_config_id', 'foreign', 'window label contract'),
    ):
        with pytest.raises(ValueError, match=message):
            _pack_v2_window_masks(table(**{key: bad}), 'config')
    non_bool = positive.set_column(positive.schema.get_field_index('supported'), 'supported',
                                   pa.array([[1] * 112, [0] * 112]))
    with pytest.raises(ValueError, match='supported mask'):
        _pack_v2_window_masks(non_bool, 'config')


def test_real_capture_dataset_chunk_ipc_actuator_preserves_continuous(tmp_path):
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.dataset.window import LeGamerWindowDataset
    from legamer.dataset.mixed import MixedGameDataset
    from test_step3 import FakeClock,FakeBackend
    clock=FakeClock();backend=FakeBackend(clock);observer=BufferedInputObserver(123,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
    with CaptureSession(tmp_path,123,backend=backend,clock=clock,observer=observer,segment_max_frames=100,action_format='action-v2') as capture:
        origin=clock.t;capture.poll();clock.t=origin+60_000_000;observer.emit('down','F5');observer.emit('move',value=(5.,.3));capture.poll()
        clock.t=origin+110_000_000;observer.emit('up','F5');capture.poll();clock.t=origin+160_000_000;capture.poll();clock.t=origin+210_000_000;capture.poll()
    with pytest.raises(ValueError,match='action format'):LeGamerWindowDataset(tmp_path,split='train')
    data=LeGamerWindowDataset(tmp_path,split='train',action_format='action-v2');samples=[data[i] for i in range(len(data))]
    info_path = tmp_path/'meta/info.json'
    original_info = info_path.read_bytes()
    info = json.loads(original_info)
    expected_id = '6f054e225f7ce847bffe7dc1bf16c24a51b7f2248299392e8b6513943980919a'
    assert info['compiler_config_id'] == data.label_config_id == expected_id
    assert {row['compiler_config_id'] for ep in data.episodes.values() for row in ep['signals']} == {expected_id}
    assert {row['motion_json'] for ep in data.episodes.values() for row in ep['signals']} == {
        json.dumps(asdict(MotionSpec()))
    }
    info['compiler_config_id'] = '0'*64
    info_path.write_text(json.dumps(info), encoding='utf8')
    try:
        with pytest.raises(ValueError, match='unknown v2 dataset compiler'):
            LeGamerWindowDataset(tmp_path, split='train', action_format='action-v2')
    finally:
        info_path.write_bytes(original_info)
    sample=next(x for x in samples if any(ok and s.dx==5. and s.dy==.3 for ok,s in zip(x['action_loss_mask'],x['target_steps'])))
    assert sample['state'].kind=='STATE' and len(sample['state'].held)==112 and sample['action_loss_mask'].any()
    assert sample['observation_supported'][63] and not any(sample['state'].supported) and not any(sample['state'].owned)
    assert any(row[63] for row in sample['channel_label_mask']) and all(x is None for x in sample['actuator_capabilities'])
    # Existing model boundary rejects before touching tensors or a GPU.
    import subprocess,sys
    from pathlib import Path
    code="import sys;sys.path.insert(0,sys.argv[1]);from legamer.adapters.hnets import HNetBCPolicy;from legamer.core.action_v2 import ActionStateV2;\ntry:HNetBCPolicy._state(None,ActionStateV2())\nexcept ValueError as e:assert 'Step B' in str(e)\nelse:raise AssertionError('v1 model accepted v2')"
    probe=subprocess.run([sys.executable,'-I','-B','-c',code,str(Path(__file__).resolve().parents[1]/'src')],capture_output=True,text=True)
    assert probe.returncode==0,probe.stderr
    selected=next(s for ok,s in zip(sample['action_loss_mask'],sample['target_steps']) if ok and s.dx==5.)
    motion=sample['motion'];plan=chunk(motion,replace(selected,offset_ms=0),name='recorded')
    slot=SharedLatest(64*1024,mp.get_context('spawn'));states=SharedLatest(64*1024,mp.get_context('spawn'))
    c,b,t,d,m=setup()
    try:
        slot.write(encode_chunk(plan).encode());decoded=decode_chunk(slot.read()[1]);assert decoded==plan
        states.write(json.dumps(dict(state=asdict(ActionStateV2(supported=TRUE112)),sampled_ns=0,state_valid=True)).encode());snapshot=_read_state(states);assert type(snapshot.state) is ActionStateV2 and snapshot.sampled_ns==0
        runner=ChunkExecutionController(lambda *a,**k:decoded,commit_prefix=1);step,_=runner.next_step(dict(state=sample['state'],goal_text='test'))
        assert type(step) is ActionStepV2 and step.dx==5. and step.dy==.3
        actual=object.__new__(SafeActuatorBackend);actual.controller=c;actual.binding=c.binding
        assert actual.execute_step(step,decoded,start_ms=0) and c.tick()
        assert c.cursor[0]==85 and c.carry[1]==.3 and 'F5' in d.owned
    finally:c.close();slot.close(unlink=True);states.close(unlink=True)


    from legamer.dataset.replay import list_episodes
    first_episodes = set(list_episodes(tmp_path))
    observer = BufferedInputObserver(
        123, backend, clock, state_reader=lambda: ([False] * 112, [True] * 112), action_format='action-v2',
    )
    with CaptureSession(
        tmp_path, 123, backend=backend, clock=clock, observer=observer, action_format='action-v2',
    ) as resumed:
        assert resumed.info == json.loads(original_info)
        for _ in range(3):
            clock.t += 50_000_000
            resumed.poll()
    assert info_path.read_bytes() == original_info
    assert len(set(list_episodes(tmp_path)) - first_episodes) == 1


def test_window_compiler_preserves_v1_raw_range_and_rejects_v2_bool():
    # A canceled sum must not hide an out-of-range rawv1 event; bool is not v2motion.
    from legamer.core.window_labels import compile_window_labels
    from test_step6a_input_labels import raw,frames,snapshot
    events=[raw(0,0,'input_state',value=snapshot()),raw(1,55,'move',value=(300,0)),raw(2,56,'move',value=(-300,0))]
    rows=compile_window_labels(events,frames(),start_ns=0,input_enabled=True)
    assert not rows[1]['loss_mask'] and rows[1]['unsupported_reason']=='motion_saturated'
    observed=dict(held=[False]*112,supported=[True]*112,control_source='demo',epoch=1,action_format='action-v2')
    with pytest.raises(ValueError,match='v2 raw motion'):
        compile_window_labels([raw(0,0,'input_state',value=observed),raw(1,55,'move',value=(True,0))],frames(),start_ns=0,input_enabled=True,action_format='action-v2')


def test_v1_native_fractional_initial_cursor_keeps_legacy_rounding():
    from legamer.core.codec import ActionState,ActionStep,ActionChunk
    b=Backend();b.state=replace(b.state,width=1920,height=1080,cursor_x=970,cursor_y=560)
    t=Clock();t.ms=0;api=StubAPI();d=Win32SendInputDriver(hwnd=123,pid=42,geometry=b.state.geometry,backend=b,armed=True,api=api)
    c=SafeExecutionController(IntentBinding(123,42,b.state.geometry,'f0',1000),backend=b,clock=t,driver=d,state=ActionState(),allow_os_input=True)
    try:
        assert c.cursor==(959.5,539.5)
        assert c.submit(ActionChunk('legacy',(ActionStep('s',0,dx=17),),1)) and c.tick()
        assert c.reason is None and c.cursor==(960,540) and len(api.packets)==1
    finally:c.close()

def test_controller_rejects_state_version_before_foreign_indexing():
    from legamer.core.codec import ActionState
    b=Backend();t=Clock();t.ms=0;v1=RecordingFakeDriver();held=tuple(i==63 for i in range(112))
    with pytest.raises(ValueError,match='state format'):
        SafeExecutionController(IntentBinding(123,42,b.state.geometry,'f0',1000),backend=b,clock=t,driver=v1,state=ActionStateV2(held=held))
    assert not v1.foreign
    v2=RecordingFakeDriver(action_format='action-v2')
    with pytest.raises(ValueError,match='state format'):
        SafeExecutionController(IntentBinding(123,42,b.state.geometry,'f0',1000,action_format='action-v2'),backend=b,clock=t,driver=v2,state=ActionState())
    assert not v2.foreign

def test_canceled_rounded_zero_never_commits_or_claims_partial_submission():
    c,b,t,d,m=setup();before=[];original_record=c._record;original_cancel=c._cancel
    def record(status,*args,**kw):
        result=original_record(status,*args,**kw)
        if status=='executed':b.state=replace(b.state,foreground=False)
        return result
    def cancel(reason):
        before.append(c.carry);return original_cancel(reason)
    c._record=record;c._cancel=cancel
    try:
        assert c.submit(chunk(m,ActionStepV2('zero',0,.3))) and not c.tick()
        assert before[0]==(0.,0.) and c.carry==(0.,0.) and not d.calls
        assert any(r['reason']=='canceled_before_submission' for r in c.ledger.rows)
        assert not any(r['reason']=='uncertain_or_partial_submission' for r in c.ledger.rows)
    finally:c.close()
