"""Step6A acceptance: raw/label timing, unknown/discontinuity masks, boundaries,
offline reconstruction, loader E2E and physical-parser privacy. Existing tests
only exercise unlabeled windows and virtual synthetic actions, so cannot catch
fabricated KEEP labels or physical-input source/epoch leaks.
"""
from dataclasses import asdict,replace
from pathlib import Path
import ctypes as C,json,os,subprocess,sys
import pyarrow.parquet as pq
import pytest
from legamer.core.action import MotionSpec, decode_label
from legamer.core.action_registry import ACTION_WIRE_FORMAT, PHYSICAL_CHANNELS as CHANNELS
from legamer.core.schema import RawInputEvent
from legamer.core.window_labels import action_label_config, compile_window_labels, label_config_id
from legamer.capture.input_observer import BufferedInputObserver,Win32InputObserver,KBDLLHOOKSTRUCT,MSLLHOOKSTRUCT
from legamer.capture.session import CaptureSession
from legamer.dataset import ReplayEnv,list_episodes
from legamer.dataset.window import LeGamerWindowDataset
from test_step3 import FakeClock,FakeBackend

MS=1_000_000
FALSE=[False]*len(CHANNELS);SUPPORTED=[True]*len(CHANNELS)

def raw(i,time,kind,channel='',value=None,*,available=None):
    return RawInputEvent(str(i),'ep',i,time*MS,(time if available is None else available)*MS,kind,channel,value)

def snapshot(source='demo',epoch=1,held=None):return dict(held=held or FALSE,supported=SUPPORTED,control_source=source,epoch=epoch,action_format=ACTION_WIRE_FORMAT)

def frames():
    return [dict(episode_id='ep',frame_id=str(i),available_ns=i*50*MS+1,input_observed_until_ns=i*50*MS) for i in range(7)]

def test_compiler_causal_held_motion_click_wheel_and_exact_recompile():
    events=[raw(0,0,'input_state',value=snapshot()),raw(1,20,'down','W'),
        raw(2,55,'move',value=(4,-2)),raw(3,56,'move',value=(4,-2)),raw(4,60,'wheel',value=1),
        raw(5,70,'down','LMB'),raw(6,80,'up','LMB'),raw(7,120,'up','W')]
    rows=compile_window_labels(events,frames(),start_ns=0,input_enabled=True)
    assert not rows[0]['loss_mask'] and rows[0]['unsupported_reason']=='no_causal_frame'
    r=rows[1];action=decode_label(r['action_json'])[0]
    assert r['loss_mask'] and r['held_before'][CHANNELS.index('W')] and not r['held_before'][0]
    assert action.dx==8 and action.dy==-4
    assert action.wheel_y==1 and action.commands[0]==3
    assert rows[2]['held_before'][CHANNELS.index('W')] and decode_label(rows[2]['action_json'])[0].commands[CHANNELS.index('W')]==2
    assert not rows[3]['held_before'][CHANNELS.index('W')]
    assert rows==compile_window_labels(events,frames(),start_ns=0,input_enabled=True)
    assert rows[-1]['unsupported_reason']=='partial_tick'


def test_compiler_reuses_events_in_overlapping_observation_windows():
    events = [raw(0, 0, 'input_state', value=snapshot()), raw(1, 80, 'down', 'W')]
    rows = compile_window_labels(events, frames(), start_ns=0, input_enabled=True,
                                 decisions=[65*MS, 75*MS, 115*MS, 280*MS])
    key = CHANNELS.index('W')
    assert [row['raw_begin'] for row in rows] == [1, 1, 2, 2]
    assert [decode_label(row['action_json'])[0].commands[key] for row in rows[:2]] == [1, 1]
    assert rows[2]['held_before'][key]
    assert rows[3]['unsupported_reason'] == 'partial_tick'


def test_compiler_keeps_last_available_frame_in_input_order():
    # Late frames and equal timestamps must not displace an eligible later row.
    frame_rows = [
        dict(episode_id='ep', frame_id=str(i), available_ns=t*MS,
             input_observed_until_ns=t*MS)
        for i, t in enumerate([100, 50, 50, 175, 200])
    ]
    rows = compile_window_labels([raw(0, 0, 'input_state', value=snapshot())],
                                 frame_rows, start_ns=0, input_enabled=True)
    assert [row['frame_id'] for row in rows] == [None, '2', '2', '2', '4']
    assert [row['loss_mask'] for row in rows] == [False, True, True, True, False]
    assert rows[0]['unsupported_reason'] == 'no_causal_frame'
    assert rows[-1]['unsupported_reason'] == 'partial_tick'


@pytest.mark.parametrize('bad,reason',[
    ([('move','',(300,0))],'motion_saturated'),
    ([('down','unknown',None)],'unsupported_channel_or_text'),
    ([('wheel','',.5)],'non-detent wheel requires split'),
    ([('down','LMB',None),('up','LMB',None),('down','LMB',None),('up','LMB',None)],'raw order differs from canonical micro-step order'),
    ([('move','',(1,0)),('up','W',None),('move','',(1,0))],'interleaved_motion'),
])
def test_unrepresentable_ticks_are_masked_without_losing_raw(bad,reason):
    events=[raw(0,0,'input_state',value=snapshot())]+[raw(i+1,55+i,kind,name,value) for i,(kind,name,value) in enumerate(bad)]
    original=tuple(events);rows=compile_window_labels(events,frames(),start_ns=0,input_enabled=True)
    assert not rows[1]['loss_mask'] and reason in rows[1]['unsupported_reason']
    assert tuple(events)==original


def test_unknown_late_snapshot_and_takeover_never_leak_held_state():
    unknown=compile_window_labels([],frames(),start_ns=0,input_enabled=True)
    assert all(not row['input_state_known'] and not row['loss_mask'] for row in unknown)
    events=[raw(0,0,'input_state',value=snapshot('policy')),raw(1,20,'down','W'),
        raw(2,105,'boundary',value=dict(control_source='user_takeover',reason='control_source_changed')),
        raw(3,110,'input_state',value=snapshot('user_takeover',2)),raw(4,160,'down','LMB')]
    rows=compile_window_labels(events,frames(),start_ns=0,input_enabled=True)
    assert rows[1]['unsupported_reason']=='policy_source' and not rows[2]['loss_mask']
    assert rows[3]['loss_mask'] and rows[3]['control_source']=='user_takeover'
    assert not any(rows[3]['held_before']) and rows[3]['input_epoch']==2
    gap=events[:3]+[raw(3,210,'input_state',value=snapshot('user_takeover',2))]
    gap_rows=compile_window_labels(gap,frames(),start_ns=0,input_enabled=True)
    assert not gap_rows[3]['input_state_known'] and not any(gap_rows[3]['held_before'])
    assert not any(gap_rows[3]['supported'])
    delayed=[raw(0,0,'input_state',value=snapshot(),available=80)]
    rows=compile_window_labels(delayed,frames(),start_ns=0,input_enabled=True)
    assert not rows[1]['input_state_known'] and not rows[1]['loss_mask']


def test_late_button_only_masks_decisions_before_its_availability():
    events=[raw(0,0,'input_state',value=snapshot()),
            raw(1,30,'down','W',available=80),raw(2,120,'up','W')]
    rows=compile_window_labels(events,frames(),start_ns=0,input_enabled=True)
    assert rows[1]['unsupported_reason']=='late_input'
    assert not rows[1]['loss_mask'] and not rows[1]['input_state_known']
    assert not any(rows[1]['held_before']) and rows[1]['input_epoch']==-1
    w=CHANNELS.index('W')
    assert rows[2]['loss_mask'] and rows[2]['held_before'][w]
    assert decode_label(rows[2]['action_json'])[0].commands[w]==2
    assert rows[3]['loss_mask'] and not rows[3]['held_before'][w]


def record(root,*,enabled=True,split='train',lose=None,unknown=False):
    c=FakeClock();b=FakeBackend(c)
    observer=BufferedInputObserver(123,b,c,state_reader=None if unknown else lambda:(FALSE,SUPPORTED)) if enabled else None
    s=CaptureSession(root,123,backend=b,clock=c,observer=observer,split=split,segment_max_frames=100)
    t=c.t;s.poll()
    c.t=t+60*MS
    if observer:observer.emit('down','W')
    c.t=t+100*MS;s.poll()
    c.t=t+120*MS
    if observer:
        observer.emit('move',value=(8,0));observer.emit('wheel',value=1);observer.emit('down','LMB');observer.emit('up','LMB')
    c.t=t+150*MS;s.poll()
    c.t=t+180*MS
    if observer:observer.emit('up','W')
    c.t=t+200*MS;s.poll()
    if lose:
        b.state=replace(b.state,**lose);c.t=t+230*MS;assert not s.poll()
    s.close()
    eid=list_episodes(root)[0];return ReplayEnv(root,eid),s


def test_record_to_loader_labeled_and_unlabeled_and_offline(tmp_path):
    replay,_=record(tmp_path/'labeled',split='eval')
    rows=pq.read_table(tmp_path/'labeled/signals'/f'{replay.episode_id}.parquet').to_pylist()
    assert rows==compile_window_labels(replay.raw,replay.frames,start_ns=replay.meta.start_ns,input_enabled=True)
    assert replay.meta.split=='eval' and any(row['loss_mask'] for row in rows)
    assert json.loads((tmp_path/'labeled/meta/info.json').read_text())['compiler_config_id']==label_config_id(action_label_config(MotionSpec()))
    dataset=LeGamerWindowDataset(tmp_path/'labeled',split='eval',action_format=ACTION_WIRE_FORMAT)
    samples=[dataset[i] for i in range(len(dataset))]
    assert any(s['state'].kind=='STATE' and s['action_loss_mask'].any() and all(s['observation_supported']) and not any(s['state'].supported) for s in samples)
    assert any(r.kind=='down' and r.channel=='W' for r in replay.raw)
    assert ReplayEnv(tmp_path/'labeled',replay.episode_id).validate()['frames_valid']
    replay,_=record(tmp_path/'unlabeled',enabled=False)
    dataset=LeGamerWindowDataset(tmp_path/'unlabeled',split='train',action_format=ACTION_WIRE_FORMAT)
    assert all(dataset[i]['state'].kind=='SOURCE_MISSING' and not dataset[i]['action_loss_mask'].any() for i in range(len(dataset)))
    replay,_=record(tmp_path/'unknown',unknown=True)
    assert all(not r['loss_mask'] for r in pq.read_table(tmp_path/'unknown/signals'/f'{replay.episode_id}.parquet').to_pylist())


@pytest.mark.parametrize('change,reason',[(dict(foreground=False),'focus_lost'),(dict(width=400),'geometry_changed')])
def test_focus_resize_end_tick_mask_and_raw_retained(tmp_path,change,reason):
    replay,_=record(tmp_path,lose=change)
    rows=pq.read_table(tmp_path/'signals'/f'{replay.episode_id}.parquet').to_pylist()
    assert rows[-1]['unsupported_reason']==reason and not rows[-1]['loss_mask']
    assert any(r.kind=='down' for r in replay.raw)


class ApiStub:
    def MapVirtualKeyW(self,scan,mode):return scan+1000
    def GetAsyncKeyState(self,vk):return 0


def test_native_parser_target_privacy_edges_wheel_and_test_guard(monkeypatch):
    c=FakeClock();b=FakeBackend(c);observer=Win32InputObserver(123,b,c,enabled=True,api=ApiStub())
    observer.poll(b.state,c)
    key=KBDLLHOOKSTRUCT();key.scanCode=0x11
    observer.handle_keyboard(0x100,key);observer.handle_keyboard(0x101,key)
    mouse=MSLLHOOKSTRUCT();mouse.pt.x=50;mouse.pt.y=60
    observer.handle_mouse(0x200,mouse);mouse.mouseData=120<<16;observer.handle_mouse(0x20a,mouse)
    batch=observer.poll(b.state,c)
    assert [(e.kind,e.channel) for e in batch]==[('down','W'),('up','W'),('move',''),('wheel','')]
    assert batch[2].value==(10,10) and batch[3].value==1
    b.state=replace(b.state,foreground=False);observer.handle_keyboard(0x100,key)
    batch=observer.poll(replace(b.state,foreground=True),c)
    assert not any(e.kind=='down' for e in batch) and any(e.kind=='boundary' for e in batch)
    observer.close()
    monkeypatch.setenv('LEGAMER_TEST_NO_OS_INPUT','1')
    native=Win32InputObserver(123,b,c,enabled=True)
    with pytest.raises(PermissionError):native.start()
    assert native.thread is None
    with pytest.raises(PermissionError):Win32InputObserver(123,b,c)


def test_observer_overflow_source_boundary_and_injected_input():
    c=FakeClock();b=FakeBackend(c)
    observer=BufferedInputObserver(123,b,c,state_reader=lambda:(FALSE,SUPPORTED),queue_limit=1)
    observer.poll(b.state,c);observer.emit('down','W')
    with pytest.raises(RuntimeError,match='overflow'):observer.emit('up','W')
    with pytest.raises(RuntimeError,match='overflow'):observer.poll(b.state,c)
    native=Win32InputObserver(123,b,c,enabled=True,api=ApiStub());native.poll(b.state,c)
    native.set_control_source('user_takeover');batch=native.poll(b.state,c)
    assert batch[0].kind=='boundary' and batch[-1].value['control_source']=='user_takeover'
    key=KBDLLHOOKSTRUCT();key.scanCode=0x11;key.flags=0x10;native.handle_keyboard(0x100,key)
    batch=native.poll(b.state,c);assert batch[0].kind=='unsupported'
    assert not any(e.kind=='down' for e in batch)
    native.close()


def test_cli_opt_in_help_and_no_qt_torch_dependency():
    repo=Path(__file__).resolve().parents[1]
    result=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/record_window.py'),'--help'],capture_output=True,text=True,timeout=15)
    assert result.returncode==0 and '--capture-input' in result.stdout and '--split' in result.stdout
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.capture.input_observer,legamer.core.window_labels,legamer.dataset.window;assert 'torch' not in sys.modules;assert not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)"
    result=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True,timeout=15)
    assert result.returncode==0,result.stderr

def test_click_outside_client_and_foreground_boundary_are_not_demo_actions():
    c=FakeClock();b=FakeBackend(c);o=Win32InputObserver(123,b,c,enabled=True,api=ApiStub())
    o.poll(b.state,c);mouse=MSLLHOOKSTRUCT();mouse.pt.x=0;mouse.pt.y=0
    o.handle_mouse(0x201,mouse);batch=o.poll(b.state,c)
    assert any(e.kind=='unsupported' and e.value=='cursor_outside_client' for e in batch)
    assert not any(e.kind=='down' for e in batch)
    # A loss/regain entirely between capture polls must still leave a boundary.
    o.handle_window_event(3,999);batch=o.poll(b.state,c)
    assert any(e.kind=='boundary' and e.value['reason']=='focus_lost' for e in batch)
    o.close()


def test_takeover_loader_masks_cross_epoch_horizon(tmp_path):
    c=FakeClock();b=FakeBackend(c);o=BufferedInputObserver(123,b,c,state_reader=lambda:(FALSE,SUPPORTED))
    s=CaptureSession(tmp_path,123,backend=b,clock=c,observer=o);t=c.t
    try:
        s.poll();c.t=t+50*MS;s.poll();c.t=t+100*MS;s.poll()
        c.t=t+110*MS;s.set_control_source('user_takeover')
        c.t=t+150*MS;s.poll();c.t=t+200*MS;s.poll();c.t=t+250*MS;s.poll();c.t=t+300*MS;s.poll()
    finally:s.close()
    d=LeGamerWindowDataset(tmp_path,split='train',action_format=ACTION_WIRE_FORMAT)
    old=d[1];assert old['action_loss_mask'][0] and not old['action_loss_mask'][1:].any()
    assert d[4]['action_loss_mask'][0]


def test_forged_future_coverage_rejected():
    f=frames();f[0]['input_observed_until_ns']=100*MS
    with pytest.raises(ValueError,match='coverage'):compile_window_labels([raw(0,0,'input_state',value=snapshot())],f,start_ns=0,input_enabled=True)

def test_observer_close_failure_preserves_pending_handles_closed(tmp_path):
    class BrokenClose(BufferedInputObserver):
        def close(self):super().close();raise RuntimeError('teardown pending')
    c=FakeClock();b=FakeBackend(c);o=BrokenClose(123,b,c,state_reader=lambda:(FALSE,SUPPORTED))
    s=CaptureSession(tmp_path,123,backend=b,clock=c,observer=o);s.poll();segment=s.segment
    with pytest.raises(RuntimeError,match='teardown pending'):s.close()
    assert segment._closed and segment.rgb.exists() and not list_episodes(tmp_path)
    assert (tmp_path/'.writer.lock').exists() == (os.name != 'nt') and s.closed
