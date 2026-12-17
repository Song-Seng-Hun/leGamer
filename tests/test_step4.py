"""No native input in pytest: the Win32 API is replaced before any armed test."""
import ctypes as C
from contextlib import nullcontext
from dataclasses import replace
import json,os,subprocess,sys,threading,time
from pathlib import Path
import pytest
from legamer.core.action import ActionChunk, ActionStep, ActionState
from legamer.core.action_registry import PHYSICAL_CHANNELS as CHANNELS
from legamer.core.schema import ExecutionReceipt
from legamer.capture.backend import WindowState
from legamer.exec.driver import Win32SendInputDriver,RecordingFakeDriver,DryRunDriver,INPUT,MOUSEINPUT,KEYBDINPUT,TAG,client_to_absolute
from legamer.exec.controller import SafeExecutionController,IntentBinding
from legamer.exec.ledger import ReceiptLedger


def _fixture_action_chunk(*args, **kwargs):
    from legamer.core.action import ActionChunk as Chunk
    kwargs.setdefault('capabilities', (True,) * 112)
    return Chunk(*args, **kwargs)

class Clock:
    ms=0
    def now_ns(self):return self.ms*1_000_000
class Backend:
    def __init__(self):self.state=WindowState(123,42,width=320,height=240,origin_x=10,origin_y=20,cursor_x=90,cursor_y=80,cursor_visible=True)
    def status(self,hwnd):assert hwnd==123;return self.state
    def dpi(self):return nullcontext()
class StubAPI:
    def __init__(self):self.packets=[];self.held=set();self.result=1
    def SendInput(self,count,pointer,size):
        assert count==1 and size==C.sizeof(INPUT)
        self.packets.append(INPUT.from_buffer_copy(C.string_at(pointer,size)));return self.result
    def GetSystemMetrics(self,i):return {76:-100,77:-50,78:2000,79:1000}[i]
    def GetAsyncKeyState(self,vk):return 0x8000 if vk in self.held else 0
    def MapVirtualKeyW(self,scan,kind):return scan

@pytest.fixture(autouse=True)
def prohibit_real_native_dispatch(monkeypatch):
    monkeypatch.setenv('LEGAMER_TEST_NO_OS_INPUT','1')
    original=Win32SendInputDriver.__init__
    def guarded(self,*args,**kwargs):
        if kwargs.get('armed') is True and kwargs.get('api') is None:raise AssertionError('real native input forbidden in pytest')
        original(self,*args,**kwargs)
    monkeypatch.setattr(Win32SendInputDriver,'__init__',guarded)


def setup_controller(*,driver=None,state=None,effect=None,lease=1000,ledger=None):
    b=Backend();c=Clock();c.ms=0;d=driver or RecordingFakeDriver()
    initial=state or ActionState(cursor_uv=(80/319,60/239))
    controller=SafeExecutionController(IntentBinding(123,42,b.state.geometry,'f0',lease),backend=b,clock=c,driver=d,state=initial,effect_callback=effect,ledger=ledger)
    return controller,b,c,d

def step(name='hold',channel='A',command=1,offset=0):
    commands=[0]*112;commands[CHANNELS.index(channel)]=command
    return ActionStep(name,offset,commands=tuple(commands))
def chunk(*steps,**kw):return _fixture_action_chunk(kw.pop('chunk_id','p'),tuple(steps),len(steps),**kw)


def test_priority_stop_not_blocked_by_effect_or_encoder(tmp_path):
    entered=threading.Event();unblock=threading.Event();finished=threading.Event()
    def slow():entered.set();unblock.wait(3);finished.set();return {'done':True}
    ctl,b,c,d=setup_controller(effect=slow,ledger=ReceiptLedger(tmp_path/'receipts.jsonl'))
    runner=threading.Thread(target=ctl.tick)
    try:
        assert ctl.submit(chunk(step(),step('later','C',1,200)))
        runner.start();assert entered.wait(.5) and 'A' in d.owned and not finished.is_set()
        ctl.request_stop();assert ctl.stopped.wait(.5) and not finished.is_set()
        assert not d.owned and not ctl.core._queue and not ctl.submit(chunk(step('new'),chunk_id='after-stop'))
        c.ms=300;ctl.tick();assert not any(x['kind']=='down' and x['channel']=='C' for x in d.calls)
        assert any(r['status']=='accepted' and r['accepted'] is False and r['reason']=='stopped' for r in ctl.ledger.rows)
    finally:
        unblock.set();runner.join(1.);ctl.close()
    rows=[json.loads(x) for x in (tmp_path/'receipts.jsonl').read_text().splitlines()]
    assert rows and not ctl.ledger.errors


def test_forecast_skips_past_effects_but_preserves_pending_cleanup():
    class PastEffects(list):
        def __deepcopy__(self, memo):
            pytest.fail('plan validation copied past effects')

    ctl,_,clock,driver=setup_controller()
    try:
        assert ctl.submit(chunk(step('tap','A',3),chunk_id='first'))
        assert ctl.tick() and 'A' in driver.owned
        history=PastEffects(ctl.core.history)
        ctl.core.history=history
        past=tuple(history)

        clock.ms=20
        next_plan=chunk(step('after-cleanup','B',1),chunk_id='next',start_ms=50,available_at_ms=20)
        assert ctl.submit(next_plan)
        assert ctl.core.history is history and tuple(history)==past
        assert 'A' in driver.owned and 'B' not in driver.owned

        clock.ms=50
        assert ctl.tick()
        assert [c['kind'] for c in driver.calls]==['down','up','down']
        assert driver.owned=={'B'}
    finally:
        ctl.close()


def test_foreign_takeover_and_own_tag():
    held=[False]*112;held[CHANNELS.index('B')]=True
    ctl,b,c,d=setup_controller(state=ActionState(held=tuple(held),cursor_uv=(.25,.25)))
    try:
        assert ctl.submit(chunk(step(),step('later','C',1,100)));ctl.tick()
        assert not ctl.notify_user_input(channel='D',extra_info=TAG)
        assert ctl.notify_user_input(channel='D');assert ctl.stopped.wait(.5)
        assert ctl.reason=='takeover' and not d.owned
        assert [x['channel'] for x in d.calls if x['kind']=='up']==['A']
        assert not ctl.core._queue and {'B','D'}<=ctl.foreign
    finally:ctl.close()


def test_takeover_same_owned_channel_never_releases_user_hold():
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step()));ctl.tick();ctl.notify_user_input(channel='A');assert ctl.stopped.wait(.5)
        assert not any(x['kind']=='up' for x in d.calls) and not d.owned
        assert any(r['reason']=='ownership_transferred' for r in ctl.ledger.rows)
    finally:ctl.close()


@pytest.mark.parametrize('change,reason',[(dict(foreground=False),'focus_lost'),(dict(minimized=True),'minimized'),(dict(valid=False),'window_closed_or_replaced'),(dict(width=321),'geometry_changed')])
def test_focus_geometry_gate_cancels_suffix(change,reason):
    ctl,b,c,d=setup_controller()
    try:
        assert ctl.submit(chunk(step(),step('later','C',1,100)));ctl.tick();before=len(d.calls)
        b.state=replace(b.state,**change);c.ms=100;assert not ctl.tick()
        assert ctl.reason==reason and not ctl.core._queue and not d.owned
        assert all(r['kind']=='up' and r['channel']=='A' for r in d.calls[before:])
        assert not ctl.submit(chunk(step(),chunk_id='rejected',start_ms=100,available_at_ms=100))
    finally:ctl.close()


@pytest.mark.parametrize('kind',['expired','extension','stale','channel','bounds','profile'])
def test_lease_stale_and_preflight_zero_dispatch(kind):
    ctl,b,c,d=setup_controller()
    try:
        p=chunk(step())
        if kind=='expired':c.ms=1000
        elif kind=='extension':p=replace(p,lease_until_ms=1001)
        elif kind=='stale':p=replace(p,obs_id='old')
        elif kind=='channel':ctl.core.allowed=(False,)*112
        elif kind=='bounds':p=chunk(ActionStep('outside',0,dx=(256)))
        elif kind=='profile':
            from legamer.core.action import MotionSpec
            p=replace(p,profile='game_raw_counts',motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:test'))
        assert not ctl.submit(p) and not d.calls
        assert not any(r['status']=='executed' for r in ctl.ledger.rows)
        assert ctl.ledger.rows[-1]['accepted'] is False
    finally:ctl.close()


def test_lease_expiry_releases_only_owned():
    ctl,b,c,d=setup_controller(lease=60)
    try:
        ctl.submit(chunk(step(),lease_until_ms=60));ctl.tick();c.ms=60;ctl.tick()
        assert ctl.reason=='lease_expired' and not d.owned
    finally:ctl.close()


def test_exception_and_close_cleanup():
    ctl,b,c,d=setup_controller(driver=RecordingFakeDriver(fail_once='move'))
    try:
        s=step();s=replace(s,dx=(4));ctl.submit(chunk(s));assert not ctl.tick()
        assert [x['kind'] for x in d.calls]==['down','up'] and not ctl.pending_cleanup
    finally:ctl.close()
    ctl,b,c,d=setup_controller();ctl.submit(chunk(step()));ctl.tick();ctl.close();assert not d.owned


def test_dry_run_and_four_stage_receipts():
    ctl,b,c,d=setup_controller(driver=DryRunDriver())
    try:
        assert not ctl.submit(chunk(step())) and not d.calls
        assert [r['status'] for r in ctl.ledger.rows]==['proposed','accepted']
        assert ctl.ledger.rows[-1]['reason']=='dry_run' and ctl.ledger.rows[-1]['accepted'] is False
    finally:ctl.close()
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step()));ctl.tick()
        assert [r['status'] for r in ctl.ledger.rows]==['proposed','accepted','executed','effect']
        assert len(ctl.ledger.rows[2]['driver_calls'])==1 and ctl.ledger.rows[3]['observed_effect'] is None
        assert ctl.ledger.rows[2]['driver_kind']=='fake'
    finally:ctl.close()
    with pytest.raises(ValueError):ExecutionReceipt('r','e','p','executed',0,accepted=False)
    ctl,b,c,d=setup_controller()
    try:
        assert ctl.submit(chunk(ActionStep('idle',0)));ctl.tick()
        assert not d.calls and [r['status'] for r in ctl.ledger.rows]==['proposed','accepted','effect']
        assert ctl.ledger.rows[-1]['reason']=='no_driver_action'
    finally:ctl.close()



def test_cleanup_receipt_stays_with_original_proposal():
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step(command=3),chunk_id='tap-old'));ctl.tick()
        c.ms=20;ctl.submit(chunk(ActionStep('idle',100),chunk_id='next',start_ms=20,available_at_ms=20))
        c.ms=40;ctl.tick()
        ups=[r for r in ctl.ledger.rows if r['driver_calls'] and r['driver_calls'][0]['kind']=='up']
        assert len(ups)==1 and ups[0]['proposal_id']=='tap-old'
    finally:ctl.close()


def test_native_structures_guards_tags_and_absolute_math():
    assert C.sizeof(INPUT)==(40 if C.sizeof(C.c_void_p)==8 else 28)
    assert C.sizeof(MOUSEINPUT)==(32 if C.sizeof(C.c_void_p)==8 else 24)
    assert C.sizeof(KEYBDINPUT)==(24 if C.sizeof(C.c_void_p)==8 else 16)
    b=Backend();api=StubAPI()
    with pytest.raises(PermissionError):Win32SendInputDriver(hwnd=123,pid=42,geometry=b.state.geometry,backend=b)
    d=Win32SendInputDriver(hwnd=123,pid=42,geometry=b.state.geometry,backend=b,armed=True,api=api)
    d.move_client(20,30);d.key_down('A');d.key_up('A')
    b.state=replace(b.state,cursor_x=30,cursor_y=50)  # Observed OS acknowledgement in the stub.
    d.wheel(-1)
    assert len(api.packets)==4 and api.packets[0].mi.dwExtraInfo==TAG and api.packets[1].ki.dwExtraInfo==TAG
    assert api.packets[1].ki.dwFlags&8 and api.packets[2].ki.dwFlags&2
    assert (api.packets[0].mi.dx,api.packets[0].mi.dy)==client_to_absolute(20,30,b.state.geometry,(-100,-50,2000,1000))
    count=len(api.packets);b.state=replace(b.state,foreground=False)
    with pytest.raises(ValueError):d.key_down('C')
    assert len(api.packets)==count


def test_native_failed_cleanup_is_pending_not_false_zero():
    b=Backend();api=StubAPI();d=Win32SendInputDriver(hwnd=123,pid=42,geometry=b.state.geometry,backend=b,armed=True,api=api)
    c=Clock();c.ms=0
    ctl=SafeExecutionController(IntentBinding(123,42,b.state.geometry,'f0',1000),backend=b,clock=c,driver=d,allow_os_input=True,
        state=ActionState(cursor_uv=(80/319,60/239)))
    try:
        ctl.submit(chunk(step()));ctl.tick();assert d.owned=={'A'}
        submit=api.SendInput;api.SendInput=lambda *args:0  # real API failure, not the repaired focus gate
        b.state=replace(b.state,foreground=False);count=len(api.packets);ctl.tick()
        assert ctl.pending_cleanup==('A',) and len(api.packets)==count
        assert any(r['reason']=='cleanup_pending' for r in ctl.ledger.rows)
        api.SendInput=submit;ctl.stop();assert not ctl.pending_cleanup
    finally:ctl.close()


def test_cursor_takeover_and_default_cli(tmp_path):
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step()));ctl.tick();assert ctl.notify_user_input(cursor=(999,999));assert ctl.stopped.wait(.5)
        assert ctl.reason=='takeover' and not d.owned
    finally:ctl.close()
    repo=Path(__file__).resolve().parents[1]
    r=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/eval_sandbox_exec.py'),'--ledger',str(tmp_path/'dry.jsonl')],capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stderr
    result=json.loads(r.stdout);assert result['mode']=='dry_run' and result['driver_calls']==0
    r=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/eval_sandbox_exec.py'),'--allow-os-input','--ledger',str(tmp_path/'never.jsonl')],capture_output=True,text=True,timeout=15)
    assert r.returncode!=0 and not (tmp_path/'never.jsonl').exists()


def test_boundary_torchfree_capture_readonly_default():
    repo=Path(__file__).resolve().parents[1]
    program="import sys,pkgutil,importlib;sys.path.insert(0,sys.argv[1]);import legamer.exec;[importlib.import_module(m.name) for m in pkgutil.walk_packages(legamer.exec.__path__,'legamer.exec.')];assert 'torch' not in sys.modules"
    r=subprocess.run([sys.executable,'-I','-B','-c',program,str(repo/'src')],capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stderr
    for path in (repo/'src/legamer/capture').glob('*.py'):
        assert 'SendInput' not in path.read_text()
    # Step6A explicitly adds physical observation under capture/. The old
    # Step4-only clean-diff assertion is no longer a behavioral contract.
    program += ";import legamer.capture;[importlib.import_module(m.name) for m in pkgutil.walk_packages(legamer.capture.__path__,'legamer.capture.')];assert 'torch' not in sys.modules;assert not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)"
    program += "\nfrom legamer.capture.input_observer import Win32InputObserver\ntry: Win32InputObserver(1,None,None)\nexcept PermissionError: pass\nelse: raise AssertionError('input observer must require opt-in')"
    r=subprocess.run([sys.executable,'-I','-B','-c',program,str(repo/'src')],capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stderr


def test_fresh_host_observation_invalidates_suffix_and_future_proposal_rejected():
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step(),step('later','C',1,100)));ctl.tick();ctl.update_observation('f1')
        assert ctl.reason=='stale_obs' and not d.owned and not ctl.core._queue
    finally:ctl.close()
    ctl,b,c,d=setup_controller()
    try:
        assert not ctl.submit(chunk(step(),start_ms=100,available_at_ms=100))
        assert ctl.reason=='future_proposal' and not d.calls
    finally:ctl.close()


def test_native_move_ack_and_pixel_centres():
    assert client_to_absolute(0,0,(100,100,-100,-50),(-100,-50,2000,1000))==(16,32)
    assert client_to_absolute(99,99,(100,100,-100,-50),(-100,-50,2000,1000))==(3260,6520)
    b=Backend();api=StubAPI();d=Win32SendInputDriver(hwnd=123,pid=42,geometry=b.state.geometry,backend=b,armed=True,api=api)
    d.move_client(20,30);count=len(api.packets)
    with pytest.raises(ValueError,match='cursor_move_unconfirmed'):d.button_down('LMB')
    assert len(api.packets)==count and not d.owned


def test_monitor_error_and_invalid_proposal_cancel_owned_inputs():
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step()));ctl.tick()
        def failed_snapshot():raise OSError('monitor unavailable')
        d.physical_snapshot=failed_snapshot
        assert not ctl.tick() and not d.owned and ctl.reason.startswith('driver_error:')
    finally:ctl.close()
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step()));ctl.tick()
        assert not ctl.submit({'malformed':True}) and not d.owned
    finally:ctl.close()
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step()));ctl.tick()
        def failed_status(hwnd):raise OSError('window query failed')
        b.status=failed_status
        assert not ctl.submit(chunk(step('next'),chunk_id='gate-error')) and not d.owned
        assert ctl.reason.startswith('driver_error:')
    finally:ctl.close()


def test_hook_parser_tags_foreign_same_channel_and_physical_mouse():
    from legamer.exec.monitor import Win32TakeoverMonitor,KBDLLHOOKSTRUCT,MSLLHOOKSTRUCT
    ctl,b,c,d=setup_controller()
    try:
        ctl.submit(chunk(step()));ctl.tick()
        monitor=Win32TakeoverMonitor(ctl,armed=True,api=object())
        own=KBDLLHOOKSTRUCT(0x41,0x1e,0x10,0,TAG);monitor.handle_keyboard(0x100,own)
        assert not ctl.stop_event.is_set()
        foreign=KBDLLHOOKSTRUCT(0x41,0x1e,0,0,0);monitor.handle_keyboard(0x100,foreign)
        assert ctl.stopped.wait(.5) and not any(x['kind']=='up' for x in d.calls)
    finally:ctl.close()
    ctl,b,c,d=setup_controller()
    try:
        monitor=Win32TakeoverMonitor(ctl,armed=True,api=object());mouse=MSLLHOOKSTRUCT()
        mouse.flags=1;mouse.dwExtraInfo=TAG;monitor.handle_mouse(0x200,mouse)
        assert not ctl.stop_event.is_set()
        mouse.flags=0;mouse.dwExtraInfo=0;monitor.handle_mouse(0x200,mouse)
        assert ctl.stopped.wait(.5) and ctl.reason=='takeover'
        with pytest.raises(RuntimeError):monitor.start()
    finally:ctl.close()
