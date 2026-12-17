"""Pure packets and injected collectors only; never register live raw input."""
import ctypes as C
from dataclasses import replace
import json,os,subprocess,sys
import pytest
from legamer.capture.raw_input import RawInputObserver,RawHeader,RawMouse,RawKeyboard
from legamer.capture.rust_raw_input import RawInputEventC,_load_native,parse_packet_native,event_value
from legamer.core.native_channels import PHYSICAL_SCAN_CODES
from test_step3 import FakeClock,FakeBackend

def packet(kind,value):
    data=bytes(value);return bytes(RawHeader(kind,C.sizeof(RawHeader)+len(data),None,0))+data

def observer(profile='GAME_RAW_COUNTS'):
    c=FakeClock();b=FakeBackend(c)
    ob=RawInputObserver(123,b,c,enabled=True,action_format='action-v2',motion_profile=profile)
    ob.state_reader=lambda:([False]*112,[True]*112)
    ob.poll(b.state,c)
    return ob,b,c

@pytest.fixture(scope='module')
def lib():
    value=_load_native()
    if value is None:pytest.skip('build optional Rust runtime first')
    return value

def test_no_native_load_on_import():
    code="import ctypes; ctypes.CDLL=lambda *a,**k:(_ for _ in ()).throw(AssertionError('DLL loaded')); import legamer.capture.rust_raw_input; import legamer.capture.raw_input; print('no load')"
    p=subprocess.run([sys.executable,'-B','-c',code],capture_output=True,text=True)
    assert p.returncode==0,p.stderr
    assert 'no load' in p.stdout

@pytest.mark.parametrize('scan',sorted(set(PHYSICAL_SCAN_CODES.values())))
@pytest.mark.parametrize('up',[False,True])
def test_keyboard_all_registry(lib,scan,up):
    ob,b,c=observer()
    vk=0x15 if scan==0xf2 else 0x19 if scan==0xf1 else 0x41
    key=RawKeyboard(scan&255,int(up)|(2 if scan&0xe000 else 0),0,vk,0,0)
    data=packet(1,key);ob.handle_raw(data)
    actual=[(e.kind,e.channel,e.value) for e in ob.queue]
    events,_=parse_packet_native(data,motion_profile='GAME_RAW_COUNTS')
    assert [event_value(e,ob.scan_names) for e in events]==actual

@pytest.mark.parametrize('scan,flags,vk,extra',[(0x2a,2,0x10,0),(0x36,2,0xff,0),(0x45,4,0x13,0),(0,4,3,0),(0,0,0x15,0),(0,0,0x19,0),(0,0,0xff,0),(0x1e,0,65,0x4c474d52),(0x54,0,65,0),(0x55,0,65,0),(0x45,4,65,0),(1,0,0,0)])
def test_keyboard_special(lib,scan,flags,vk,extra):
    ob,b,c=observer();data=packet(1,RawKeyboard(scan,flags,0,vk,0,extra));ob.handle_raw(data)
    events,_=parse_packet_native(data,motion_profile='GAME_RAW_COUNTS')
    assert [event_value(e,ob.scan_names) for e in events]==[(e.kind,e.channel,e.value) for e in ob.queue]

@pytest.mark.parametrize('profile',['GAME_RAW_COUNTS','UI_PIXEL'])
@pytest.mark.parametrize('buttons',[0,1,2,4,8,16,32,64,128,256,512,0x3ff,0x400,0x800,0xfff])
@pytest.mark.parametrize('wheel',[60,120,65536-60])
def test_mouse_parity(lib,profile,buttons,wheel):
    ob,b,c=observer(profile);last=ob.last_cursor
    b.state=replace(b.state,cursor_x=b.state.cursor_x+3,cursor_y=b.state.cursor_y+2)
    m=RawMouse();m.dx=3;m.dy=2;m.button.flags=buttons;m.button.data=wheel
    data=packet(0,m);ob.handle_raw(data)
    events,next_cursor=parse_packet_native(data,motion_profile=profile,cursor=(b.state.cursor_x,b.state.cursor_y),last_cursor=last,geometry=b.state.geometry)
    assert [event_value(e,ob.scan_names) for e in events]==[(e.kind,e.channel,e.value) for e in ob.queue]
    if ob.accepting:assert next_cursor==ob.last_cursor

@pytest.mark.parametrize('absolute,extra,outside',[(True,0,False),(False,0x4c474d52,False),(False,0,True)])
@pytest.mark.parametrize('profile',['GAME_RAW_COUNTS','UI_PIXEL'])
def test_mouse_rejections(lib,absolute,extra,outside,profile):
    ob,b,c=observer(profile);last=ob.last_cursor
    if outside:b.state=replace(b.state,cursor_x=b.state.origin_x-1)
    m=RawMouse();m.flags=int(absolute);m.extra=extra;m.dx=3;m.button.flags=1
    data=packet(0,m);ob.handle_raw(data)
    events,_=parse_packet_native(data,motion_profile=profile,cursor=(b.state.cursor_x,b.state.cursor_y),last_cursor=last,geometry=b.state.geometry)
    assert [event_value(e,ob.scan_names) for e in events]==[(e.kind,e.channel,e.value) for e in ob.queue]

def test_bad_packets_and_capacity(lib):
    valid=packet(1,RawKeyboard(30,0,0,65,0,0))
    bad=[b'',b'bad',valid[:-1],packet(1,b'x'),packet(0,b'x')]
    for data in bad:
        with pytest.raises(ValueError):parse_packet_native(data)
    with pytest.raises(ValueError,match='-4'):parse_packet_native(valid,capacity=0)
    assert lib.legamer_rt_version()==lib.legamer_rt_raw_input_version()==1
    assert C.sizeof(RawInputEventC)==40

def test_parser_default_geometry(lib):
    events,cursor=parse_packet_native(packet(0,RawMouse()))
    assert events==() and cursor==(0,0)

def test_native_start_guard_and_invalid_handles(lib,monkeypatch):
    monkeypatch.setenv('LEGAMER_TEST_NO_OS_INPUT','1')
    handle=C.c_size_t(99)
    assert lib.legamer_raw_input_start(123,1,0,0,8,C.byref(handle))==-10 and handle.value==0
    assert lib.legamer_raw_input_stop(99999)==-1
    assert lib.legamer_raw_input_set_epoch(99999,1,0,0,1,1,0,0,0,0)==-1

class Collector:
    def __init__(self):self.events=[];self.epochs=[];self.stopped=False;self.error=None
    def drain(self):
        if self.error:raise RuntimeError(self.error)
        events=self.events;self.events=[];return events
    def set_epoch(self,*args):self.epochs.append(args)
    def stop(self):self.stopped=True

def test_batched_poll_reset_control_close():
    ob,b,c=observer();collector=Collector();ob._rust_collector=collector
    c.origin_ticks=100;c.frequency=1_000_000_000;c.t=200
    collector.events=[RawInputEventC(qpc_ticks=150,kind=3,dx=2,dy=-1),RawInputEventC(qpc_ticks=130,kind=1,scan_or_btn=30,vk=65)]
    events=ob.poll(b.state,c)
    assert [(e.kind,e.occurred_ns,e.available_ns) for e in events]==[('move',50,200),('down',50,200)]
    assert not collector.epochs # Stable epochs must not overwrite native cursor every 20Hz drain.
    ob.set_control_source('user_takeover');assert collector.epochs[-1][-1] is True
    assert ob.queue[-1].kind=='boundary'
    ob.reset();assert collector.epochs[-1][-1] is True and not ob.queue
    ob.close();assert collector.stopped and ob.closed

def test_native_boundary_and_overflow():
    ob,b,c=observer();collector=Collector();ob._rust_collector=collector
    c.origin_ticks=0;c.frequency=1_000_000_000;c.t=10
    collector.events=[RawInputEventC(qpc_ticks=8,kind=6,subkind=8)]
    events=ob.poll(b.state,c)
    assert [e.kind for e in events]==['boundary','input_state'] and collector.epochs
    collector.error='input queue overflow; observation completeness lost'
    with pytest.raises(RuntimeError,match='completeness lost'):ob.poll(b.state,c)
    assert not ob.accepting

def test_disable_and_start_no_hooks(monkeypatch):
    from legamer.capture import rust_raw_input as bridge
    monkeypatch.setenv('LEGAMER_NO_RUST_RT','1');assert bridge._load_native() is None
    ob,b,c=observer();monkeypatch.setenv('LEGAMER_TEST_NO_OS_INPUT','1')
    with pytest.raises(PermissionError):ob.start()
    ob.close()

def synthetic_buffer(lib,limit):
    lib.legamer_raw_buffer_create.argtypes=[C.c_uint32,C.POINTER(C.c_size_t)];lib.legamer_raw_buffer_create.restype=C.c_int32
    lib.legamer_raw_buffer_feed.argtypes=[C.c_size_t,C.POINTER(C.c_uint8),C.c_uint32,C.c_uint32,C.c_int64,C.c_int32];lib.legamer_raw_buffer_feed.restype=C.c_int32
    handle=C.c_size_t();assert lib.legamer_raw_buffer_create(limit,C.byref(handle))==0
    assert lib.legamer_raw_input_set_epoch(handle.value,1,10,20,320,240,1,30,30,1)==0
    return handle.value

def test_real_native_ring_overflow_sticky_and_drain(lib):
    from legamer.capture.rust_raw_input import RustRawInputCollector
    handle=synthetic_buffer(lib,2)
    collector=RustRawInputCollector(lib,2);collector.handle=handle
    m=RawMouse();m.dx=1;data=packet(0,m)*3;buf=(C.c_uint8*len(data)).from_buffer_copy(data)
    try:
        assert lib.legamer_raw_buffer_feed(handle,buf,len(data)//3,3,10,1)==-3
        with pytest.raises(RuntimeError,match='completeness lost'):collector.drain()
        collector.set_epoch(True,(320,240,10,20),(30,30),True)
        with pytest.raises(RuntimeError,match='completeness lost'):collector.drain()
    finally:collector.stop()
    assert not collector.handle

def test_native_batch_replay_counts_timestamps_and_reset(lib):
    from legamer.capture.rust_raw_input import RustRawInputCollector
    collector=RustRawInputCollector(lib,64);collector.handle=synthetic_buffer(lib,64)
    m=RawMouse();m.dx=7;m.dy=-2;m.button.flags=64
    data=packet(0,m)*25;buf=(C.c_uint8*len(data)).from_buffer_copy(data)
    try:
        assert lib.legamer_raw_buffer_feed(collector.handle,buf,len(data)//25,25,1000,1)==0
        events=collector.drain()
        assert len(events)==50 and sum(e.dx for e in events)==175
        assert [e.qpc_ticks for e in events]==[t for t in range(1000,1025) for _ in range(2)]
        assert collector.drain()==()
        assert lib.legamer_raw_buffer_feed(collector.handle,buf,len(data)//25,25,2000,1)==0
        collector.drain()
        assert events[0].qpc_ticks==1000  # Returned records must not alias reused native output buffer.
        collector.set_epoch(False,None,None,True)
        assert lib.legamer_raw_buffer_feed(collector.handle,buf,len(data)//25,25,2000,1)==0
        assert collector.drain()==()
    finally:collector.stop()

def test_availability_after_drain_and_invalidation_clear():
    ob,b,c=observer();collector=Collector();ob._rust_collector=collector
    c.origin_ticks=0;c.frequency=1_000_000_000;c.t=100
    def drain():
        c.t=200
        return [RawInputEventC(qpc_ticks=150,kind=3,dx=1)]
    collector.drain=drain
    event=ob.poll(b.state,c)[0]
    assert event.occurred_ns==150 and event.available_ns==200
    ob._invalidate('focus_lost')
    assert collector.epochs[-1][-1] is True and not ob.accepting

class Function:
    def __init__(self,fn=lambda *args:1):self.fn=fn;self.calls=[]
    def __call__(self,*args):self.calls.append(args);return self.fn(*args)

def test_python_fallback_does_not_steal_or_remove_foreign_registration(monkeypatch):
    from legamer.capture.raw_input import RawDevice
    class API:
        def __init__(self):self.functions={}
        def __getattr__(self,name):return self.functions.setdefault(name,Function())
    user=API();kernel=API()
    def registered(data,count,size):
        if data is None:C.cast(count,C.POINTER(C.c_uint32))[0]=1;return 0
        data[0]=RawDevice(1,2,0x100,888);return 1
    user.functions['GetRegisteredRawInputDevices']=Function(registered)
    monkeypatch.setattr(C,'WinDLL',lambda name,**kw:user if name=='user32' else kernel)
    ob,b,c=observer();ob._run()
    assert 'already owned' in ob.error and ob.ready.is_set()
    assert not user.RegisterRawInputDevices.calls and not user.CreateWindowExW.calls

def test_python_teardown_removes_only_still_owned_devices(monkeypatch):
    from legamer.capture.raw_input import RawDevice
    class API:
        def __init__(self):self.functions={}
        def __getattr__(self,name):return self.functions.setdefault(name,Function())
    user=API();kernel=API();queries=[0]
    def registered(data,count,size):
        if data is None:
            queries[0]+=1;C.cast(count,C.POINTER(C.c_uint32))[0]=0 if queries[0]==1 else 2;return 0
        data[0]=RawDevice(1,2,0x100,888);data[1]=RawDevice(1,6,0x100,999);return 2
    user.functions.update(GetRegisteredRawInputDevices=Function(registered),CreateWindowExW=Function(lambda *a:999),GetMessageW=Function(lambda *a:0))
    calls=[]
    def register(devices,count,size):calls.append([(devices[i].usage,devices[i].flags,devices[i].target) for i in range(count)]);return 1
    user.functions['RegisterRawInputDevices']=Function(register)
    monkeypatch.setattr(C,'WinDLL',lambda name,**kw:user if name=='user32' else kernel)
    ob,b,c=observer();ob._run()
    assert calls[0]==[(2,0x100,999),(6,0x100,999)]
    assert calls[1]==[(6,1,None)] and user.DestroyWindow.calls==[(999,)]
