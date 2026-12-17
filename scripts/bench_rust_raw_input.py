"""10k fixed-packet CPU ABBA; never registers OS input or measures live completeness."""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
import ctypes as C
import json,statistics,time,argparse
from dataclasses import dataclass
from pathlib import Path
from legamer.capture.raw_input import RawHeader,RawMouse,RawInputObserver
from legamer.capture.rust_raw_input import _load_native,parse_packet_native,RustRawInputCollector
from legamer.capture.backend import WindowState

def main():
    ap=argparse.ArgumentParser();ap.add_argument('--output',type=Path,required=True);args=ap.parse_args()
    lib=_load_native()
    if lib is None:raise RuntimeError('build Rust runtime first')
    mouse=RawMouse();mouse.dx=3;mouse.dy=-1
    packet=bytes(RawHeader(0,C.sizeof(RawHeader)+C.sizeof(mouse),None,0))+bytes(mouse)
    class Clock:
        t=0
        def now_ns(self):self.t+=1;return self.t
    class Backend:
        state=WindowState(123,42,width=320,height=240,origin_x=10,origin_y=20,cursor_x=40,cursor_y=50,cursor_visible=True)
        def status(self,hwnd):return self.state
    clock=Clock();backend=Backend();ob=RawInputObserver(123,backend,clock,enabled=True,action_format=ACTION_WIRE_FORMAT,motion_profile='GAME_RAW_COUNTS')
    ob.queue_limit=20000;ob.poll(backend.state,clock)
    def python():
        ob.queue.clear()
        for _ in range(10000):ob.handle_raw(packet)
        assert len(ob.queue)==10000 and sum(e.value[0] for e in ob.queue)==30000
    def rust_parser():
        total=0
        for _ in range(10000):total+=parse_packet_native(packet,motion_profile='GAME_RAW_COUNTS')[0][0].dx
        assert total==30000
    lib.legamer_raw_buffer_create.argtypes=[C.c_uint32,C.POINTER(C.c_size_t)];lib.legamer_raw_buffer_create.restype=C.c_int32
    lib.legamer_raw_buffer_feed.argtypes=[C.c_size_t,C.POINTER(C.c_uint8),C.c_uint32,C.c_uint32,C.c_int64,C.c_int32];lib.legamer_raw_buffer_feed.restype=C.c_int32
    handle=C.c_size_t();assert lib.legamer_raw_buffer_create(8192,C.byref(handle))==0
    collector=RustRawInputCollector(lib,8192);collector.handle=handle.value
    payload=packet*50;buf=(C.c_uint8*len(payload)).from_buffer_copy(payload)
    def batch():
        collector.set_epoch(True,backend.state.geometry,(30,30),True);count=total=0
        for k in range(200):
            assert lib.legamer_raw_buffer_feed(handle.value,buf,len(packet),50,50*k,1)==0
            events=collector.drain();count+=len(events);total+=sum(e.dx for e in events)
        assert count==10000 and total==30000
    funcs={'python_callback':python,'rust_parser_per_packet':rust_parser,'rust_batch50_ring_drain':batch}
    rows={k:[] for k in funcs}
    try:
        for fn in funcs.values():fn()
        # Same host, 8 ABBA blocks; each timed call processes the same 10,000 packets.
        for candidate in ('rust_parser_per_packet','rust_batch50_ring_drain'):
            for _ in range(8):
                for name in ('python_callback',candidate,candidate,'python_callback'):
                    start=time.perf_counter_ns();funcs[name]();rows[name].append((time.perf_counter_ns()-start)/1e6)
    finally:collector.stop();ob.close()
    result={'packets_per_trial':10000,'batch_size':50,'live_hooks':False,'runs_ms':rows,'summary':{}}
    for name,values in rows.items():
        s=sorted(values);result['summary'][name]={'p50_ms':statistics.median(s),'p95_ms':s[min(len(s)-1,int(.95*len(s)))],'trials':len(s)}
    result['limits']='Synthetic replay + mapping cost; no actual 1000Hz hardware/thread/GIL interference or live packet completeness measured.'
    args.output.parent.mkdir(parents=True,exist_ok=True);args.output.write_text(json.dumps(result,indent=2),encoding='utf8')
    print(json.dumps(result['summary']))

if __name__=='__main__':main()
