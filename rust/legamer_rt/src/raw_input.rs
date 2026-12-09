//! ABI1 physical input collection. No Python callbacks or per-packet allocations.
use std::{collections::{HashMap, VecDeque}, sync::{Arc, Mutex, OnceLock, atomic::{AtomicUsize, Ordering}}, thread::JoinHandle};

#[repr(C)]
#[derive(Clone, Copy, Default, Debug, PartialEq)]
pub struct RawInputEventC {
    pub qpc_ticks: i64, pub kind: u8, pub subkind: u8, pub flags: u16,
    pub scan_or_btn: u16, pub vk: u16, pub dx: i32, pub dy: i32,
    pub wheel: i16, pub cursor_x: i32, pub cursor_y: i32, pub extra: u32,
}
#[no_mangle]
pub extern "C" fn legamer_rt_raw_input_version() -> u32 { 1 }
fn u16_at(d: &[u8], n: usize) -> u16 { u16::from_le_bytes(d[n..n+2].try_into().unwrap()) }
fn u32_at(d: &[u8], n: usize) -> u32 { u32::from_le_bytes(d[n..n+4].try_into().unwrap()) }

// Kept in lockstep with core.native_channels.SCANS_V2; parity tests cover every scan.
fn known_scan(scan: u16) -> bool {
    matches!(scan, 0x01..=0x53 | 0x56..=0x58 | 0xf1..=0xf2 |
        0xe01c | 0xe01d | 0xe035 | 0xe037 | 0xe038 | 0xe047 | 0xe048 |
        0xe049 | 0xe04b | 0xe04d | 0xe04f | 0xe050 | 0xe051 | 0xe052 |
        0xe053 | 0xe05b..=0xe05d)
}
#[cfg(test)]
fn parse(d: &[u8], profile: i32, cur: (i32,i32), last: Option<(i32,i32)>,
    origin: (i32,i32), size: (i32,i32)) -> Result<(VecDeque<RawInputEventC>, Option<(i32,i32)>),i32> {
    // This helper is only used by synthetic tests; production uses stack decode below.
    let mut out=[RawInputEventC::default(); 14];
    let (n,next)=decode(d,profile,cur,last,origin,size,&mut out)?;
    Ok((out[..n].iter().copied().collect(),next))
}
fn decode(d: &[u8], profile: i32, cur: (i32,i32), last: Option<(i32,i32)>,
    origin: (i32,i32), size: (i32,i32), out: &mut [RawInputEventC;14]) -> Result<(usize,Option<(i32,i32)>),i32> {
    let header=8+2*std::mem::size_of::<usize>();
    if d.len()<header {return Err(-1)}
    if u32_at(d,4) as usize != d.len() {return Err(-2)}
    if profile!=0 && profile!=1 {return Err(-5)}
    let mut n=0; let mut next=last;
    let mut push=|e| {out[n]=e; n+=1;};
    let payload=&d[header..];
    match u32_at(d,0) {
        1 => {
            if payload.len()<16 {return Err(-3)}
            let scan=u16_at(payload,0); let flags=u16_at(payload,2);let vk=u16_at(payload,6);let extra=u32_at(payload,12);
            if extra==0x4c474d52 || (flags&2!=0 && (scan==0x2a || scan==0x36) && (vk==0x10 || vk==0xff)) {return Ok((0,last))}
            let code=scan | if flags&2!=0 {0xe000} else {0};
            let special=if vk==0x15 {2} else if vk==0x19 {3} else if flags&4!=0 && (vk==0x13 || vk==3) {1} else {0};
            let unknown=special==0 && (flags&4!=0 || !known_scan(code));
            push(RawInputEventC{kind:if unknown {5} else if flags&1!=0 {2} else {1},subkind:if unknown {4} else if special==0 {10} else {special},flags,scan_or_btn:code,vk,extra,..Default::default()});
        },
        0 => {
            if payload.len()<24 {return Err(-3)}
            let flags=u16_at(payload,0);let buttons=u16_at(payload,4);let wheel=u16_at(payload,6) as i16;let extra=u32_at(payload,20);
            if extra==0x4c474d52 {return Ok((0,last))}
            let base=RawInputEventC{flags,extra,cursor_x:cur.0,cursor_y:cur.1,..Default::default()};
            if profile==1 {
                if flags&1!=0 {push(RawInputEventC{kind:5,subkind:5,..base});return Ok((n,last))}
                let dx=u32_at(payload,12) as i32;let dy=u32_at(payload,16) as i32;
                if dx!=0 || dy!=0 {push(RawInputEventC{kind:3,dx,dy,..base});}
            } else {
                let x=cur.0 as i64-origin.0 as i64;let y=cur.1 as i64-origin.1 as i64;
                if size.0<=0 || size.1<=0 || x<0 || y<0 || x>=size.0 as i64 || y>=size.1 as i64 {
                    push(RawInputEventC{kind:5,subkind:7,..base});return Ok((n,last))
                }
                let point=(x as i32,y as i32);
                if let Some(last)=last {
                    let dx=point.0.checked_sub(last.0).ok_or(-5)?;let dy=point.1.checked_sub(last.1).ok_or(-5)?;
                    if dx!=0 || dy!=0 {push(RawInputEventC{kind:3,dx,dy,..base});}
                }
                next=Some(point);
            }
            for i in 0..5 {
                if buttons&(1<<(2*i))!=0 {push(RawInputEventC{kind:1,scan_or_btn:i,..base});}
                if buttons&(2<<(2*i))!=0 {push(RawInputEventC{kind:2,scan_or_btn:i,..base});}
            }
            if buttons&0x400!=0 {push(RawInputEventC{kind:4,wheel,..base});}
            if buttons&0x800!=0 {push(RawInputEventC{kind:5,subkind:6,wheel,..base});}
        }, _=>{}
    }
    Ok((n,next))
}

/// All pointers are caller-owned for the duration of this call. No OS access.
#[no_mangle]
pub unsafe extern "C" fn legamer_raw_parse_packet(data:*const u8,len:u32,profile:i32,cx:i32,cy:i32,last_valid:i32,
    lx:i32,ly:i32,ox:i32,oy:i32,w:i32,h:i32,out:*mut RawInputEventC,cap:u32,count:*mut u32,nx:*mut i32,ny:*mut i32,nvalid:*mut i32)->i32 {
    if data.is_null() || count.is_null() || nx.is_null() || ny.is_null() || nvalid.is_null() || (cap>0 && out.is_null()) || len>65536 {return -5}
    *count=0;*nx=lx;*ny=ly;*nvalid=last_valid;
    let mut events=[RawInputEventC::default();14];
    let result=decode(std::slice::from_raw_parts(data,len as usize),profile,(cx,cy),if last_valid!=0 {Some((lx,ly))}else{None},(ox,oy),(w,h),&mut events);
    match result {
        Err(code)=>code,
        Ok((n,next))=>{
            if n>cap as usize {return -4}
            if n>0 {std::ptr::copy_nonoverlapping(events.as_ptr(),out,n)}
            *count=n as u32;
            if let Some((x,y))=next {*nx=x;*ny=y;*nvalid=1}else{*nvalid=0}
            0
        }
    }
}

struct Queue {
    events:VecDeque<RawInputEventC>, limit:usize, accepting:bool, overflow:bool,error:i32,
    origin:(i32,i32),size:(i32,i32),last:Option<(i32,i32)>,
}
impl Queue {
    fn new(limit:usize)->Self {Self{events:VecDeque::with_capacity(limit),limit,accepting:false,overflow:false,error:0,origin:(0,0),size:(0,0),last:None}}
    fn push(&mut self,event:RawInputEventC) {
        if self.events.len()==self.limit {self.overflow=true;self.accepting=false;self.last=None;return}
        self.events.push_back(event);
    }
    fn ingest(&mut self,data:&[u8],profile:i32,cursor:(i32,i32),ticks:i64) {
        if !self.accepting{return}
        let mut events=[RawInputEventC::default();14];
        match decode(data,profile,cursor,self.last,self.origin,self.size,&mut events) {
            Err(code)=>{self.error=code;self.accepting=false},
            Ok((n,next))=>{self.last=next;for event in &mut events[..n]{event.qpc_ticks=ticks;self.push(*event);if event.kind==5 {self.accepting=false;self.last=None}if !self.accepting {break}}}
        }
    }
}
struct Collector {queue:Arc<Mutex<Queue>>,tid:u32,worker:Option<JoinHandle<()>>}
static HANDLES:OnceLock<Mutex<HashMap<usize,Collector>>>=OnceLock::new();
static NEXT:AtomicUsize=AtomicUsize::new(1);
fn handles()->&'static Mutex<HashMap<usize,Collector>> {HANDLES.get_or_init(||Mutex::new(HashMap::new()))}

/// Synthetic packet replay only: no window, registration, clock or worker thread.
#[no_mangle]
pub unsafe extern "C" fn legamer_raw_buffer_create(limit:u32,out:*mut usize)->i32 {
    if out.is_null() || limit==0 || limit>1_048_576{return -1}
    let id=NEXT.fetch_add(1,Ordering::Relaxed);
    handles().lock().unwrap().insert(id,Collector{queue:Arc::new(Mutex::new(Queue::new(limit as usize))),tid:0,worker:None});*out=id;0
}
/// Fixed-stride synthetic packet batch. QPC ticks are supplied by the caller.
#[no_mangle]
pub unsafe extern "C" fn legamer_raw_buffer_feed(handle:usize,data:*const u8,stride:u32,count:u32,ticks:i64,profile:i32)->i32 {
    if data.is_null() || stride>65536 || stride<8 || count>10000 || !(0..=1).contains(&profile){return -1}
    let map=handles().lock().unwrap();let Some(c)=map.get(&handle)else{return -1};
    if c.worker.is_some(){return -2} // Cannot inject synthetic packets into a physical collector.
    let mut q=c.queue.lock().unwrap();
    for i in 0..count as usize {
        let t=match ticks.checked_add(i as i64){Some(v)=>v,None=>return -1};
        let bytes=std::slice::from_raw_parts(data.add(i*stride as usize),stride as usize);
        let origin=q.origin;q.ingest(bytes,profile,origin,t);
        if q.overflow || q.error!=0 {break}
    }
    if q.overflow {-3}else{q.error}
}

#[no_mangle]
pub unsafe extern "C" fn legamer_raw_input_start(hwnd:usize,pid:u32,profile:i32,monitor:i32,limit:u32,out:*mut usize)->i32 {
    if out.is_null(){return -1} *out=0;
    if std::env::var("LEGAMER_TEST_NO_OS_INPUT").as_deref()==Ok("1"){return -10}
    if limit==0 || limit>1_048_576 || !(0..=1).contains(&profile) || !(0..=1).contains(&monitor) || (profile==1 && monitor!=0) {return -1}
    #[cfg(windows)] {
        let mut map=handles().lock().unwrap();
        // Raw device registration is process-global; never silently steal it.
        if !map.is_empty(){return -11}
        let q=Arc::new(Mutex::new(Queue::new(limit as usize)));
        let (tx,rx)=std::sync::mpsc::sync_channel(1);let queue=q.clone();
        let worker=std::thread::spawn(move||win::run(queue,hwnd,pid,profile,monitor!=0,tx));
        match rx.recv() {
            Ok(Ok(tid))=>{let id=NEXT.fetch_add(1,Ordering::Relaxed);map.insert(id,Collector{queue:q,tid,worker:Some(worker)});*out=id;0},
            Ok(Err(code))=>{let _=worker.join();code},
            _=>{let _=worker.join();-2}
        }
    }
    #[cfg(not(windows))] {-20}
}
#[no_mangle]
pub extern "C" fn legamer_raw_input_set_epoch(handle:usize,accepting:i32,ox:i32,oy:i32,w:i32,h:i32,valid:i32,cx:i32,cy:i32,clear:i32)->i32 {
    let map=handles().lock().unwrap();let Some(c)=map.get(&handle)else{return -1};let mut q=c.queue.lock().unwrap();
    if clear!=0 {q.events.clear();} // Loss flags are sticky: only a new collector can clear them.
    q.accepting=accepting!=0 && !q.overflow && q.error==0;q.origin=(ox,oy);q.size=(w,h);q.last=if valid!=0 {Some((cx,cy))}else{None};0
}
#[no_mangle]
pub unsafe extern "C" fn legamer_raw_input_drain(handle:usize,out:*mut RawInputEventC,cap:u32,count:*mut u32,overflow:*mut i32,error:*mut i32)->i32 {
    if count.is_null() || overflow.is_null() || error.is_null() || (cap!=0 && out.is_null()){return -1}
    *count=0;let map=handles().lock().unwrap();let Some(c)=map.get(&handle)else{return -1};let mut q=c.queue.lock().unwrap();
    *overflow=q.overflow as i32;*error=q.error;
    let n=(cap as usize).min(q.events.len());for i in 0..n {*out.add(i)=q.events.pop_front().unwrap();}*count=n as u32;0
}
#[no_mangle]
pub extern "C" fn legamer_raw_input_stop(handle:usize)->i32 {
    let mut map=handles().lock().unwrap();let Some(c)=map.get_mut(&handle)else{return -1};
    #[cfg(windows)] {if c.worker.as_ref().is_some_and(|t|!t.is_finished()) && unsafe{win::PostThreadMessageW(c.tid,0x12,0,0)}==0 {return -2}}
    if let Some(worker)=c.worker.take(){if worker.join().is_err(){map.remove(&handle);return -3}}
    let cleanup_failed=c.queue.lock().unwrap().error==-47;
    map.remove(&handle);if cleanup_failed {-47}else{0}
}

#[cfg(windows)]
mod win {
    use super::*;
    use std::{ffi::c_void,ptr::{null,null_mut}};
    type H= *mut c_void;
    use crate::win::{Point,Rect,GetCursorPos,GetClientRect,ClientToScreen,GetForegroundWindow,IsWindow,IsWindowVisible,IsIconic,GetWindowThreadProcessId,SetThreadDpiAwarenessContext};
    #[repr(C)] struct Msg{hwnd:H,msg:u32,wp:usize,lp:isize,time:u32,pt:Point,private:u32}
    #[repr(C)] struct Wc{style:u32,proc:unsafe extern "system" fn(H,u32,usize,isize)->isize,cls:i32,win:i32,instance:H,icon:H,cursor:H,bg:H,menu:*const u16,name:*const u16}
    #[repr(C)] struct Device{page:u16,usage:u16,flags:u32,target:H}
    #[link(name="user32")] extern "system" {
        fn RegisterClassW(w:*const Wc)->u16;fn UnregisterClassW(n:*const u16,i:H)->i32;
        fn CreateWindowExW(ex:u32,c:*const u16,t:*const u16,s:u32,x:i32,y:i32,w:i32,h:i32,p:H,m:H,i:H,param:H)->H;
        fn DestroyWindow(w:H)->i32;fn DefWindowProcW(w:H,m:u32,wp:usize,lp:isize)->isize;
        fn SetWindowLongPtrW(w:H,index:i32,v:isize)->isize;fn GetWindowLongPtrW(w:H,index:i32)->isize;
        fn GetMessageW(msg:*mut Msg,w:H,min:u32,max:u32)->i32;fn TranslateMessage(m:*const Msg)->i32;fn DispatchMessageW(m:*const Msg)->isize;
        fn RegisterRawInputDevices(d:*const Device,n:u32,size:u32)->i32;
        fn GetRawInputData(h:H,cmd:u32,data:H,size:*mut u32,header:u32)->u32;
        fn GetRegisteredRawInputDevices(d:*mut Device,n:*mut u32,size:u32)->u32;
        pub fn PostThreadMessageW(t:u32,m:u32,wp:usize,lp:isize)->i32;
    }
    #[link(name="kernel32")] extern "system" {fn GetModuleHandleW(n:*const u16)->H;fn GetCurrentThreadId()->u32;fn QueryPerformanceCounter(v:*mut i64)->i32;}
    struct Context{queue:Arc<Mutex<Queue>>,hwnd:usize,pid:u32,profile:i32,monitor:bool}
    unsafe fn registrations()->Result<Vec<Device>,i32> {
        let mut n=0;
        if GetRegisteredRawInputDevices(null_mut(),&mut n,std::mem::size_of::<Device>() as u32)==u32::MAX || n>4096{return Err(-41)}
        let mut devices:Vec<Device>=(0..n).map(|_|Device{page:0,usage:0,flags:0,target:null_mut()}).collect();
        if n>0 {
            let got=GetRegisteredRawInputDevices(devices.as_mut_ptr(),&mut n,std::mem::size_of::<Device>() as u32);
            if got==u32::MAX || got as usize>devices.len(){return Err(-41)}
            devices.truncate(got as usize);
        }
        Ok(devices)
    }
    unsafe extern "system" fn proc(hwnd:H,message:u32,wp:usize,lp:isize)->isize {
        if message==0xff {
            let ptr=GetWindowLongPtrW(hwnd,-21) as *const Context;
            if !ptr.is_null() {collect(&*ptr,lp as H)}
        }
        DefWindowProcW(hwnd,message,wp,lp)
    }
    unsafe fn collect(ctx:&Context,raw:H) {
        let mut q=ctx.queue.lock().unwrap();if !q.accepting{return}
        let mut ticks=0;if QueryPerformanceCounter(&mut ticks)==0 {q.error=-30;q.accepting=false;return}
        let mut cursor=Point::default();let mut origin=Point::default();let mut rect=Rect::default();let mut pid=0;
        let target=ctx.hwnd as isize;
        let reason=if ctx.monitor {
            if GetCursorPos(&mut cursor)!=0 && cursor.x as i64>=q.origin.0 as i64 && cursor.y as i64>=q.origin.1 as i64 && (cursor.x as i64)<q.origin.0 as i64+q.size.0 as i64 && (cursor.y as i64)<q.origin.1 as i64+q.size.1 as i64 {0}else{7}
        } else {
            GetWindowThreadProcessId(target,&mut pid);
            if IsWindow(target)==0 || pid!=ctx.pid {3}
            else if IsIconic(target)!=0 {5}
            else if IsWindowVisible(target)==0 {4}
            else if GetClientRect(target,&mut rect)==0 || ClientToScreen(target,&mut origin)==0 {3}
            else if rect.right-rect.left<2 || rect.bottom-rect.top<2 {6}
            else if GetForegroundWindow()!=target {1}
            else if (origin.x,origin.y)!=q.origin || (rect.right-rect.left,rect.bottom-rect.top)!=q.size {2}
            else {0}
        };
        if reason!=0 {q.push(RawInputEventC{qpc_ticks:ticks,kind:6,subkind:8,extra:reason,..Default::default()});q.accepting=false;q.last=None;return}
        if ctx.profile==0 && GetCursorPos(&mut cursor)==0 {q.error=-31;q.accepting=false;return}
        #[repr(align(8))] struct Packet([u8;256]);
        let mut buf=Packet([0;256]);let mut size=buf.0.len() as u32;let header=(8+2*std::mem::size_of::<usize>()) as u32;
        let got=GetRawInputData(raw,0x10000003,buf.0.as_mut_ptr() as H,&mut size,header);
        if got==u32::MAX || got as usize>buf.0.len() {q.error=-32;q.accepting=false;return}
        q.ingest(&buf.0[..got as usize],ctx.profile,(cursor.x,cursor.y),ticks);
    }
    pub fn run(queue:Arc<Mutex<Queue>>,hwnd:usize,pid:u32,profile:i32,monitor:bool,tx:std::sync::mpsc::SyncSender<Result<u32,i32>>) {
        unsafe {
            let dpi=SetThreadDpiAwarenessContext(-4);
            if dpi==0{let _=tx.send(Err(-40));return}
            let tid=GetCurrentThreadId();let instance=GetModuleHandleW(null());
            let name:Vec<u16>=format!("leGamerRustRaw-{tid}\0").encode_utf16().collect();
            let wc=Wc{style:0,proc,cls:0,win:0,instance,icon:null_mut(),cursor:null_mut(),bg:null_mut(),menu:null(),name:name.as_ptr()};
            let mut registered=false;let mut raw_registered=false;let mut window=null_mut();
            let ctx=Box::new(Context{queue:queue.clone(),hwnd,pid,profile,monitor});
            let mut initialize=||->Result<(),i32>{
                // Reject existing process-wide mouse/keyboard registrations instead of replacing Qt/another owner.
                if registrations()?.iter().any(|d|d.page==1 && (d.usage==2 || d.usage==6)){return Err(-42)}
                if RegisterClassW(&wc)==0{return Err(-43)}registered=true;
                window=CreateWindowExW(0,name.as_ptr(),name.as_ptr(),0,0,0,0,0,-3isize as H,null_mut(),instance,null_mut());
                if window.is_null(){return Err(-44)}
                SetWindowLongPtrW(window,-21,(&*ctx as *const Context) as isize);
                let devices=[Device{page:1,usage:2,flags:0x100,target:window},Device{page:1,usage:6,flags:0x100,target:window}];
                if RegisterRawInputDevices(devices.as_ptr(),2,std::mem::size_of::<Device>() as u32)==0{return Err(-45)}raw_registered=true;Ok(())
            };
            let result=initialize();let _=tx.send(result.map(|_|tid));
            if result.is_ok(){
                let mut msg:Msg=std::mem::zeroed();loop{let rc=GetMessageW(&mut msg,null_mut(),0,0);if rc<=0{let mut q=queue.lock().unwrap();q.error=-46;q.accepting=false;break}TranslateMessage(&msg);DispatchMessageW(&msg);}
            }
            if raw_registered {
                match registrations() {
                    Ok(devices)=>{
                        let owned:Vec<Device>=devices.into_iter().filter(|d|d.page==1 && (d.usage==2 || d.usage==6) && d.target==window).map(|d|Device{page:d.page,usage:d.usage,flags:1,target:null_mut()}).collect();
                        if !owned.is_empty() && RegisterRawInputDevices(owned.as_ptr(),owned.len() as u32,std::mem::size_of::<Device>() as u32)==0 {queue.lock().unwrap().error=-47;}
                    },Err(_)=>{queue.lock().unwrap().error=-47;}
                }
            }
            if !window.is_null(){SetWindowLongPtrW(window,-21,0);DestroyWindow(window);}
            if registered{UnregisterClassW(name.as_ptr(),instance);}SetThreadDpiAwarenessContext(dpi);
        }
    }
}
#[cfg(test)] mod tests {
    use super::*;
    #[test] fn bounded_loss_is_sticky(){let mut q=Queue::new(1);q.accepting=true;q.push(Default::default());q.push(Default::default());assert!(q.overflow);assert!(!q.accepting);assert_eq!(q.events.len(),1);}
    #[test] fn malformed(){assert_eq!(parse(&[],0,(0,0),None,(0,0),(1,1)),Err(-1));}
}
