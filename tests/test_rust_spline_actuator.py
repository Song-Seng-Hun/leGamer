"""Rust/Python parity and fake-driver interruption. Never sends OS input."""
import ctypes as C,json,math,os,random,subprocess,sys
from dataclasses import replace
from pathlib import Path
import pytest
from legamer.exec import spline
from legamer.exec.controller import IntentBinding,SafeExecutionController
from legamer.exec.driver import RecordingFakeDriver,RecordingRelativeDriver,client_to_absolute
from legamer.core.action_v2 import ActionStateV2,ActionStepV2,ActionChunkV2,MotionSpec,quantize_motion,TRUE112
from test_step4 import Backend,Clock
from test_action_v2_execution import cmds,chunk


def test_lazy_import_and_built_abi_version():
    script="import ctypes;ctypes.CDLL=lambda *a,**k:(_ for _ in ()).throw(AssertionError('DLL at import'));import legamer.exec.spline as s;assert s._native is None"
    env=dict(os.environ,PYTHONPATH=str(Path(__file__).resolve().parents[1]/'src'))
    r=subprocess.run([sys.executable,'-B','-c',script],env=env,capture_output=True,text=True);assert r.returncode==0,r.stderr
    lib=spline._load_native();assert lib is not None and lib.legamer_rt_version()==1
    text=(Path(__file__).resolve().parents[1]/'rust/legamer_rt/Cargo.toml').read_text()
    assert text.split('[dependencies]',1)[1].split('[',1)[0].strip()==''


def test_planner_parity_conservation_and_bounding_box_1000_cases():
    rng=random.Random(90210);cases=[]
    for d in ((2**31-1,0),(-2**31,0),(0,0),(271,0),(0,-271),(768,-768),(.5,-.5),(-.3,.3),(27.1,42.8)):
        for prev,next_d in ((None,None),((0,0),(0,0)),((70,0),(0,70)),((-70,0),(70,0)),((1,-1),(-1,1))):cases.append((d,prev,next_d))
    for _ in range(1000):cases.append(((rng.uniform(-768,768),rng.uniform(-768,768)),(rng.uniform(-30,30),rng.uniform(-30,30)),None if rng.random()<.3 else (rng.uniform(-30,30),rng.uniform(-30,30))))
    for k,(d,prev,next_d) in enumerate(cases):
        carry=(rng.uniform(-.5,.5),rng.uniform(-.5,.5));n=(1,2,10,25,64)[k%5];mode='off' if k%7==0 else 'pchip'
        a,c,_=spline.plan_substeps(*d,prev_d=prev,next_d=next_d,carry=carry,substeps=n,mode=mode,backend='python')
        b,e,_=spline.plan_substeps(*d,prev_d=prev,next_d=next_d,carry=carry,substeps=n,mode=mode,backend='rust')
        assert a==b,(k,d,a,b);assert c==pytest.approx(e)
        total,expected=quantize_motion(d,carry);assert tuple(map(sum,zip(*a)))==total and c==expected
        at=[0,0]
        for pair in a:
            for axis in range(2):at[axis]+=pair[axis];assert min(0,total[axis])<=at[axis]<=max(0,total[axis])


def test_121_tick_curve_and_fractional_carry_have_zero_endpoint_drift(monkeypatch):
    moves=[(12.7*math.cos(k*.12),9.3*math.sin(k*.12)) for k in range(121)]
    for backend in ('rust','python'):
        carry=(0.,0.);expected_carry=(0.,0.);at=[0,0];target=[0,0]
        for k,d in enumerate(moves):
            ds,carry,_=spline.plan_substeps(*d,prev_d=moves[k-1] if k else None,next_d=moves[k+1] if k+1<len(moves) else None,carry=carry,backend=backend)
            q,expected_carry=quantize_motion(d,expected_carry)
            for axis in range(2):at[axis]+=sum(x[axis] for x in ds);target[axis]+=q[axis]
        assert at==target and carry==expected_carry
    monkeypatch.setenv('LEGAMER_NO_RUST_RT','1');assert spline.plan_substeps(271,0)[2]=='python'
    with pytest.raises(RuntimeError):spline.plan_substeps(1,0,backend='rust')


@pytest.mark.parametrize('kw',[dict(dx=math.nan),dict(dx=math.inf),dict(dx=2**31),dict(substeps=0),dict(substeps=65),dict(mode='unknown'),dict(backend='unknown'),dict(carry=(1,))])
def test_planner_rejects_invalid_arguments(kw):
    args=dict(dx=1.,dy=2.);args.update(kw)
    for backend in ('python','rust'):
        if 'backend' not in kw:args['backend']=backend
        with pytest.raises(ValueError):spline.plan_substeps(**args)


def make_controller(game=False,mode='pchip'):
    b=Backend();clock=Clock();clock.ms=0;driver=RecordingRelativeDriver() if game else RecordingFakeDriver(action_format='action-v2')
    motion=MotionSpec('GAME_RAW_COUNTS','raw_count',coordinate_transform_id='raw-counts:test') if game else MotionSpec()
    state=ActionStateV2(cursor_uv=(80/319,60/239),cursor_position_valid=not game,supported=TRUE112,profile=motion.profile)
    binding=IntentBinding(123,42,b.state.geometry,'f0',1000,profile=motion.profile,action_format='action-v2',coordinate_transform_id=motion.coordinate_transform_id)
    ctl=SafeExecutionController(binding,backend=b,clock=clock,driver=driver,state=state,motion_interp=mode)
    return ctl,b,clock,driver,motion


@pytest.mark.parametrize('game',[False,True])
@pytest.mark.parametrize('python_only',[False,True])
def test_multistep_continuity_and_carry_commit(game,python_only,monkeypatch):
    if python_only:monkeypatch.setenv('LEGAMER_NO_RUST_RT','1')
    c,b,t,d,m=make_controller(game)
    try:
        assert c.submit(chunk(m,ActionStepV2('0',0,17.3,5.6),ActionStepV2('1',50,4.4,9.2)))
        assert c.tick();t.ms=50;assert c.tick()
        assert c._last_motion_delta==(4.4,9.2)
        assert c.carry==pytest.approx((-.3,-.2))
        if not game:assert c.cursor==(102,75)
        else:assert (sum(x['dx'] for x in d.calls if x['kind']=='move_relative'),sum(x['dy'] for x in d.calls if x['kind']=='move_relative'))==(22,15)
        rows=[x for r in c.ledger.rows for x in r['driver_calls'] if 'substeps_executed' in x];assert len(rows)==2 and all(x['substeps_executed']==10 for x in rows)
    finally:c.close()


@pytest.mark.parametrize('reason',['stop','takeover','focus','lease'])
@pytest.mark.parametrize('game',[False,True])
def test_midcurve_abort_preserves_partial_receipt_and_releases_owned(reason,game):
    c,b,t,d,m=make_controller(game)
    try:
        assert c.submit(chunk(m,ActionStepV2('hold',0,commands=cmds('LMB',1)),ActionStepV2('curve',50,90.3,20.2)))
        assert c.tick() and 'LMB' in d.owned;t.ms=50
        original=d.move_relative if game else d.move_client;count=[0]
        def move(*a):
            row=original(*a);count[0]+=1
            if count[0]==3:
                if reason=='stop':c.request_stop()
                elif reason=='takeover':c.notify_user_input(channel='A')
                elif reason=='focus':b.state=replace(b.state,foreground=False)
                else:t.ms=1000
            return row
        if game:d.move_relative=move
        else:d.move_client=move
        assert not c.tick() and count[0]==3 and not d.owned and c.carry==(0.,0.) and c._last_motion_delta is None
        rows=[x for r in c.ledger.rows for x in r['driver_calls'] if x.get('partial')];assert rows and rows[-1]['substeps_executed']<10
        assert any(r['reason']=='uncertain_or_partial_submission' for r in c.ledger.rows)
    finally:c.close()


def test_default_off_retains_single_move_and_stop_event_atomic_hook():
    c,b,t,d,m=make_controller(mode='off')
    try:assert c.submit(chunk(m,ActionStepV2('one',0,11.,3.))) and c.tick();assert len(d.calls)==1 and d.calls[0]['x']==91
    finally:c.close()
    event=spline.AbortEvent();lib=spline._load_native();flag=C.c_int32()
    event.bind_native(lambda:lib.legamer_rt_request_stop(C.byref(flag)));event.set();assert flag.value==1;event.bind_native(None)
    seen=[];event.bind_native(lambda:seen.append(1));assert seen==[1]


def test_native_win32_guard_and_absolute_scaling_only(monkeypatch):
    lib=spline._load_native();fn=lib.legamer_client_to_absolute
    fn.argtypes=[C.c_double,C.c_double,*([C.c_int32]*8),C.POINTER(C.c_int32),C.POINTER(C.c_int32)];fn.restype=C.c_int32
    for cursor in ((0,0),(80,60),(319,239)):
        x=C.c_int32();y=C.c_int32();assert fn(*cursor,320,240,10,20,-100,-50,2000,1000,C.byref(x),C.byref(y))==0
        assert (x.value,y.value)==client_to_absolute(*cursor,(320,240,10,20),(-100,-50,2000,1000))
    monkeypatch.setenv('LEGAMER_TEST_NO_OS_INPUT','1')
    with pytest.raises(PermissionError):spline.execute_win32_substeps(((1,1),),hwnd=123,pid=42,geometry=(320,240,10,20),cursor=(80,60),stop_event=spline.AbortEvent(),lease_us=100000,armed=True)
    # The DLL itself fails closed even if a caller bypasses the Python wrapper.
    native=lib.legamer_execute_substeps_win32;ptr=C.POINTER(C.c_int32)
    native.argtypes=[ptr,ptr,C.c_int32,C.c_uint32,C.c_size_t,C.c_uint32,*([C.c_int32]*5),C.c_double,C.c_double,ptr,C.c_uint64,C.c_int32,ptr,C.POINTER(C.c_double),C.POINTER(C.c_double)];native.restype=C.c_int32
    a=(C.c_int32*1)(1);flag=C.c_int32();done=C.c_int32(9);x=C.c_double();y=C.c_double()
    assert native(a,a,1,50000,123,42,320,240,10,20,0,80.,60.,C.byref(flag),100000,1,C.byref(done),C.byref(x),C.byref(y))==-11 and done.value==0


def test_pause_resets_previous_tangent_and_delayed_tap_keeps_physical_pulse(monkeypatch):
    c,b,t,d,m=make_controller();seen=[];original=spline.plan_substeps
    def plan(*a,**kw):seen.append(kw.get('prev_d'));return original(*a,**kw)
    monkeypatch.setattr(spline,'plan_substeps',plan)
    try:
        assert c.submit(chunk(m,ActionStepV2('move',0,10.),ActionStepV2('pause',50),ActionStepV2('after',100,10.)))
        assert c.tick();t.ms=50;assert c.tick() and c._last_motion_delta==(0.,0.)
        t.ms=100;assert c.tick() and seen[-1]==(0.,0.)
    finally:c.close()
    c,b,t,d,m=make_controller();move=d.move_client
    def delayed(*a):row=move(*a);t.ms=50;return row
    d.move_client=delayed
    try:
        assert c.submit(chunk(m,ActionStepV2('tap',0,50.,commands=cmds('LMB',3)))) and c.tick()
        assert t.ms==50 and 'LMB' in d.owned
        expiry=t.ms+c.core.pulse_ms
        t.ms=expiry-1;assert c.tick() and 'LMB' in d.owned
        t.ms=expiry;assert c.tick() and not d.owned
    finally:c.close()


@pytest.mark.parametrize('status',[0,1,3,4,5,6,-4])
def test_native_route_progress_and_abort_receipts_with_stub_only(monkeypatch,status):
    c,b,t,d,m=make_controller();d.kind='win32';d.armed=True
    monkeypatch.delenv('LEGAMER_TEST_NO_OS_INPUT',raising=False)
    # This stub is installed before the guard is removed. No SendInput path runs.
    seen=[]
    def execute(deltas,**kw):
        seen.append(kw);n=len(deltas) if status==0 else 3
        return dict(status=status,executed=n,cursor=tuple(kw['cursor'][i]+sum(x[i] for x in deltas[:n]) for i in range(2)))
    monkeypatch.setattr(spline,'execute_win32_substeps',execute)
    try:
        assert c.submit(chunk(m,ActionStepV2('native',0,40.3,20.2)))
        ok=c.tick();assert seen and seen[0]['armed'] and seen[0]['stop_event'] is c.stop_event
        assert ok==(status==0)
        rows=[x for r in c.ledger.rows for x in r['driver_calls'] if x.get('backend')=='rust'];assert rows
        row=rows[-1];assert row['substeps_executed']==(10 if status==0 else 3)
        assert c.cursor==d.cursor and d.expected_positions[-1]==c.cursor
        if status:assert row['partial'] and c.carry==(0.,0.) and c._last_motion_delta is None
    finally:c.close()


def test_noncontiguous_chunk_does_not_reuse_old_motion_tangent(monkeypatch):
    c,b,t,d,m=make_controller();seen=[];original=spline.plan_substeps
    def plan(*a,**kw):seen.append(kw['prev_d']);return original(*a,**kw)
    monkeypatch.setattr(spline,'plan_substeps',plan)
    try:
        assert c.submit(chunk(m,ActionStepV2('first',0,10.))) and c.tick()
        t.ms=200;assert c.submit(chunk(m,ActionStepV2('later',0,10.),start=200,name='later')) and c.tick()
        assert seen[-1]==(0.,0.)
    finally:c.close()


def test_ffi_invalid_planner_args_and_unrepresentable_chord():
    lib=spline._load_native();a=(C.c_int32*64)();x=C.c_double();y=C.c_double()
    args=[1.,2.,0,0.,0.,0,0.,0.,0.,0.,10,1,a,a,C.byref(x),C.byref(y)]
    for index,value in ((0,math.nan),(10,0),(10,65),(11,3),(12,None)):
        bad=list(args);bad[index]=value;assert lib.legamer_pchip_substeps(*bad)!=0
    for backend in ('python','rust'):
        with pytest.raises(ValueError):spline.plan_substeps(0,0,prev_d=(1.7e308,1.7e308),backend=backend)
