"""Causal temporal contract and real spawn/SHM runtime using safe fake backends."""
import json,os,sys,time
from pathlib import Path
from dataclasses import asdict
import numpy as np
import pytest
from multiprocessing.shared_memory import SharedMemory
from legamer.core.frame_stack import RecentFrameStack,FRAME_PERIOD_NS
from legamer.core.schema import FrameRecord
from legamer.core.codec import ActionState,ActionStep,ActionChunk,CHANNELS
from legamer.dataset.window import ObservationAssembler,LeGamerWindowDataset
from legamer.runtime.async_pipeline import AsyncPipeline,AsyncConfig,BackendSpec,SharedLatest


class FakeCapture:
    def __init__(self,age_ms=0):
        assert 'torch' not in sys.modules
        self.seq=0;self.age_ns=int(age_ms*1_000_000)
    def capture(self):
        now=time.monotonic_ns();image=np.full((3,8,8),self.seq%255,np.uint8);self.seq+=1
        return image,now-self.age_ns,time.monotonic_ns()
    def close(self):pass


class FakePolicy:
    accepts_reused_clip = True

    def __init__(self,delay=.13,crash='',stall_after=0):self.delay=delay;self.crash=crash;self.stall_after=stall_after;self.calls=0;self.warmed=False
    def prewarm(self,sample):
        assert sample['images'].shape==(4,3,8,8);self.warmed=True;time.sleep(.02)
    def predict_chunk(self,sample,*,commit_prefix):
        assert self.warmed and sample['frame_stack']==4
        assert all(a<=b<=sample['decision_ns'] for a,b in zip(sample['frame_available_ns'],sample['frame_sample_ns']))
        if self.calls==1 and self.crash:
            if self.crash=='exit':os._exit(7)
            raise RuntimeError('injected model crash')
        if self.stall_after and self.calls>=self.stall_after:time.sleep(.8)
        time.sleep(self.delay);self.calls+=1
        commands=[0]*63;commands[CHANNELS.index('LMB')]=1
        # A valid forecast puts its edge in a still-future slot after simulated compute.
        edge=min(commit_prefix-1,(time.monotonic_ns()-sample['frame_capture_ns'][-1]+49_999_999+75_000_000)//50_000_000)
        steps=tuple(ActionStep(f'{self.calls}:{i}',i*50,commands=tuple(commands) if i==edge else (0,)*63) for i in range(commit_prefix))
        return ActionChunk(f'plan{self.calls}',steps,commit_prefix,profile=sample['state'].profile)
    def close(self):pass


class FakeActuator:
    def __init__(self,audit,held=None):
        assert 'torch' not in sys.modules
        from legamer.exec.controller import SafeExecutionController,IntentBinding
        from legamer.exec.driver import RecordingFakeDriver
        from legamer.capture.backend import WindowState
        from legamer.runtime.async_backends import MonotonicClock
        class Backend:
            def status(self,hwnd):return WindowState(123,42,width=256,height=256)
        self.audit=audit;self.held=held;self.trace=None
        if held is not None:
            import faulthandler
            self.trace=open(audit+'.stacks','w');faulthandler.dump_traceback_later(2,file=self.trace)
        self.driver=RecordingFakeDriver();foreign=tuple(i==CHANNELS.index('A') for i in range(63))
        self.controller=SafeExecutionController(IntentBinding(123,42,(256,256,0,0),'host',time.monotonic_ns()//1_000_000+10_000),backend=Backend(),clock=MonotonicClock(),driver=self.driver,state=ActionState(held=foreign))
    def state(self):return self.controller.core.snapshot()
    def complete_plan(self,reason):return self.controller.complete_plan(reason)
    def submit_plan(self,plan,**kwargs):
        from legamer.runtime.async_backends import SafeActuatorBackend
        return SafeActuatorBackend.submit_plan(self,plan,**kwargs)
    def execute_step(self,step,plan,*,start_ms):
        from dataclasses import replace
        s=replace(step,offset_ms=0)
        return self.controller.submit(ActionChunk(f'{plan.chunk_id}:{s.step_id}:{start_ms}',(s,),1,obs_id='host',profile=plan.profile,start_ms=start_ms,available_at_ms=min(start_ms,time.monotonic_ns()//1_000_000),lease_until_ms=self.controller.binding.lease_until_ms))
    def tick(self):
        result=self.controller.tick()
        if self.held is not None and self.driver.owned:self.held.set()
        return result
    def stop(self,reason):self.controller.stop(reason)
    def close(self):
        self.controller.close()
        if self.trace is not None:
            import faulthandler
            faulthandler.cancel_dump_traceback_later();self.trace.close()
        Path(self.audit).write_text(json.dumps(dict(calls=self.driver.calls,owned=sorted(self.driver.owned),foreign_A=self.controller.core.held[CHANNELS.index('A')],reason=self.controller.reason,closed_ns=time.monotonic_ns())))
        return not self.driver.owned


def test_temporal_padding_bounded_ring_and_irregular_no_future():
    ring=RecentFrameStack();rows=[];images={};assembler=ObservationAssembler(frame_stack=4)
    for i,at in enumerate((0,20,51,80,120,151,180,249)):
        at*=1_000_000;image=np.full((3,8,8),i,np.uint8);fid=f'f{i}'
        rows.append(FrameRecord(fid,'ep','screen',i,at,at,'v'));images[fid]=image
        live=ring.push(image,capture_ns=at,available_ns=at,frame_seq=i,frame_id=fid,target_version='v')
        offline=assembler.assemble('ep',at,rows,images.__getitem__)
        assert live['frame_ids']==offline['frame_ids'] and np.array_equal(live['images'],offline['images'])
        assert live['frame_sample_ns']==offline['frame_sample_ns']
        assert all(a<=t<=at for a,t in zip(live['frame_available_ns'],live['frame_sample_ns']))
        assert len(ring.slots)==4
        assert np.diff(live['frame_requested_ns']).tolist()==[FRAME_PERIOD_NS]*3
    regular=RecentFrameStack()
    for i in range(4):
        clip=regular.push(np.full((3,2,2),i,np.uint8),capture_ns=i*FRAME_PERIOD_NS,available_ns=i*FRAME_PERIOD_NS,frame_seq=i)
        assert clip['images'][:,0,0,0].tolist()==[0]*(4-i)+list(range(1,i+1))
    with pytest.raises(ValueError):assembler.assemble('ep',0,[FrameRecord('future','ep','screen',0,1,1,'v')],images.__getitem__)


def test_recording_replay_window_and_jitter_share_temporal_contract(tmp_path):
    from legamer.dataset.recorder import EpisodeRecorder
    from legamer.envs.synthetic_ui import SyntheticUIEnv,OracleRelativePolicy
    env=SyntheticUIEnv();env.reset(0,'train','drag')
    with EpisodeRecorder(tmp_path,env) as recorder:
        OracleRelativePolicy(overshoot_recovery=True).run(env,on_events=recorder.record_events);recorder.finalize()
    ds=LeGamerWindowDataset(tmp_path,split='train',frame_stack=4,tick_stride_range=(1,3),seed=5)
    same=LeGamerWindowDataset(tmp_path,split='train',frame_stack=4,tick_stride_range=(1,3),seed=5)
    assert ds.index==same.index
    ordered = list(ds.index)
    assert ds.index[-1] == ordered[-1] and ds.index[::-2] == ordered[::-2]
    assert dict(ds.tick_lookup) == {key: i for i, key in enumerate(ordered)}
    with pytest.raises(KeyError):
        _ = ds.tick_lookup[ordered[-1][0], ordered[-1][1] + 1]
    assert any(b[1]-a[1]>1 for a,b in zip(ds.index,ds.index[1:]) if a[0]==b[0])
    for eid,episode in ds.episodes.items():
        decoded={r['frame_id']:obs.image for r,obs in zip(episode['replay'].frames,episode['replay'].observations())}
        ring=RecentFrameStack();next_frame=0
        for index,(which,tick) in enumerate(ds.index):
            if which!=eid:continue
            sample=ds[index];records=episode['replay'].frames
            while next_frame<len(records) and records[next_frame]['available_ns']<=sample['decision_ns']:
                row=records[next_frame];ring.push(decoded[row['frame_id']],capture_ns=row['capture_ns'],available_ns=row['available_ns'],frame_seq=row['frame_seq'],frame_id=row['frame_id'],target_version=row['target_version']);next_frame+=1
            live=ring.snapshot(sample['decision_ns'])
            assert sample['frame_ids']==live['frame_ids'] and np.array_equal(sample['images'],live['images'])
            assert np.diff(sample['frame_requested_ns']).tolist()==[FRAME_PERIOD_NS]*3
            previous = ordered[index - 1] if index else None
            tick_delta = tick - previous[1] if previous and previous[0] == eid else 1
            assert sample['state'].dt == ds.tick_dt[eid, tick] / 1e9 == tick_delta * FRAME_PERIOD_NS / 1e9
        replay=episode['replay'];clips=list(replay.temporal_observations())
        assert clips[0]['images'].shape==(4,3,256,256) and len(clips)==len(replay.frames)


def test_temporal_adapter_and_trainer_boundary_in_fresh_process(tmp_path):
    import subprocess
    program=r'''
import sys,numpy as np
sys.path.insert(0,sys.argv[1])
from legamer.adapters.hnets import HNetBCPolicy
from legamer.core.codec import ActionState,ActionStep
from legamer.dataset.window import ObservationAssembler
from legamer.core.schema import FrameRecord
import torch
from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,CenterSpec
from hnets.vision_hit import VisionHiTConfig
torch.set_num_threads(1);torch.manual_seed(1)
lm=HierarchicalHNetLM(HierarchicalHNetConfig(center=CenterSpec(dim=64,pattern='GA',head_dim=16,lattice_dim=16,gate_rank=16),n_depth_regs=2,attnres_dyn_rank=8))
vc=VisionHiTConfig(t_patch=4,d_lv1=32,d_lv2=48,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,num_slots=2,window_size=2,patch_size=32,ffn_mult=2.)
p=HNetBCPolicy(lm,vision_cfg=vc,vision_backend='hit');shapes=[]
hook=p.vision.patch_embed.proj.register_forward_pre_hook(lambda m,a:shapes.append(tuple(a[0].shape)))
row=FrameRecord('f','ep','screen',0,0,0,'v')
s=ObservationAssembler(frame_stack=4).assemble('ep',0,[row],lambda fid:np.zeros((3,256,256),np.uint8),goal_text='go',state=ActionState())
s.update(target_steps=tuple(ActionStep(str(i),50*i) for i in range(4)),action_loss_mask=np.ones(4,dtype=bool))
loss=p.loss(s)['loss'];loss.backward();assert torch.isfinite(loss) and any(x.grad is not None for x in p.vision.parameters())
assert shapes and all(x==(1,3,4,256,256) for x in shapes)
p.eval();p.reset_memory();before=(p.session.revision,p.session.center_state,p._binding,tuple(p._seen))
p.prewarm(s,steps=3);after=(p.session.revision,p.session.center_state,p._binding,tuple(p._seen));assert before==after
assert p.frame_stack==4 and p.session._auto_cuda_graph is False
print('TEMPORAL_ADAPTER_PREWARM_PASS')
'''
    result=subprocess.run([sys.executable,'-I','-B','-c',program,str(Path(__file__).resolve().parents[1]/'src')],capture_output=True,text=True,timeout=45)
    assert result.returncode==0,result.stdout+result.stderr


def _runtime(tmp_path,**policy):
    audit=tmp_path/'audit.json'
    runtime=AsyncPipeline(BackendSpec(FakeCapture),BackendSpec(FakePolicy,policy),BackendSpec(FakeActuator,dict(audit=str(audit))),config=AsyncConfig(width=8,height=8,horizon=8,join_timeout_s=2.))
    return runtime,audit


@pytest.mark.parametrize("reuse_clip", [False, True])
def test_frame_ring_matches_causal_stack_after_jitter_and_wrap(reuse_clip):
    import multiprocessing as mp
    from legamer.runtime.async_pipeline import SharedFrameRing, _ModelClipCache

    cache = _ModelClipCache() if reuse_clip else None
    ring=SharedFrameRing(AsyncConfig(width=8,height=8),mp.get_context('spawn'))
    legacy=RecentFrameStack(frame_size=(8,8))
    producer=RecentFrameStack(frame_size=(8,8))
    previous=None
    try:
        for seq,available_ms in enumerate((0,20,30,70,95,101,144,167,209,300,600,650,703,754)):
            image=np.full((3,8,8),seq,np.uint8)
            now=available_ms*1_000_000+1
            version='first' if seq<10 else 'changed'
            stamps=dict(capture_ns=now-1,available_ns=now,frame_seq=seq,target_version=version)
            expected=legacy.push(image,**stamps)
            snapshot=legacy.snapshot(now)
            for key,value in expected.items():
                if isinstance(value,np.ndarray):np.testing.assert_array_equal(snapshot[key],value)
                else:assert snapshot[key]==value
            ring.publish_capture(producer,image,frame_id=str(seq),**stamps)
            assert all(frame.image is None for frame in (*producer.slots,producer.latest))
            image.fill(254)
            if seq%3==1:continue  # The model may skip publications.
            published,received=ring.read(clip_cache=cache)
            assert published==seq+1 and ring.read(published,clip_cache=cache) is None
            assert received.pop('frame_seq')==seq
            assert received.pop('capture_ts_ns')==stamps['capture_ns']
            assert received.keys()==expected.keys()
            for key,value in expected.items():
                if isinstance(value,np.ndarray):np.testing.assert_array_equal(received[key],value)
                else:assert received[key]==value
            if previous is None:previous=received['images']
        assert np.all(previous==0)  # Owned consumer output survives ring wrap and source mutation.
    finally:ring.close(unlink=True)


def _start_ready(runtime):
    runtime.start()
    if not runtime.ready.wait(10):
        result=runtime.stop()
        pytest.fail('model did not finish mandatory prewarm: '+json.dumps(result))


def _assert_clean(runtime,result,audit):
    assert result['cleanup_confirmed'] and not result['terminated']
    assert all(not p.is_alive() for p in runtime.processes.values())
    for name in runtime.shared_names:
        with pytest.raises(FileNotFoundError):SharedMemory(name=name)
    state=json.loads(audit.read_text());assert state['owned']==[] and state['foreign_A']
    assert not any(row['kind']=='up' and row['channel']=='A' for row in state['calls'])
    return state


class HangingClosePolicy(FakePolicy):
    def close(self):
        time.sleep(10)


def test_forced_model_shutdown_reaps_children_and_shared_memory(tmp_path):
    for i in range(3):
        audit=tmp_path/f'stop-{i}.json'
        runtime=AsyncPipeline(BackendSpec(FakeCapture),BackendSpec(HangingClosePolicy),
            BackendSpec(FakeActuator,dict(audit=str(audit))),
            config=AsyncConfig(width=8,height=8,horizon=8,join_timeout_s=.75))
        _start_ready(runtime)
        result=runtime.stop()
        assert result['terminated']==['model'] and result['cleanup_confirmed']
        assert all(p.exitcode is not None and not p.is_alive() for p in runtime.processes.values())
        assert runtime.stop() is result
        for name in runtime.shared_names:
            with pytest.raises(FileNotFoundError):SharedMemory(name=name)
        assert json.loads(audit.read_text())['owned']==[]


def test_real_spawn_shm_latest_replace_continuation_and_cleanup(tmp_path):
    runtime,audit=_runtime(tmp_path,delay=.13)
    _start_ready(runtime);result=runtime.wait(2.5);state=_assert_clean(runtime,result,audit)
    assert result['captured']>result['inferences']>=3 and result['replacements']>=3,result
    plans=[e['frame_seq'] for e in result['events'] if e['role']=='model' and e['kind']=='plan']
    assert any(b-a>1 for a,b in zip(plans,plans[1:]))
    steps=[e for e in result['events'] if e['kind']=='step']
    assert any(e['index']>0 for e in steps)
    assert all(e['scheduled_ns']==e['observation_capture_ns']+e['index']*50_000_000 for e in steps)
    assert all(e['index']>0 for e in steps)  # Expired t0 is never shifted to dispatch time.
    latest=None
    for event in result['events']:
        if event['role']=='actuator' and event['kind']=='replace':latest=event['chunk_id']
        if event['role']=='actuator' and event['kind']=='step':assert event['chunk_id']==latest
    assert any(row['kind']=='up' and row['channel']=='LMB' for row in state['calls'])


def test_real_spawn_deadman_releases_owned_and_stops_late_model(tmp_path):
    runtime,audit=_runtime(tmp_path,delay=.04,stall_after=1)
    _start_ready(runtime);result=runtime.wait(3.);state=_assert_clean(runtime,result,audit)
    assert any(e['kind']=='deadman' for e in result['events'])
    assert state['reason']=='deadman' and result['inferences']==1


@pytest.mark.parametrize('crash',['raise','exit'])
def test_real_spawn_model_crash_propagates_stop_and_cleanup(tmp_path,crash):
    runtime,audit=_runtime(tmp_path,delay=.04,crash=crash)
    _start_ready(runtime);result=runtime.wait(3.);_assert_clean(runtime,result,audit)
    assert result['inferences']==1
    if crash=='exit':assert result['exitcodes']['model']==7
    else:assert any(e['role']=='model' and e['kind']=='error' for e in result['events'])


def test_production_actuator_accepts_json_geometry_without_os_input(monkeypatch):
    from legamer.capture.backend import WindowState
    from legamer.runtime.async_backends import SafeActuatorBackend
    class Backend:
        def status(self,hwnd):return WindowState(123,42,width=256,height=256,cursor_x=100,cursor_y=100,cursor_visible=True)
    monkeypatch.setattr('legamer.capture.backend.Win32Backend',Backend)
    backend=SafeActuatorBackend(dict(hwnd=123,pid=42,geometry=[256,256,0,0],obs_id='host',lease_until_ms=time.monotonic_ns()//1_000_000+10_000))
    try:
        assert backend.binding.geometry==(256,256,0,0)
        backend.tick();assert backend.controller.reason is None
        assert backend.controller.driver.kind=='dry_run'
    finally:assert backend.close()


def test_video_import_temporal4_default20hz_matches_shared_ring(tmp_path):
    import runpy
    from legamer.dataset.video_import import import_video_to_episodes
    from legamer.dataset.replay import ReplayEnv,list_episodes
    make_video=runpy.run_path(str(Path(__file__).with_name('test_step9d_video_vpt.py')))['video']
    path=make_video(tmp_path,count=8)
    out=tmp_path/'temporal-video'
    result=import_video_to_episodes(path,out,game_name='demo.exe',frame_stack=4,min_segment_frames=2,cut_threshold=999)
    replay=ReplayEnv(result['root'],result['episodes'][0]);clips=list(replay.temporal_observations())
    assert len(clips)==8 and clips[0]['images'].shape==(4,3,256,256)
    assert np.array_equal(clips[0]['images'],np.repeat(clips[0]['images'][:1],4,axis=0))
    assert [r['capture_ns'] for r in replay.frames]==[i*50_000_000 for i in range(8)]
    assert all(np.diff(c['frame_requested_ns']).tolist()==[50_000_000]*3 for c in clips)
    with pytest.raises(ValueError):import_video_to_episodes(path,tmp_path/'bad',game_name='demo.exe',frame_stack=4,fps=10)


def test_real_spawn_fresh_plan_cannot_refresh_stale_capture(tmp_path):
    audit=tmp_path/'audit.json'
    runtime=AsyncPipeline(BackendSpec(FakeCapture,dict(age_ms=500)),BackendSpec(FakePolicy,dict(delay=.04)),BackendSpec(FakeActuator,dict(audit=str(audit))),config=AsyncConfig(width=8,height=8,join_timeout_s=2.))
    _start_ready(runtime);result=runtime.wait(2.);state=_assert_clean(runtime,result,audit)
    (tmp_path/'stale_result.json').write_text(json.dumps(result))
    stale=[e for e in result['events'] if e['kind']=='stale_observation']
    assert stale and stale[0]['capture_age_ms']>=400 and stale[0]['produced_age_ms']<400,result
    # The free-running model can publish several times before actuator startup.
    assert result['inferences']>=1 and result['replacements']==result['steps']==0
    assert state['reason']=='stale_observation' and state['calls']==[]


def _hardkill_host(connection,audit,held):
    # All grandchildren are fake-backend processes owned by this test host.
    runtime=AsyncPipeline(BackendSpec(FakeCapture),BackendSpec(FakePolicy,dict(delay=.13)),BackendSpec(FakeActuator,dict(audit=audit,held=held)),config=AsyncConfig(width=8,height=8,horizon=8,join_timeout_s=2.))
    try:
        runtime.start()
        connection.send(dict(pids={role:p.pid for role,p in runtime.processes.items()},shared_names=runtime.shared_names))
        connection.close();runtime.wait(20.)
    finally:runtime.stop()


@pytest.mark.skipif(sys.platform!='win32',reason='Windows owned-process-handle parent-death regression')
def test_real_spawn_parent_hardkill_releases_owned_and_stops_children(tmp_path):
    import ctypes as C
    from ctypes import wintypes as W
    import multiprocessing as mp
    kernel=C.WinDLL('kernel32',use_last_error=True)
    kernel.OpenProcess.argtypes=[W.DWORD,W.BOOL,W.DWORD];kernel.OpenProcess.restype=W.HANDLE
    kernel.WaitForSingleObject.argtypes=[W.HANDLE,W.DWORD];kernel.WaitForSingleObject.restype=W.DWORD
    kernel.TerminateProcess.argtypes=[W.HANDLE,W.UINT];kernel.TerminateProcess.restype=W.BOOL
    kernel.CloseHandle.argtypes=[W.HANDLE];kernel.CloseHandle.restype=W.BOOL
    context=mp.get_context('spawn');receive,send=context.Pipe(duplex=False);held=context.Event();audit=tmp_path/'audit.json'
    host=context.Process(target=_hardkill_host,args=(send,str(audit),held),name='legamer-test-owned-host')
    handles={};info=None
    try:
        host.start();send.close()
        assert receive.poll(15),'test host did not report its owned children'
        info=receive.recv()
        for role,pid in info['pids'].items():
            handle=kernel.OpenProcess(0x00100000|0x0001,False,pid)
            assert handle,(role,C.get_last_error())
            handles[role]=handle
        assert held.wait(15),'fake actuator never acquired its test-owned LMB'
        killed_ns=time.monotonic_ns();host.terminate();host.join(2.)
        assert not host.is_alive()
        deadline=time.monotonic()+4.
        while time.monotonic()<deadline and any(kernel.WaitForSingleObject(h,0)!=0 for h in handles.values()):time.sleep(.01)
        assert all(kernel.WaitForSingleObject(h,0)==0 for h in handles.values()),info
        state=json.loads(audit.read_text())
        assert state['owned']==[] and state['foreign_A']
        assert state['closed_ns']-killed_ns<400_000_000,state
        assert any(r['kind']=='up' and r['channel']=='LMB' for r in state['calls'])
        assert not any(r['kind']=='up' and r['channel']=='A' for r in state['calls'])
        for name in info['shared_names']:
            with pytest.raises(FileNotFoundError):SharedMemory(name=name)
        (tmp_path/'parentdeath_result.json').write_text(json.dumps(dict(**info,release_after_kill_ms=(state['closed_ns']-killed_ns)/1e6,children_exited=True,shm_unlinked=True,state=state)))
    finally:
        if host.is_alive():host.terminate();host.join(2.)
        # Handles refer only to children reported by the test-owned host. They
        # pin identity, so fallback cleanup cannot hit a reused unrelated PID.
        for handle in handles.values():
            if kernel.WaitForSingleObject(handle,0)!=0:kernel.TerminateProcess(handle,9);kernel.WaitForSingleObject(handle,2000)
            kernel.CloseHandle(handle)
        receive.close()
        if not host.is_alive():host.close()
