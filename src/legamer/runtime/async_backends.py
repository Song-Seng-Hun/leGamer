"""Production backend adapters; native/model imports happen only in the owner."""
from dataclasses import replace
import time
from ..core.codec import ActionChunk,ActionStep


class MonotonicClock:
    def now_ns(self):return time.monotonic_ns()


class WindowCaptureSource:
    def __init__(self,hwnd,pid):
        from ..capture.backend import Win32Backend
        self.backend=Win32Backend();self.hwnd=hwnd;self.pid=pid;self.geometry=None
    def capture(self):
        state=self.backend.status(self.hwnd);reason=state.rejection(self.pid)
        if reason:raise RuntimeError(reason)
        if self.geometry is None:self.geometry=state.geometry
        if state.geometry!=self.geometry:raise RuntimeError('geometry_changed')
        capture=time.monotonic_ns();image=self.backend.capture_client(state)
        return image,capture,time.monotonic_ns()
    def close(self):pass


class HNetPolicyBackend:
    def __init__(self,checkpoint,*,device='cuda',vision_config=None,policy_checkpoint=None,horizon=4,max_center_tokens=256):
        import torch
        from ..adapters.hnets import HNetBCPolicy
        config=dict(vision_config or {});config.setdefault('t_patch',4)
        self.torch=torch;self.device=device
        self.policy=HNetBCPolicy.from_checkpoint(checkpoint,device=device,horizon=horizon,vision_cfg=config,vision_backend='hit',max_center_tokens=max_center_tokens).eval()
        if self.policy.frame_stack!=4:raise ValueError('async backend requires temporal4 policy')
        if policy_checkpoint is not None:
            state=torch.load(policy_checkpoint,map_location='cpu',weights_only=False)
            expected={k for k in self.policy.state_dict() if not k.startswith('lm.')}
            if set(state)!=expected:raise ValueError('policy checkpoint key mismatch')
            self.policy.load_state_dict(state,strict=False)
    def prewarm(self,sample):
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):self.policy.prewarm(sample)
    def predict_chunk(self,sample,*,commit_prefix):
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):chunk=self.policy.predict_chunk(sample,commit_prefix=commit_prefix)
        steps=tuple(ActionStep(s.step_id,s.offset_ms,s.dx,s.dy,tuple(s.commands),s.wheel_y,s.text,s.kind) for s in chunk.steps)
        return ActionChunk(chunk.chunk_id,steps,chunk.commit_prefix,profile=sample['state'].profile)
    def close(self):self.policy=None


class SafeActuatorBackend:
    """Host-bound existing controller; OS arming remains an explicit constructor gate."""
    def __init__(self,binding,*,allow_os_input=False):
        from ..capture.backend import Win32Backend
        from ..exec.controller import SafeExecutionController,IntentBinding
        from ..exec.driver import Win32SendInputDriver,DryRunDriver
        values=dict(binding);values['geometry']=tuple(values['geometry'])
        self.binding=IntentBinding(**values);backend=Win32Backend();clock=MonotonicClock()
        driver=Win32SendInputDriver(hwnd=self.binding.hwnd,pid=self.binding.pid,geometry=self.binding.geometry,backend=backend,armed=True) if allow_os_input is True else DryRunDriver()
        self.controller=SafeExecutionController(self.binding,backend=backend,clock=clock,driver=driver,allow_os_input=allow_os_input)
    def state(self):
        c=self.controller;w,h,_,_=c.binding.geometry
        return c.core.snapshot(cursor_uv=(c.cursor[0]/(w-1),c.cursor[1]/(h-1)),width=w,height=h)
    def execute_step(self,step,plan,*,start_ms):
        # Model supplies action intent only. Binding/lease remain host-owned.
        s=replace(step,offset_ms=0)
        chunk=ActionChunk(f'{plan.chunk_id}:{step.step_id}:{start_ms}',(s,),1,source=self.binding.source,target=self.binding.target,obs_id=self.binding.obs_id,profile=plan.profile,start_ms=start_ms,available_at_ms=min(start_ms,time.monotonic_ns()//1_000_000),lease_until_ms=self.binding.lease_until_ms)
        return self.controller.submit(chunk)
    def tick(self):return self.controller.tick()
    def stop(self,reason):self.controller.stop(reason)
    def close(self):
        self.controller.close()
        return not self.controller.pending_cleanup
