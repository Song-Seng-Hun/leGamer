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
    def __init__(self,checkpoint,*,device='cuda',vision_config=None,policy_checkpoint=None,horizon=4,max_center_tokens=256,architecture='unified_haru',generate_talk=False,max_talk_bytes=8,action_format='action-v1',action_profile='ui_client_px',motion=None):
        import torch
        from ..adapters.hnets import HNetBCPolicy
        config=dict(vision_config or {});config.setdefault('t_patch',4)
        if motion is not None:
            from hnets.action_v2 import MotionSpec
            motion=MotionSpec(**dict(motion,axis_range=tuple(motion.get('axis_range',(256.,256.)))))
        self.torch=torch;self.device=device;self.last_talk=None;self.generate_talk=generate_talk;self._talk_sample=None
        self.policy=HNetBCPolicy.from_checkpoint(checkpoint,device=device,horizon=horizon,vision_cfg=config,vision_backend='hit',architecture=architecture,max_center_tokens=max_center_tokens,generate_talk=generate_talk,max_talk_bytes=max_talk_bytes,action_format=action_format,action_profile=action_profile,motion=motion).eval()
        if self.policy.frame_stack!=4:raise ValueError('async backend requires temporal4 policy')
        if policy_checkpoint is not None:
            state=torch.load(policy_checkpoint,map_location='cpu',weights_only=False)
            self.policy.load_policy_checkpoint(state)
    def prewarm(self,sample):
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):self.policy.prewarm(sample)
    def predict_chunk(self,sample,*,commit_prefix):
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):chunk=self.policy.predict_chunk(sample,commit_prefix=commit_prefix,generate_talk=False)
        self.last_talk=None
        self._talk_sample={k:sample[k] for k in ('goal_text','talk_prompt_ids') if k in sample} if self.generate_talk else None
        if self.policy.action_format=='action-v2':
            from hnets.action_codec import encode_chunk as encode_hnet_chunk
            from ..core.codec import decode_chunk
            return decode_chunk(encode_hnet_chunk(chunk))
        steps=tuple(ActionStep(s.step_id,s.offset_ms,s.dx,s.dy,tuple(s.commands),s.wheel_y,s.text,s.kind) for s in chunk.steps)
        return ActionChunk(chunk.chunk_id,steps,chunk.commit_prefix,profile=sample['state'].profile)
    def after_plan_publish(self):
        """Run optional AR only after the model worker has published ready action."""
        sample=self._talk_sample;self._talk_sample=None
        if sample is None:return
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):
            talk=self.policy.readout_talk(sample)
        self.policy.last_talk=talk;ids=talk['generated_ids'].cpu().tolist()[0]
        self.last_talk=dict(ids=ids,text=bytes(ids).decode('utf8',errors='replace'))
    def close(self):self.policy=None


class SafeActuatorBackend:
    """Host-bound existing controller; OS arming remains an explicit constructor gate."""
    def __init__(self,binding,*,allow_os_input=False):
        from ..capture.backend import Win32Backend
        from ..exec.controller import SafeExecutionController,IntentBinding
        from ..exec.driver import Win32SendInputDriver,DryRunDriver
        values=dict(binding);values['geometry']=tuple(values['geometry'])
        self.binding=IntentBinding(**values);backend=Win32Backend();clock=MonotonicClock()
        driver=Win32SendInputDriver(hwnd=self.binding.hwnd,pid=self.binding.pid,geometry=self.binding.geometry,backend=backend,armed=True,action_format=self.binding.action_format) if allow_os_input is True else DryRunDriver(action_format=self.binding.action_format)
        self.controller=SafeExecutionController(self.binding,backend=backend,clock=clock,driver=driver,allow_os_input=allow_os_input)
    def state(self):
        c=self.controller;w,h,_,_=c.binding.geometry
        return c.core.snapshot(cursor_uv=(c.cursor[0]/(w-1),c.cursor[1]/(h-1)),width=w,height=h,cursor_position_valid=c.binding.profile!='game_raw_counts')
    def execute_step(self,step,plan,*,start_ms):
        # Model supplies action intent only. Binding/lease remain host-owned.
        s=replace(step,offset_ms=0)
        chunk=replace(plan,chunk_id=f'{plan.chunk_id}:{step.step_id}:{start_ms}',steps=(s,),commit_prefix=1,source=self.binding.source,target=self.binding.target,obs_id=self.binding.obs_id,start_ms=start_ms,available_at_ms=min(start_ms,time.monotonic_ns()//1_000_000),lease_until_ms=self.binding.lease_until_ms)
        return self.controller.submit(chunk)
    def tick(self):return self.controller.tick()
    def stop(self,reason):self.controller.stop(reason)
    def close(self):
        self.controller.close()
        return not self.controller.pending_cleanup
