"""Production backend adapters; native/model imports happen only in the owner."""
from dataclasses import replace
import time
from ..core.codec import ActionChunk,ActionStep
from ..core.deployment import DeploymentContract
from ..core.vision_geometry import CANVAS_HW


class MonotonicClock:
    def now_ns(self):return time.monotonic_ns()


class WindowCaptureSource:
    def __init__(self,hwnd,pid,*,deployment_contract=None,frame_size=None):
        from ..capture.backend import Win32Backend
        self.deployment_contract=DeploymentContract.from_dict(deployment_contract) if deployment_contract is not None else None
        if self.deployment_contract is not None:self.deployment_contract.require_native()
        declared=self.deployment_contract.frame_size if self.deployment_contract is not None else None
        size=tuple(frame_size) if frame_size is not None else (declared or CANVAS_HW)
        if declared is not None and size!=declared:raise ValueError('capture/deployment frame size mismatch')
        self.backend=Win32Backend(max_long_side=None);self.hwnd=hwnd;self.pid=pid;self.geometry=None
        self.content_generation = 0
        if size==CANVAS_HW:
            from ..capture.modern import ModernCaptureBackend
            self.backend=ModernCaptureBackend(Win32Backend(frame_size=size))
    def capture(self):
        state=self.backend.status(self.hwnd);reason=state.rejection(self.pid)
        if reason:raise RuntimeError(reason)
        if self.geometry is None:self.geometry=state.geometry
        if state.geometry!=self.geometry:raise RuntimeError('geometry_changed')
        capture=time.monotonic_ns();image=self.backend.capture_client(state)
        if getattr(self.backend, 'profile_frame_kind', None) != 'cached':
            self.content_generation += 1
        if self.deployment_contract is not None and tuple(image.shape[1:])!=self.deployment_contract.frame_size:raise ValueError('live capture spatial recipe mismatch')
        return image,capture,time.monotonic_ns()
    def close(self):
        if hasattr(self.backend,'close'):self.backend.close()


class _CudaVisionClip:
    """Normalized CUDA clip for one live capture binding."""

    def __init__(self, torch):
        self.torch = torch
        self.binding = None
        self.frames = {}
        self.keys = ()
        self.clip = None

    def prepare(self, sample, device, dtype):
        images = sample['images']
        stamp_names = ('frame_ids', 'frame_capture_ns', 'frame_available_ns', 'frame_target_versions')
        if (getattr(images.dtype, 'name', None) != 'uint8' or not images.flags.c_contiguous
                or images.ndim != 4 or images.shape[:2] != (4, 3)
                or any(len(sample.get(name, ())) != 4 for name in stamp_names)):
            self.binding = None
            self.frames.clear()
            self.keys = ()
            self.clip = None
            return images

        binding = (device, dtype, images.shape, sample.get('episode_id'), sample.get('target_version'),
                   sample.get('control_source'), sample.get('input_epoch'))
        if self.binding != binding or sample.get('discontinuity'):
            self.binding = binding
            self.frames.clear()
            self.keys = ()
            self.clip = None
        keys = tuple(zip(*(sample[name] for name in stamp_names)))
        if any(key[0] is None for key in keys):
            self.frames.clear()
            self.keys = ()
            self.clip = None
            return images

        if keys == self.keys:
            return self.clip

        torch = self.torch
        missing = {}
        for index, key in enumerate(keys):
            if key not in self.frames:
                missing.setdefault(key, index)
        if missing:
            indices = tuple(missing.values())
            first = indices[0]
            source = images[first:first+len(indices)] if indices == tuple(range(first, first+len(indices))) else images[list(indices)]
            ready = torch.as_tensor(source, device=device).to(dtype=dtype).div_(255.)
            self.frames.update(zip(missing, ready.unbind()))
        if tuple(missing) == keys:
            clip = ready
        else:
            clip = torch.stack(tuple(self.frames[key] for key in keys))
        # Rebind to the current contiguous clip so borrowed tensor slices do
        # not retain older allocations after frames slide out.
        self.frames = dict(zip(keys, clip.unbind()))
        self.keys = keys
        self.clip = clip
        return clip


def _store_live_projections_fp16(policy, linear):
    """Store only projections that CUDA autocast already executes in FP16."""
    vision = policy.vision
    blocks = [vision.lv1_stage, vision.lv1_to_lv2, vision.lv2_stage, vision.lv3_block]
    if vision.resampler is not None:
        blocks.append(vision.resampler)
    # The patch projection and action input projection also specify input dtype.
    # The dynamic grouper, normalization, and recurrent state use FP32 math.
    action = policy.action
    blocks.extend((action.xy_head, action.residual_head, action.channel_head, action.wheel_head))
    for level in action.levels:
        blocks.extend((level.up_proj, level.down_proj, level.skip_proj, level.router))
        for block in (*level.encoder, *level.decoder):
            blocks.extend((block.gdn, block.ffn))
    for block in blocks:
        for module in block.modules():
            if isinstance(module, linear):
                module.half()
    # Both native streaming and graph replay run the central FFNs under FP16
    # autocast. Keep the central mixer, lattice, and depth routing in FP32.
    for block in policy.session.center.blocks:
        block.ffn.half()


def _same_wire_value(value, expected):
    """Compare decoded JSON without treating booleans as integer capabilities."""
    if type(value) is not type(expected):
        return False
    if isinstance(expected, dict):
        return value.keys()==expected.keys() and all(_same_wire_value(value[key],item) for key,item in expected.items())
    if isinstance(expected, list):
        return len(value)==len(expected) and all(type(a) is type(b) and a==b for a,b in zip(value,expected))
    return value==expected


class HNetPolicyBackend:
    # The synchronous calls only read pixels and never retain the NumPy input.
    accepts_borrowed_clip = True

    def __init__(self,checkpoint,*,device='cuda',vision_config=None,policy_checkpoint=None,horizon=4,max_center_tokens=256,architecture='unified_haru',generate_talk=False,max_talk_bytes=8,action_format='action-v1',action_profile='ui_client_px',motion=None,deployment_contract=None,with_audio=False,central_every_n_ticks=2,pen_enabled=False,frame_size=None):
        if type(pen_enabled) is not bool or pen_enabled and architecture!='unified_platon':raise ValueError('pen_enabled requires unified_platon architecture')
        import os,warnings,logging
        from zipfile import is_zipfile
        if str(device).startswith('cuda'):
            value=os.environ.get('CUDA_LAUNCH_BLOCKING')
            logging.getLogger(__name__).info('Realtime CUDA_LAUNCH_BLOCKING=%r before Torch startup',value)
            if value=='1':warnings.warn('CUDA_LAUNCH_BLOCKING=1 diagnostic mode can violate realtime latency; caller debug choice retained',RuntimeWarning,stacklevel=2)
        import torch
        from ..adapters.hnets import HNetBCPolicy
        contract=DeploymentContract.from_dict(deployment_contract) if deployment_contract is not None else None
        declared=contract.frame_size if contract is not None else None
        size=tuple(frame_size) if frame_size is not None else declared
        if declared is not None and size!=declared:raise ValueError('policy/deployment frame size mismatch')
        config=vision_config if architecture=='unified_platon' else dict(vision_config or {})
        if architecture!='unified_platon':
            config.setdefault('t_patch',4)
            config.setdefault('img_size',size or CANVAS_HW)
        if motion is not None:
            from hnets.action_v2 import MotionSpec
            from ..core.action_v2 import motion_config_kwargs
            motion = MotionSpec(**motion_config_kwargs(motion))
        elif contract is not None:
            motion=contract.motion
        self.action_format=action_format;self.action_profile=action_profile
        self.torch=torch;self.device=device;self.last_talk=None;self.generate_talk=generate_talk;self._talk_sample=None
        state = None
        if policy_checkpoint is not None:
            mapped = isinstance(policy_checkpoint, (str, os.PathLike)) and is_zipfile(policy_checkpoint)
            state = torch.load(policy_checkpoint, map_location='cpu', weights_only=True, mmap=mapped)
        source_check={}
        if architecture=='unified_platon' and isinstance(state,dict):
            metadata=state.get('metadata')
            if isinstance(metadata,dict) and 'frozen_lm_sha256' in metadata:
                expected=metadata['frozen_lm_sha256']
                if not isinstance(expected,str) or len(expected)!=64 or any(ch not in '0123456789abcdef' for ch in expected):
                    raise ValueError('invalid Platon frozen LM SHA-256')
                source_check['_expected_frozen_lm_sha256']=expected
        cuda_platon=architecture=='unified_platon' and torch.device(device).type=='cuda'
        load_device='cpu' if cuda_platon else device
        self.policy=HNetBCPolicy.from_checkpoint(checkpoint,device=load_device,horizon=horizon,vision_cfg=config,vision_backend='hit',architecture=architecture,max_center_tokens=max_center_tokens,generate_talk=generate_talk,max_talk_bytes=max_talk_bytes,action_format=action_format,action_profile=action_profile,motion=motion,deployment_contract=deployment_contract,with_audio=with_audio,central_every_n_ticks=central_every_n_ticks,pen_enabled=pen_enabled,**source_check).eval()
        if self.policy.frame_stack!=4:raise ValueError('async backend requires temporal4 policy')
        if size is not None and self.policy.frame_size!=size:raise ValueError('policy/runtime frame size mismatch')
        if policy_checkpoint is not None:
            self.policy.load_policy_checkpoint(state)
            del state
        self._cuda_vision_clip = _CudaVisionClip(torch) if cuda_platon else None
        if cuda_platon:
            # Validate checkpoints at FP32 above and skip the transient CUDA FP32 copy
            # of projections that the live runtime stores in FP16.
            _store_live_projections_fp16(self.policy, torch.nn.Linear)
            self.policy.to(device)
        self.validated_artifact=bool(self.policy.artifact_verified)
        self.deployment_contract=self.policy.deployment_contract
        self._deployment_wire=self.deployment_contract.to_dict() if self.deployment_contract is not None else None

    def _sample(self,sample):
        if self.deployment_contract is not None:
            from ..core.deployment import format_goal
            raw=sample.get('deployment_contract')
            if not _same_wire_value(raw,self._deployment_wire):self.deployment_contract.match(raw)
            sample=dict(sample,deployment_contract=self.deployment_contract,
                        goal_text=format_goal(sample.get('goal_text',''),sample.get('goal_source'))[0])
        return sample
    def prewarm(self,sample):
        sample=self._sample(sample)
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):self.policy.prewarm(sample)
    def predict_chunk(self,sample,*,commit_prefix):
        sample=self._sample(sample)
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):
            if self._cuda_vision_clip is not None:
                weight = self.policy.vision.patch_embed.proj.weight
                images = self._cuda_vision_clip.prepare(sample, weight.device, weight.dtype)
                sample = dict(sample, images=images)
            kwargs={'defer_talk':True} if self.policy.architecture=='unified_platon' else {}
            chunk=self.policy.predict_chunk(sample,commit_prefix=commit_prefix,generate_talk=False,**kwargs)
        self.forecast_start_index = getattr(self.policy, 'forecast_start_index', None) if kwargs else None
        self.forecast_checked_ns = getattr(self.policy, 'forecast_checked_ns', None) if kwargs else None
        self.boundary_releases = getattr(self.policy, 'boundary_releases', None) if kwargs else None
        self.last_talk=None
        self._talk_sample={k:sample[k] for k in ('goal_text','talk_prompt_ids') if k in sample} if self.generate_talk else None
        if chunk is None or getattr(chunk,'schema',None)=='kbm-pen-v1':return chunk
        if self.policy.action_format=='action-v2':
            from ..core.action_v2 import ActionChunkV2
            if type(chunk) is ActionChunkV2:return chunk
            from hnets.action_codec import encode_chunk as encode_hnet_chunk
            from ..core.codec import decode_chunk
            return decode_chunk(encode_hnet_chunk(chunk))
        steps=tuple(ActionStep(s.step_id,s.offset_ms,s.dx,s.dy,tuple(s.commands),s.wheel_y,s.text,s.kind) for s in chunk.steps)
        return ActionChunk(chunk.chunk_id,steps,chunk.commit_prefix,profile=sample['state'].profile)
    def after_plan_publish(self):
        """Run optional AR only after the model worker has published ready action."""
        if self.policy.architecture=='unified_platon':
            with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):
                self.policy.finish_live_talk()
            self.last_talk=self.policy.last_talk
            return
        sample=self._talk_sample;self._talk_sample=None
        if sample is None:return
        with self.torch.no_grad(),self.torch.autocast('cuda',enabled=str(self.device).startswith('cuda'),dtype=self.torch.float16):
            talk=self.policy.readout_talk(sample)
        self.policy.last_talk=talk;ids=talk['generated_ids'].cpu().tolist()[0]
        self.last_talk=dict(ids=ids,text=bytes(ids).decode('utf8',errors='replace'))
    def close(self):
        self._cuda_vision_clip = None
        self.policy = None


class SafeActuatorBackend:
    """Host-bound existing controller; OS arming remains an explicit constructor gate."""
    def __init__(self,binding,*,allow_os_input=False,deployment_contract=None,learned_artifact_ready=False,timing_policy="strict"):
        if type(allow_os_input) is not bool:raise ValueError('OS authority must be bool')
        if allow_os_input and learned_artifact_ready is not True:raise ValueError('native actuator requires validated learned artifact readiness')
        from ..capture.backend import Win32Backend
        from ..exec.controller import SafeExecutionController,IntentBinding
        from ..exec.driver import Win32SendInputDriver,DryRunDriver
        values=dict(binding);values['geometry']=tuple(values['geometry'])
        from ..core.deployment import DeploymentContract
        from ..core.action_v2 import ActionStateV2
        from ..core.codec import ActionState
        self.deployment_contract=DeploymentContract.from_dict(deployment_contract) if deployment_contract is not None else None
        if self.deployment_contract is not None:
            values=self.deployment_contract.match_actuator_motion(values)
            if allow_os_input:self.deployment_contract.require_native()
        elif allow_os_input:raise ValueError('native actuator requires verified deployment contract')
        self.binding=IntentBinding(**values)
        backend=Win32Backend();clock=MonotonicClock();observed=backend.status(self.binding.hwnd);meta=observed.cursor_metadata()
        if self.binding.profile=='ui_client_px' and not meta['cursor_valid']:raise ValueError('initial observed UI cursor unavailable')
        if observed.geometry!=self.binding.geometry:raise ValueError('initial observed geometry/binding mismatch')
        seed_type=ActionStateV2 if self.binding.action_format=='action-v2' else ActionState
        seed=seed_type(profile=self.binding.profile,cursor_uv=(meta['cursor_u'],meta['cursor_v']) if meta['cursor_valid'] else (0.,0.),cursor_visible=meta['cursor_visible'],cursor_position_valid=meta['cursor_valid'],width=observed.width,height=observed.height)
        driver=Win32SendInputDriver(hwnd=self.binding.hwnd,pid=self.binding.pid,geometry=self.binding.geometry,backend=backend,armed=True,action_format=self.binding.action_format,motion_profile='GAME_RAW_COUNTS' if self.binding.profile=='game_raw_counts' else 'UI_PIXEL') if allow_os_input is True else DryRunDriver(action_format=self.binding.action_format)
        self.controller=SafeExecutionController(self.binding,backend=backend,clock=clock,driver=driver,allow_os_input=allow_os_input,state=seed,allowed=self.deployment_contract.capability_limits if self.deployment_contract else None,timing_policy=timing_policy)
        self.monitor=None
        if allow_os_input:
            from ..exec.monitor import Win32TakeoverMonitor
            self.monitor=Win32TakeoverMonitor(self.controller,armed=True)
            try:self.monitor.start()
            except BaseException:
                self.monitor.close();self.controller.close();raise
    def state(self):
        c=self.controller;w,h,_,_=c.binding.geometry
        observed=c.backend.status(c.binding.hwnd)
        if observed.rejection(c.binding.pid) or observed.geometry!=c.binding.geometry:raise ValueError('observed target/geometry changed')
        meta=observed.cursor_metadata()
        # Refresh observations; held/pending/owned remain the executor ledger.
        completed=self.confirmed_step(time.monotonic_ns())
        return c.core.snapshot(last_executed=(completed.dx,completed.dy,completed.wheel_y) if c.is_v2 and completed is not None else (0.,0.,0.),cursor_uv=(meta['cursor_u'],meta['cursor_v']) if meta['cursor_valid'] else (0.,0.),width=w,height=h,cursor_position_valid=meta['cursor_valid'],cursor_visible=meta['cursor_visible'])
    def state_and_motion_carry(self):
        with self.controller.lock:
            return self.state(), self.controller.carry if self.controller.is_v2 else None

    def submit_plan(self,plan,*,anchor_ms,start_index,observed_buttons=None,observed_motion=None,boundary_releases=None):
        """Enqueue the whole future suffix once; controller owns50ms execution."""
        if type(start_index) is not int or not 0<=start_index<plan.commit_prefix or type(anchor_ms) is not int:raise ValueError('phase-bound suffix required')
        if getattr(plan,'schema',None)=='kbm-pen-v1':
            if any(plan.pen_capabilities):raise PermissionError('native PT_PEN driver is unavailable')
            plan=plan.kbm_chunk()
        origin=plan.steps[start_index].offset_ms;binding=self.controller.binding
        steps=tuple(replace(s,offset_ms=s.offset_ms-origin) for s in plan.steps[start_index:plan.commit_prefix])
        start_ms=anchor_ms+origin
        chunk=replace(plan,chunk_id=f'{plan.chunk_id}:{start_ms}',steps=steps,commit_prefix=len(steps),source=binding.source,target=binding.target,
            obs_id=binding.obs_id,start_ms=start_ms,available_at_ms=min(start_ms,self.controller.clock.now_ns()//1_000_000),lease_until_ms=binding.lease_until_ms)
        skipped_edges=any(any(s.commands) or s.wheel_y or s.text for s in plan.steps[:start_index])
        return self.controller.submit(chunk, skipped_prefix=skipped_edges,
                                      observed_buttons=observed_buttons, observed_motion=observed_motion,
                                      boundary_releases=boundary_releases)

    @property
    def last_rejection(self):return self.controller.last_rejection
    @property
    def last_rejection_transient(self):return self.controller.last_rejection_transient
    def configure_timing(self,timing_policy):
        if timing_policy not in ('strict','live_suffix'):raise ValueError('unknown timing policy')
        self.controller.timing_policy=timing_policy

    def execute_step(self,step,plan,*,start_ms):
        # Model supplies action intent only. Binding/lease remain host-owned.
        s=replace(step,offset_ms=0)
        chunk=replace(plan,chunk_id=f'{plan.chunk_id}:{step.step_id}:{start_ms}',steps=(s,),commit_prefix=1,source=self.binding.source,target=self.binding.target,obs_id=self.binding.obs_id,start_ms=start_ms,available_at_ms=min(start_ms,self.controller.clock.now_ns()//1_000_000),lease_until_ms=self.binding.lease_until_ms)
        return self.controller.submit(chunk)
    def confirmed_step(self,now_ns):return self.controller.confirmed_step(now_ns)
    def complete_plan(self,reason):return self.controller.complete_plan(reason)
    def tick(self):return self.controller.tick()
    def stop(self,reason):self.controller.stop(reason)
    def request_stop(self,reason='stopped'):self.controller.request_stop(reason)
    def close(self):
        monitor=getattr(self,'monitor',None)
        try:
            if monitor is not None:monitor.close()
        finally:self.controller.close()
        hooks_closed=monitor is None or monitor.thread is None or not monitor.thread.is_alive()
        return hooks_closed and not self.controller.pending_cleanup
