"""Virtual 50ms hand ticks with a cached multi-step brain proposal. No torch/UI.

This is a synthetic executor adapter, not a wall-clock OS scheduler. next_step
counts a handed-out step as executed; a caller that rejects it must call
reject_last_step. The rollout below does this on ActionConflict.
"""
from collections import deque
from dataclasses import asdict,replace
import math,time
import numpy as np
from ..core.action import ActionChunk, MotionSpec, create_executor
from ..core.action_registry import ACTION_WIRE_FORMAT
from ..core.codec import ActionConflict, PROFILE, encode_chunk, decode_chunk
from ..envs.synthetic_ui import SYNTHETIC_CAPABILITIES
from ..core.action_timing import OBSERVATION_DEADMAN_MS, first_due_index, resolve_plan_lead_ms
from .synthetic_rollout import _RolloutObservationWindow


def frame_mean_abs_diff(frame_a,frame_b):
    """Normalized MAE for matching uint8 CHW or HWC frames (same layout)."""
    a=np.asarray(frame_a);b=np.asarray(frame_b)
    if a.dtype!=np.uint8 or b.dtype!=np.uint8 or a.ndim!=3 or a.shape!=b.shape or not a.size or not (a.shape[0] in (1,3,4) or a.shape[-1] in (1,3,4)):raise ValueError('matching nonempty uint8 CHW/HWC frames required')
    return float(np.abs(a.astype(np.float32)-b.astype(np.float32)).mean()/255.)


class ChunkExecutionController:
    def __init__(self,predict_chunk,*,commit_prefix=4,interrupt_on_goal_change=True,scene_change_threshold=None,stop_predicate=None):
        if not callable(predict_chunk) or type(commit_prefix) is not int or not 1<=commit_prefix<=8:raise ValueError('chunk predictor and prefix1..8 required')
        if scene_change_threshold is not None and (not math.isfinite(scene_change_threshold) or not 0<scene_change_threshold<=1):raise ValueError('scene threshold must be in(0,1]')
        if stop_predicate is not None and not callable(stop_predicate):raise ValueError('stop_predicate must be callable')
        self.predict_chunk=predict_chunk;self.commit_prefix=commit_prefix;self.interrupt_on_goal_change=bool(interrupt_on_goal_change);self.scene_change_threshold=scene_change_threshold;self.stop_predicate=stop_predicate
        self.pending=deque();self.start_goal=None;self.start_frame=None;self.last_step=None;self.index=0;self.brain_calls=0;self.executed_steps=0;self.interrupt_counts={};self.pending_reason=None
    def invalidate(self,reason='manual_reset'):
        if reason not in ('manual_reset','goal_change','scene_change','boundary_stop'):raise ValueError('unknown chunk interrupt reason')
        self.pending.clear();self.last_step=None;self.pending_reason=reason
        self.interrupt_counts[reason]=self.interrupt_counts.get(reason,0)+1
    def reject_last_step(self):
        if self.last_step is not None:self.executed_steps-=1
        self.invalidate()
    def replace_chunk(self,proposal,obs_sample,*,current_frame=None,count_call=True):
        """Install the latest asynchronous plan; discard its predecessor suffix."""
        proposal=decode_chunk(encode_chunk(proposal))  # Explicit cross-repository carrier boundary, preserving its version.
        k=proposal.commit_prefix
        if type(k) is not int or not 1<=k<=min(self.commit_prefix,len(proposal.steps)):raise ValueError('invalid predicted commit prefix')
        state = obs_sample.get('state')
        if proposal.profile!=getattr(state,'profile',PROFILE):raise ValueError('predicted action profile differs from observation')
        if type(proposal) is not ActionChunk or (state is not None and getattr(state,'action_format',None)!=ACTION_WIRE_FORMAT):
            raise ValueError('chunk runner requires Action state and plan')
        steps=tuple(replace(s,commands=tuple(s.commands)) for s in proposal.steps[:k])
        if any(s.offset_ms!=i*50 for i,s in enumerate(steps)):raise ValueError('chunk runner requires offsets0,50,... milliseconds')
        self.pending.clear();self.pending.extend(steps);self.start_goal=obs_sample.get('goal_text','')
        self.start_frame=np.array(current_frame,copy=True) if self.scene_change_threshold is not None else None
        self.index=0;self.last_step=None;self.pending_reason=None
        if count_call:self.brain_calls+=1
    def next_step(self,obs_sample,*,current_frame=None,goal_text=None):
        goal=obs_sample.get('goal_text','') if goal_text is None else goal_text
        if not isinstance(goal,str):raise ValueError('goal text must be a string')
        frame=current_frame
        if self.scene_change_threshold is not None:
            if frame is None:
                images=obs_sample.get('images')
                if images is None or not len(images):raise ValueError('scene detection needs a current frame')
                frame=images[-1]
            frame_mean_abs_diff(frame,frame)
        if self.pending:
            # The previous handed-out step has now executed in the caller.
            if self.interrupt_on_goal_change and goal!=self.start_goal:self.invalidate('goal_change')
            elif self.scene_change_threshold is not None and frame_mean_abs_diff(frame,self.start_frame)>=self.scene_change_threshold:self.invalidate('scene_change')
            elif self.last_step is not None and self.stop_predicate is not None and self.stop_predicate(self.last_step,self.index-1):self.invalidate('boundary_stop')
        reused=bool(self.pending);reason=self.pending_reason;latency=0.
        if not reused:
            started=time.perf_counter();self.brain_calls+=1
            proposal=self.predict_chunk(dict(obs_sample,goal_text=goal),commit_prefix=self.commit_prefix)
            latency=(time.perf_counter()-started)*1000
            self.replace_chunk(proposal,dict(obs_sample,goal_text=goal),current_frame=frame,count_call=False)
        step=self.pending.popleft();index=self.index;self.index+=1;self.last_step=step;self.executed_steps+=1;self.pending_reason=None
        return step,dict(reused_chunk=reused,chunk_step_index=index,interrupt_reason=reason,brain_latency_ms=latency,**self.stats())
    def stats(self):
        return dict(brain_calls=self.brain_calls,executed_steps=self.executed_steps,steps_per_brain_call=self.executed_steps/self.brain_calls if self.brain_calls else 0.,interrupt_counts=dict(self.interrupt_counts))


def rollout_chunked(env,predict_chunk,*,max_steps=16,commit_prefix=4,episode_id='live',interrupt_on_goal_change=True,scene_change_threshold=None,stop_predicate=None):
    """Synthetic/VirtualExecutor only. Read a fresh observation before every hand tick."""
    if type(max_steps) is not int or max_steps<1:raise ValueError('positive rollout step budget required')
    controller=ChunkExecutionController(predict_chunk,commit_prefix=commit_prefix,interrupt_on_goal_change=interrupt_on_goal_change,scene_change_threshold=scene_change_threshold,stop_predicate=stop_predicate)
    observations=_RolloutObservationWindow(episode_id);lease=max_steps*50+1000
    ex=create_executor(motion=MotionSpec(), allowed=SYNTHETIC_CAPABILITIES, lease_until_ms=lease)
    history=0;false=0;rejected=0;success=False;trace=[];timings=[]
    try:
        for turn in range(max_steps):
            now=ex.now_ms*1_000_000;obs=env.observe()
            state=ex.snapshot(cursor_uv=obs.cursor_uv,cursor_visible=obs.cursor_visible,cursor_position_valid=obs.cursor_position_valid,width=obs.width,height=obs.height,last_executed=(0.,0.,0.))
            sample=observations.assemble(now,turn,obs,state)
            before=obs.cursor_uv;step,meta=controller.next_step(sample,current_frame=obs.image,goal_text=obs.goal_text)
            if not meta['reused_chunk']:timings.append(meta['brain_latency_ms'])
            # Evaluator oracle is accessed only after prediction, never in inputs.
            target=env._target();reason=None;ex.obs_id=obs.obs_id
            converted=replace(step,step_id=str(turn),offset_ms=0)
            chunk=ActionChunk(f'chunked-{turn}',(converted,),1,obs_id=obs.obs_id,start_ms=ex.now_ms,available_at_ms=ex.now_ms,lease_until_ms=lease,capabilities=SYNTHETIC_CAPABILITIES)
            try:
                ex.submit(chunk);ex.advance(ex.now_ms+50)
            except ActionConflict as exc:
                rejected+=1;reason=str(exc);controller.reject_last_step();ex.advance(turn*50+50)
            events=tuple(ex.history[history:]);history=len(ex.history);effect=env.apply_events(events);false+=effect.false_click
            trace.append(dict(turn=turn,at_ms=turn*50,cursor_uv=before,pred_dx=step.dx,pred_dy=step.dy,pred_lmb=step.commands[0],target_bbox=target.bbox,target_center=target.center,target_handle=target.handle,cursor_after=env.cursor,clicked_hit=effect.target_hit,clicked_miss=effect.false_click,task_done=effect.task_done,rejected=reason,chunk=meta,events=[asdict(e) for e in events]))
            if effect.task_done:success=True;break
    finally:
        ex.hard_cancel();controller.pending.clear()
        cleanup=tuple(ex.history[history:])
        if cleanup:env.apply_events(cleanup)
    return dict(success=success,false_clicks=false,stuck_holds=sum(ex.held),rejected=rejected,trace=trace,latencies_ms=timings,**controller.stats())


def plan_phase(proposal,observation_capture_ns,now_ns,*,deadman_ms=OBSERVATION_DEADMAN_MS,lead_ns=None,timing_policy="strict",plan_lead_ms=None,action_anchor_ns=None):
    """Select the future suffix on the action clock and check capture freshness.

    Strict rejects lost edges. live_suffix discards them; the executor validates
    the suffix against actual held/owned state. No missed edge is replayed.
    """
    configured_lead_ms = resolve_plan_lead_ms(timing_policy, plan_lead_ms)
    if lead_ns is not None and plan_lead_ms is not None:raise ValueError('choose one lead unit')
    if lead_ns is None:lead_ns=configured_lead_ms*1_000_000
    if any(type(v) is not int or v<0 for v in (observation_capture_ns,now_ns,lead_ns)) or now_ns<observation_capture_ns:raise ValueError('invalid plan clock')
    if now_ns-observation_capture_ns>=deadman_ms*1_000_000:raise ValueError('stale_observation')
    if action_anchor_ns is None:action_anchor_ns=observation_capture_ns
    if type(action_anchor_ns) is not int or not observation_capture_ns<=action_anchor_ns<=now_ns:
        raise ValueError('invalid action anchor')
    offset=first_due_index(action_anchor_ns,now_ns,lead_ns)
    if offset>=proposal.commit_prefix:raise ValueError('expired_horizon')
    if timing_policy=='strict' and any(any(s.commands) or s.wheel_y or s.text for s in proposal.steps[:offset]):raise ValueError('expired_action_edge')
    return offset,action_anchor_ns+offset*50_000_000
