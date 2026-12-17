"""Torch-free synthetic rollout. Oracle details are logged only after prediction."""
from dataclasses import asdict,replace
import time
from ..core.action import ActionChunk, MotionSpec, create_executor
from ..core.codec import ActionConflict
from ..envs.synthetic_ui import SYNTHETIC_CAPABILITIES
from ..core.schema import FrameRecord
from ..dataset.window import ObservationAssembler


class _RolloutObservationWindow:
    """Retain only frames that the next causal observation can still select."""

    def __init__(self, episode_id):
        self.episode_id = episode_id
        self.assembler = ObservationAssembler()
        self.frames = []
        self.pictures = {}

    def assemble(self, now_ns, turn, observation, state):
        fid = f'{self.episode_id}-{turn}'
        self.frames.append(FrameRecord(fid, self.episode_id, 'screen', turn, now_ns, now_ns,
                                       observation.target_version))
        self.pictures[fid] = observation.image
        oldest_target = now_ns + self.assembler.offsets_ns[0]
        # Keep the newest causal frame at the oldest requested timestamp,
        # even when a capture gap puts that frame before the window.
        while len(self.frames) > 1 and self.frames[1].available_ns <= oldest_target:
            del self.pictures[self.frames.pop(0).frame_id]
        return self.assembler.assemble(self.episode_id, now_ns, self.frames, self.pictures.__getitem__,
                                       goal_text=observation.goal_text, state=state)


def rollout(env,predict,*,max_chunks=8,episode_id='live'):
    if type(max_chunks) is not int or max_chunks<1: raise ValueError('positive rollout budget required')
    observations=_RolloutObservationWindow(episode_id); ex=create_executor(motion=MotionSpec(), allowed=SYNTHETIC_CAPABILITIES, lease_until_ms=100_000)
    history=0; false=0; rejected=0; success=False; trace=[]; timings=[]
    try:
        for turn in range(max_chunks):
            now=ex.now_ms*1_000_000; obs=env.observe()
            state=replace(ex.snapshot(cursor_uv=obs.cursor_uv),supported=SYNTHETIC_CAPABILITIES,last_executed=(0.,0.,0.))
            sample=observations.assemble(now,turn,obs,state)
            before=obs.cursor_uv; start=time.perf_counter(); step=predict(sample); timings.append((time.perf_counter()-start)*1000)
            # Prediction is complete; evaluator-only target access cannot condition it.
            target=env._target()
            converted=replace(step, step_id=str(turn), offset_ms=0)
            ex.obs_id=obs.obs_id
            chunk=ActionChunk(f'rollout-{turn}',(converted,),1,obs_id=obs.obs_id,start_ms=ex.now_ms,
                              available_at_ms=ex.now_ms,lease_until_ms=100_000,capabilities=SYNTHETIC_CAPABILITIES)
            reason=None
            try:
                ex.submit(chunk); ex.advance(ex.now_ms+50)
            except ActionConflict as exc:
                rejected+=1; reason=str(exc); ex.advance(ex.now_ms+50)
            events=tuple(ex.history[history:]); history=len(ex.history)
            effect=env.apply_events(events); false+=effect.false_click
            trace.append(dict(turn=turn,cursor_uv=before,pred_dx=step.dx,pred_dy=step.dy,
                pred_lmb=step.commands[0],target_bbox=target.bbox,target_center=target.center,target_handle=target.handle,
                cursor_after=env.cursor,clicked_hit=effect.target_hit,clicked_miss=effect.false_click,
                task_done=effect.task_done,rejected=reason,events=[asdict(e) for e in events]))
            if effect.task_done: success=True; break
    finally:
        ex.hard_cancel()
        cleanup=tuple(ex.history[history:])
        if cleanup: env.apply_events(cleanup)
    return dict(success=success,false_clicks=false,stuck_holds=sum(ex.held),rejected=rejected,chunks=turn+1,
                trace=trace,latencies_ms=timings)
