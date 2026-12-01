"""Torch-free synthetic rollout. Oracle details are logged only after prediction."""
from dataclasses import asdict,replace
import time
from ..core.codec import ActionStep,ActionChunk,VirtualExecutor,MOTION,ActionConflict
from ..core.schema import FrameRecord
from ..dataset.window import ObservationAssembler


def rollout(env,predict,*,max_chunks=8,episode_id='live'):
    if type(max_chunks) is not int or max_chunks<1: raise ValueError('positive rollout budget required')
    assembler=ObservationAssembler(); ex=VirtualExecutor(lease_until_ms=100_000)
    frames=[]; pictures={}; history=0; false=0; rejected=0; success=False; trace=[]; timings=[]
    try:
        for turn in range(max_chunks):
            now=ex.now_ms*1_000_000; obs=env.observe(); fid=f'{episode_id}-{turn}'
            frames.append(FrameRecord(fid,episode_id,'screen',turn,now,now,obs.target_version)); pictures[fid]=obs.image
            state=replace(ex.snapshot(cursor_uv=obs.cursor_uv),supported=(True,)+(False,)*62,last_executed=(0.,0.,0.))
            sample=assembler.assemble(episode_id,now,frames,pictures.__getitem__,goal_text=obs.goal_text,state=state)
            before=obs.cursor_uv; start=time.perf_counter(); step=predict(sample); timings.append((time.perf_counter()-start)*1000)
            # Prediction is complete; evaluator-only target access cannot condition it.
            target=env._target()
            converted=ActionStep(str(turn),0,step.dx,step.dy,tuple(step.commands),step.wheel_y,step.text,step.kind)
            ex.obs_id=obs.obs_id
            chunk=ActionChunk(f'rollout-{turn}',(converted,),1,obs_id=obs.obs_id,start_ms=ex.now_ms,
                              available_at_ms=ex.now_ms,lease_until_ms=100_000)
            reason=None
            try:
                ex.submit(chunk); ex.advance(ex.now_ms+50)
            except ActionConflict as exc:
                rejected+=1; reason=str(exc); ex.advance(ex.now_ms+50)
            events=tuple(ex.history[history:]); history=len(ex.history)
            effect=env.apply_events(events); false+=effect.false_click
            trace.append(dict(turn=turn,cursor_uv=before,pred_dx=MOTION.decode(step.dx),pred_dy=MOTION.decode(step.dy),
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
