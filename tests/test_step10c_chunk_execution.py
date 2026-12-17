"""Native CPU chunks and virtual multi-step scheduling/interrupts/cleanup."""
from pathlib import Path
from dataclasses import replace
import subprocess,sys
import numpy as np
import pytest
from legamer.core.action import ActionChunk, ActionStep
from legamer.core.action_registry import PHYSICAL_CHANNELS as CHANNELS
from legamer.runtime.chunk_runner import ChunkExecutionController,rollout_chunked,frame_mean_abs_diff
from legamer.envs.synthetic_ui import SyntheticUIEnv


def _fixture_action_chunk(*args, **kwargs):
    from legamer.core.action import ActionChunk as Chunk
    kwargs.setdefault('capabilities', (True,) * 112)
    return Chunk(*args, **kwargs)


def proposal(sample,*,commit_prefix=4,commands=None):
    return _fixture_action_chunk('test',tuple(ActionStep(str(i),i*50,commands=commands or (0,) * len(CHANNELS)) for i in range(commit_prefix)),commit_prefix)


def test_layer_isolation_and_normalized_image_difference():
    repo=Path(__file__).resolve().parents[1];code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.runtime.chunk_runner;assert 'torch' not in sys.modules and not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)"
    run=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True);assert run.returncode==0,run.stderr
    for shape in ((3,5,7),(5,7,3)):
        a=np.zeros(shape,np.uint8);b=np.full(shape,255,np.uint8)
        assert frame_mean_abs_diff(a,a)==0. and frame_mean_abs_diff(a,b)==1.
    with pytest.raises(ValueError):frame_mean_abs_diff(np.zeros((3,4,5),np.uint8),np.zeros((3,5,5),np.uint8))
    with pytest.raises(ValueError):frame_mean_abs_diff(np.zeros((3,4,5)),np.zeros((3,4,5)))


def test_four_steps_per_brain_and_virtual_20hz():
    controller=ChunkExecutionController(proposal)
    metas=[controller.next_step(dict(goal_text='stay'))[1] for _ in range(12)]
    assert controller.stats()==dict(brain_calls=3,executed_steps=12,steps_per_brain_call=4.,interrupt_counts={})
    assert [m['chunk_step_index'] for m in metas]==[0,1,2,3]*3 and [m['reused_chunk'] for m in metas]==[False,True,True,True]*3
    env=SyntheticUIEnv();result=rollout_chunked(env,proposal,max_steps=12)
    assert result['brain_calls']==3 and result['executed_steps']==12 and result['steps_per_brain_call']==4. and result['stuck_holds']==0
    assert [t['at_ms'] for t in result['trace']]==list(range(0,600,50)) and len(result['latencies_ms'])==3


def test_rollout_observation_keeps_the_causal_predecessor_across_a_gap():
    from types import SimpleNamespace
    from legamer.core.schema import FrameRecord
    from legamer.dataset.window import ObservationAssembler
    from legamer.runtime.synthetic_rollout import _RolloutObservationWindow

    window = _RolloutObservationWindow('gap')
    full = ObservationAssembler()
    rows = []
    pictures = {}
    for turn, ms in enumerate((0, 50, 100, 150, 400, 417, 450, 500, 550)):
        now = ms*1_000_000
        image = np.full((3, 4, 5), turn, dtype=np.uint8)
        observation = SimpleNamespace(image=image, target_version='a' if turn < 5 else 'b',
                                      goal_text='observe')
        fid = f'gap-{turn}'
        rows.append(FrameRecord(fid, 'gap', 'screen', turn, now, now,
                                observation.target_version))
        pictures[fid] = image
        previous = full.assemble('gap', now, rows, pictures.__getitem__, goal_text='observe')
        current = window.assemble(now, turn, observation, None)
        for key in previous:
            if isinstance(previous[key], np.ndarray):
                np.testing.assert_array_equal(current[key], previous[key])
            else:
                assert current[key] == previous[key]
        if ms == 400:
            assert tuple(window.pictures) == ('gap-3', 'gap-4')
    assert set(window.pictures) < set(pictures)


def test_goal_interrupt_overrides_prediction_input_and_can_disable():
    seen=[]
    def predict(sample,**kw):seen.append(sample['goal_text']);return proposal(sample,**kw)
    c=ChunkExecutionController(predict);c.next_step(dict(goal_text='old'));_,meta=c.next_step(dict(goal_text='old'),goal_text='new')
    assert meta['interrupt_reason']=='goal_change' and meta['chunk_step_index']==0 and seen==['old','new']
    c=ChunkExecutionController(proposal,interrupt_on_goal_change=False);c.next_step(dict(goal_text='one'));_,meta=c.next_step(dict(goal_text='two'));assert meta['reused_chunk'] and meta['interrupt_reason'] is None


def test_scene_interrupt_owns_start_frame_copy():
    image=np.zeros((3,4,5),np.uint8);c=ChunkExecutionController(proposal,scene_change_threshold=.2)
    c.next_step(dict(goal_text='same'),current_frame=image);image[:]=255
    _,meta=c.next_step(dict(goal_text='same'),current_frame=image)
    assert meta['interrupt_reason']=='scene_change' and c.brain_calls==2
    _,meta=c.next_step(dict(goal_text='same'),current_frame=image);assert meta['reused_chunk']
    with pytest.raises(ValueError):ChunkExecutionController(proposal,scene_change_threshold=0)


def test_boundary_hook_reads_post_execution_state_and_manual_reset():
    applied=[]
    def stop(step,index):assert len(applied)>index;return index==1
    c=ChunkExecutionController(proposal,stop_predicate=stop)
    for _ in range(3):
        step,meta=c.next_step(dict(goal_text='same'));applied.append(step)
    assert meta['interrupt_reason']=='boundary_stop' and c.stats()['interrupt_counts']['boundary_stop']==1 and c.brain_calls==2
    c.invalidate();_,meta=c.next_step(dict(goal_text='same'));assert meta['interrupt_reason']=='manual_reset' and not meta['reused_chunk']
    result=rollout_chunked(SyntheticUIEnv(),proposal,max_steps=8,stop_predicate=lambda step,index:index==1)
    assert result['brain_calls']==4 and result['interrupt_counts']=={'boundary_stop':3}


def test_conflict_drops_tail_counts_only_executed_steps_and_releases_owned_hold():
    def predict(sample,*,commit_prefix):
        commands=(1,)+(0,) * (len(CHANNELS) - 1)
        steps=tuple(ActionStep(str(i),i*50,commands=commands if i==0 else (3,)+(0,) * (len(CHANNELS) - 1)) for i in range(commit_prefix))
        return _fixture_action_chunk('conflict',steps,commit_prefix)
    env=SyntheticUIEnv();result=rollout_chunked(env,predict,max_steps=4)
    assert result['rejected']>0 and result['stuck_holds']==0 and not env._left_down
    assert result['executed_steps']==4-result['rejected'] and result['brain_calls']>1
    assert result['interrupt_counts']['manual_reset']==result['rejected']


def test_exception_after_down_also_applies_final_cleanup():
    env=SyntheticUIEnv();calls=[]
    def bad(sample,**kw):
        calls.append(1)
        if len(calls)>1:raise RuntimeError('brain unavailable')
        return proposal(sample,commit_prefix=1,commands=(1,)+(0,) * (len(CHANNELS) - 1))
    with pytest.raises(RuntimeError,match='unavailable'):rollout_chunked(env,bad,max_steps=3,commit_prefix=1)
    assert not env._left_down


def test_success_discards_tail_and_profile_clock_budgets():
    env=SyntheticUIEnv();target=env._target();env.cursor=target.center
    def click(sample,**kw):return proposal(sample,commands=(3,)+(0,) * (len(CHANNELS) - 1),**kw)
    result=rollout_chunked(env,click,max_steps=12)
    assert result['success'] and result['executed_steps']==1 and result['brain_calls']==1 and result['stuck_holds']==0
    for k in (0,9,True):
        with pytest.raises(ValueError):ChunkExecutionController(proposal,commit_prefix=k)
    def wrong_clock(sample,**kw):return _fixture_action_chunk('late',(ActionStep('0',0),ActionStep('1',100)),2)
    with pytest.raises(ValueError,match='offsets'):ChunkExecutionController(wrong_clock).next_step({})
    def wrong_profile(sample,**kw):return replace(proposal(sample,**kw),profile='game_raw_counts')
    with pytest.raises(ValueError,match='profile'):ChunkExecutionController(wrong_profile).next_step({})


def test_real_cpu_policy_chunk_prefix_compatibility_and_synthetic_rollout():
    import torch
    from legamer.adapters.rest import synthetic_demo_components
    from legamer.core.schema import FrameRecord
    from legamer.core.action import ActionState
    from legamer.dataset.window import ObservationAssembler
    actor=synthetic_demo_components()[0];actor.eval();env=SyntheticUIEnv();obs=env.observe();record=FrameRecord('frame','test','screen',0,0,0,obs.target_version)
    sample=ObservationAssembler().assemble('test',0,[record],lambda fid:obs.image,goal_text=obs.goal_text,state=ActionState(supported=(True,)+(False,)*111,cursor_uv=obs.cursor_uv))
    chunk=actor.predict_chunk(sample);assert chunk.profile==sample['state'].profile and len(chunk.steps)==chunk.commit_prefix==4 and all(s.offset_ms==i*50 for i,s in enumerate(chunk.steps))
    assert actor.last_timings['total']>=actor.last_timings['action']>=0
    actor.reset_memory('discontinuity');short=actor.predict_chunk(sample,commit_prefix=2);assert len(short.steps)==short.commit_prefix==2
    actor.reset_memory('discontinuity');single=actor.predict(sample);actor.reset_memory('discontinuity');one=actor.predict_chunk(sample,commit_prefix=1).steps[0]
    assert single==one
    for k in (0,5,True):
        with pytest.raises(ValueError,match='commit_prefix'):actor.predict_chunk(sample,commit_prefix=k)
    actor.reset_memory('discontinuity');result=rollout_chunked(env,actor.predict_chunk,max_steps=8)
    assert result['brain_calls']<=2 and result['stuck_holds']==0 and not env._left_down and result['rejected']==0
    assert all(not p.requires_grad and p.grad is None for p in actor.lm.parameters())
