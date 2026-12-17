"""Step6B: lifecycle leaks, cache growth, MEM graph/reset, cue leakage and goal swaps.
Existing adapter tests are single-call stateless gradient checks; these cover
cross-tick retention and isolation, without touching a GPU or native input.
"""
import os,sys,subprocess
from pathlib import Path
from dataclasses import replace
import numpy as np
import pytest
from legamer.envs.memory_cue import MemoryCueEnv,MemoryCueOracle
from legamer.core.action import ActionStep
from legamer.core.action_registry import PHYSICAL_CHANNELS as CHANNELS


def test_memory_oracle_determinism_and_hidden_cue_is_not_external_state():
    traces=[]
    for _ in range(2):
        env=MemoryCueEnv();env.reset(12,delay_ticks=12);oracle=MemoryCueOracle();trace=[]
        while not env.done:
            action=oracle.act(env);trace.append((env.phase,action.dx,action.dy,action.commands[0]));env.step(action)
        assert env.success and not env.false_clicks;env.close();traces.append(trace)
    assert traces[0]==traces[1]
    a=MemoryCueEnv();b=MemoryCueEnv();a.reset(7,cue_index=0);b.reset(7,cue_index=1)
    assert not np.array_equal(a.observe().image,b.observe().image)
    move=ActionStep('cheat',0,dx=32,commands=(3,)+(0,)*111)
    for _ in range(10):a.step(move);b.step(ActionStep('wait',0))
    assert a.phase=='choice' and np.array_equal(a.observe().image,b.observe().image)
    assert a.observe().goal_text==b.observe().goal_text and a.action_state()==b.action_state()
    a.close();b.close()
    repo=Path(__file__).resolve().parents[1]
    r=subprocess.run([sys.executable,'-I','-B','-c',"import sys;sys.path.insert(0,sys.argv[1]);import legamer.envs.memory_cue;assert 'torch' not in sys.modules;assert not any(k.startswith(('PyQt5','PySide6')) for k in sys.modules)",str(repo/'src')],capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stderr


def setup_policy(mem=0,budget=32):
    import torch
    torch.set_num_threads(1);torch.manual_seed(21)
    from legamer.adapters.hnets import HNetBCPolicy,HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec,VisionHiTConfig
    cfg=HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),center=CenterSpec(dim=64,pattern='GA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
    vc=VisionHiTConfig(patch_size=32,d_lv1=32,d_lv2=48,d_lv3=64,heads_lv1=4,heads_lv2=4,heads_lv3=4,num_slots=2,window_size=2,ffn_mult=2.)
    p=HNetBCPolicy(HierarchicalHNetLM(cfg),vision_cfg=vc,vision_backend='hit',num_mem_tokens=mem,max_center_tokens=budget)
    from legamer.core.action import ActionState
    sample=dict(images=np.zeros((4,3,256,256),np.uint8),frame_ids=(None,None,None,'f0'),goal_text='Click red.',state=ActionState(supported=(True,)+(False,)*111),episode_id='ep',decision_ns=0,target_version='window',control_source='demo',input_epoch=1)
    p.training_capabilities=(True,)+(False,)*111
    return p,sample


@pytest.mark.parametrize('backend', ['hit', 'conv_precision'])
def test_repeated_goal_reuses_projection_without_changing_features(backend):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy

    p, sample = setup_policy()
    if backend == 'conv_precision':
        p = HNetBCPolicy(p.lm, vision_backend=backend, max_center_tokens=32)
    p.eval()
    calls = []
    hook = p.goal_projection.register_forward_hook(lambda *_: calls.append(True))
    inputs = [
        dict(sample, goal_text=text, decision_ns=i * 50_000_000)
        for i, text in enumerate(('왼쪽!', '왼쪽!', '', '왼쪽!'))
    ]
    with torch.no_grad():
        expected = []
        for row in inputs:
            p._goal_bias_cache = None
            hidden, state = p.features(row)
            expected.append((hidden.clone(), state))
        assert len(calls) == 4
        p.reset_memory()
        calls.clear()
        for row, (hidden, state) in zip(inputs, expected):
            actual, actual_state = p.features(row)
            assert torch.equal(actual, hidden) and actual_state == state
        assert len(calls) == 3

        p.reset_memory()
        ids, _, token = p._goal_features('', torch.device('cpu'))
        assert ids.tolist() == [[256]] and token.dtype == torch.float32
        with torch.autocast('cpu', dtype=torch.bfloat16):
            _, _, amp = p._goal_features('', torch.device('cpu'))
            assert amp.dtype == torch.bfloat16
        weights = {key: value.clone() for key, value in p.state_dict().items()}
        weights['goal_projection.bias'].add_(1)
        source = p._goal_features('new goal', torch.device('cpu'))[-1]
        p.load_state_dict(weights)
        updated = p._goal_features('new goal', torch.device('cpu'))[-1]
        assert not torch.equal(source, updated)

    p.train()
    token = p._goal_features('new goal', torch.device('cpu'))[-1]
    token.sum().backward()
    assert p.goal_projection.weight.grad is not None and p._goal_bias_cache is None
    hook.remove()



def test_training_reuses_long_goal_bytes_without_aliasing_token_ids():
    import torch

    policy, _ = setup_policy()
    text = '왼쪽 doorを開けて。' * 4
    device = torch.device('cpu')
    policy.train()
    with torch.inference_mode():
        ids, _, _ = policy._goal_features(text, device)
        ids.zero_()

    ids, _, token = policy._goal_features(text, device)
    assert ids.tolist() == [list(text.encode('utf8'))]
    token.sum().backward()
    assert policy.goal_projection.weight.grad is not None

def test_lifecycle_persists_then_isolates_every_boundary():
    import torch
    p,s=setup_policy(8);p.eval()
    with torch.no_grad():
        p.features(s);epoch=p.session.session_epoch;count=p.session.center_state['total_count'];resets=p.reset_count
        s=dict(s,decision_ns=50_000_000,frame_ids=(None,None,'f0','f1'));p.features(s)
        assert p.session.session_epoch==epoch and p.reset_count==resets and p.session.center_state['total_count']>count
        for key,value,reason in [('episode_id','other','episode_start'),('target_version','window2','window_change'),('control_source','user_takeover','user_takeover'),('control_source','policy','source_change'),('input_epoch',2,'discontinuity')]:
            s=dict(s,**{key:value},decision_ns=s['decision_ns']+50_000_000);old=p.session.session_epoch;p.features(s)
            assert p.session.session_epoch!=old and p.reset_history[-1]==reason


@pytest.mark.parametrize('mem',[0,8])
def test_mem_forward_backward_tbptt_and_reset_equivalence(mem):
    import torch
    p,s=setup_policy(mem);p.train()
    with p.memory_chunk():
        p.features(s);h,_=p.features(dict(s,decision_ns=50_000_000,frame_ids=(None,None,'f0','f1')))
        h.square().mean().backward()
    assert not any(v.grad is not None for v in p.lm.parameters())
    assert any(v.grad is not None and v.grad.abs().sum()>0 for v in p.vision.parameters())
    if mem:
        assert p.memory.initial.grad is not None and torch.isfinite(p.memory.initial.grad).all() and p.memory.initial.grad.abs().sum()>0
        assert p.mem_state.grad_fn is None
    else:assert p.mem_state is None
    p.eval()
    with torch.no_grad():
        p.reset_memory();a=p.features(s)[0].clone();p.features(dict(s,decision_ns=50_000_000));p.reset_memory();b=p.features(s)[0]
    assert torch.allclose(a,b,atol=1e-6)


def test_bounded_session_matches_native_before_eviction_and_stays_bounded():
    import torch
    from hnets.multimodal_session import MultimodalSession
    from legamer.adapters.hnets import BoundedSession
    p,_=setup_policy();a=BoundedSession(p.lm,platon_fusion=p.fusion,max_center_tokens=8)
    b=MultimodalSession(p.lm,platon_fusion=p.fusion,max_center_tokens=256)
    with torch.no_grad():
        for i in range(16):
            tokens=torch.randn(1,2,64)
            x=a.consume_aligned_slot({'vision':tokens},a.stamp(i))['hidden']
            if i<4:
                y=b.consume_aligned_slot({'vision':tokens},b.stamp(i))['hidden'];assert torch.allclose(x,y,atol=1e-5)
            assert torch.isfinite(x).all() and a.center_state['count']<=8 and len(a.tape)<=8
            for block in a.center_state['blocks']:
                mix=block['mix']
                if 'k' in mix:assert mix['k'].size(2)<=8 and mix['v'].size(2)==mix['k'].size(2)-1
        assert a.center_state['total_count']==32 and a.event_seq==16
        from hnets.multimodal_session import SessionConflict
        before=a.center_state;hidden=a.last_hidden
        with pytest.raises(SessionConflict,match='single event exceeds center budget'):
            a.consume_aligned_slot({'vision':torch.randn(1,9,64)},a.stamp(16))
        assert a.center_state is before and a.last_hidden is hidden and a.event_seq==16 and a.revision==16


def test_same_screen_swapped_goal_is_accepted_and_reset_isolates_it():
    import torch
    p,s=setup_policy(8);p.eval()
    with torch.no_grad():
        red=p.features(s)[0];p.reset_memory();blue=p.features(dict(s,goal_text='Click blue.'))[0]
        p.reset_memory();red_again=p.features(s)[0]
    assert not torch.allclose(red,blue) and torch.allclose(red,red_again,atol=1e-6)

def test_reset_boundary_does_not_replay_old_window_frames():
    import torch
    p,s=setup_policy();p.eval()
    with torch.no_grad():
        p.features(s)
        changed=dict(s,decision_ns=50_000_000,control_source='user_takeover',frame_ids=(None,None,'f0','new'),
                     frame_available_ns=(-1,-1,0,50_000_000),frame_target_versions=(None,None,'window','window'))
        p.features(changed)
    assert 'f0' not in p._seen and 'new' in p._seen

def test_actual_memory_case_generator_crosses_every_layout_with_all_answers():
    from legamer.envs.memory_cue import balanced_memory_cases
    cases=balanced_memory_cases(12,seed_base=10000)
    for scene in sorted({s for s,c in cases}):
        tapes=[];targets=[]
        for s,c in cases:
            if s!=scene:continue
            env=MemoryCueEnv();env.reset(s,cue_index=c);history=[]
            for _ in range(10):
                history.append(env.observe().image.copy());env.step(ActionStep('wait',0))
            history.append(env.observe().image.copy());tapes.append(np.stack(history[-4:]));targets.append(env.ui._target_id);env.close()
        assert len(set(targets))==4 and all(np.array_equal(tapes[0],t) for t in tapes[1:])
