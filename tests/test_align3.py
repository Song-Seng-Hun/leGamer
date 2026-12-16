"""ALIGN-3 real small-model contracts plus deterministic clock/replay checks."""
from dataclasses import replace
import copy,json,time
import numpy as np
import pytest
from legamer.core.action_v2 import ActionStateV2,ActionStepV2,ActionChunkV2,MotionSpec
from legamer.core.deployment import DeploymentContract,ActuatorSnapshot,format_goal
from legamer.runtime.chunk_runner import plan_phase

def test_observation_phase_skips_motion_only_and_refuses_lost_edges():
    p=ActionChunkV2('p',tuple(ActionStepV2(str(i),50*i,dx=1.) for i in range(4)),4)
    assert plan_phase(p,100_000_000,160_000_000)==(2,200_000_000)
    assert plan_phase(p,100_000_000,100_000_000,lead_ns=0)==(0,100_000_000)
    with pytest.raises(ValueError,match='expired_horizon'):plan_phase(p,0,199_000_000)
    with pytest.raises(ValueError,match='stale_observation'):plan_phase(p,0,400_000_000)
    edge=replace(p,capabilities=(True,)*112,steps=(replace(p.steps[0],commands=(1,)+(0,)*111),)+p.steps[1:])
    with pytest.raises(ValueError,match='expired_action_edge'):plan_phase(edge,0,60_000_000)


def test_phase_uses_observation_decision_without_refreshing_capture_deadman():
    plan=ActionChunkV2('aligned',tuple(ActionStepV2(str(i),50*i) for i in range(4)),4)
    assert plan_phase(plan,10_000_000,115_000_000,timing_policy='live_suffix')==(3,160_000_000)
    assert plan_phase(plan,10_000_000,115_000_000,timing_policy='live_suffix',action_anchor_ns=60_000_000)==(2,160_000_000)
    with pytest.raises(ValueError,match='stale_observation'):
        plan_phase(plan,10_000_000,410_000_000,timing_policy='live_suffix',action_anchor_ns=390_000_000)
    with pytest.raises(ValueError,match='invalid action anchor'):
        plan_phase(plan,10_000_000,115_000_000,action_anchor_ns=116_000_000)

def test_timestamped_confirmed_state_and_instruction_snapshot():
    from legamer.runtime.instruction_slot import InstructionSlot
    s=ActuatorSnapshot(ActionStateV2(last_executed=(3.,1.,0.)),123,True,ActionStepV2('done',0,3.,1.))
    assert ActuatorSnapshot.from_dict(s.to_dict())==s
    slot=InstructionSlot(default_ttl_ns=10)
    slot.inject('[SYS2] move',source='sys2',now_ns=100)
    assert slot.snapshot(109)==dict(goal_text='[SYS2] move',goal_source='sys2',instruction_version=1,instruction_expires_ns=110)
    assert slot.snapshot(110)['goal_text']=='' and slot.version==2
    with pytest.raises(ValueError,match='mismatch'):slot.inject('[USER] x',source='sys2',now_ns=111)

@pytest.mark.parametrize('text, body, formatted', [
    ('  move ] right  ', 'move ] right', '[SYS2] move ] right'),
    (' [SYS2]   move ', 'move', '[SYS2] move'),
    ('[SYS2][SYS2] move', '[SYS2] move', '[SYS2] move'),
    ('[SYS2]  ', '', ''),
])
def test_live_instruction_keeps_body_and_formatted_goal(text, body, formatted):
    from legamer.runtime.instruction_slot import InstructionSlot

    slot = InstructionSlot()
    assert slot.inject(text, now_ns=1)
    assert slot.active.text == body
    assert slot.snapshot(1)['goal_text'] == formatted


def make_policy(size=(32,32),contract=None,with_audio=False):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from hnets.model import HierarchicalHNetLM,HierarchicalHNetConfig,StageSpec,CenterSpec
    from hnets.vision_hit import PartialWindowVisionHiTConfig
    torch.set_num_threads(1);torch.manual_seed(34)
    lm=HierarchicalHNetLM(HierarchicalHNetConfig(stages=(StageSpec(64,1,1,head_dim=32),StageSpec(128,1,1,head_dim=32)),center=CenterSpec(192,head_dim=32,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8))
    vision=PartialWindowVisionHiTConfig(img_size=size,patch_size=32 if size==(448,768) else 8,t_patch=4,d_lv1=64,d_lv2=128,d_lv3=192,heads_lv1=2,heads_lv2=4,heads_lv3=6,window_size=2,num_slots=32,grouping_mode='fixed',ffn_mult=2)
    return HNetBCPolicy(lm,architecture='unified_platon',action_format='action-v2',vision_cfg=vision,deployment_contract=contract,with_audio=with_audio,realtime_accel='off')

def sample(size=(32,32),contract=None):
    return dict(images=np.full((4,3,*size),55,np.uint8),frame_available_ns=(0,)*4,frame_capture_ns=(0,)*4,frame_ids=('a',)*4,frame_stack=4,
        decision_ns=100_000_000,episode_id='ep',target_version='t',input_epoch=1,control_source='demo',goal_text='go',goal_source='sys2',state=ActionStateV2(supported=(True,)*112),
        target_steps=tuple(ActionStepV2(str(i),i*50) for i in range(4)),action_loss_mask=np.ones(4,dtype=bool),channel_label_mask=((True,)*112,)*4,training_capabilities=(True,)*112,motion=MotionSpec(),
        **({'deployment_contract':contract.to_dict()} if contract else {}))

def test_gpu_clip_cache_reuses_normalized_frames_and_checks_capture_binding():
    import torch
    from legamer.runtime.async_backends import _CudaVisionClip

    cache = _CudaVisionClip(torch)
    source = np.arange(8*3*4*4, dtype=np.uint8).reshape(8,3,4,4)

    def prepare(indices, target='a', dtype=torch.float32):
        indices = tuple(indices)
        pixels = source[list(indices)]
        item = dict(images=pixels, frame_ids=indices, frame_capture_ns=indices,
                    frame_available_ns=indices, frame_target_versions=(target,)*4,
                    episode_id='ep', target_version=target)
        out = cache.prepare(item, torch.device('cpu'), dtype)
        assert torch.equal(out, torch.as_tensor(pixels).to(dtype).div(255.))
        return out

    original = prepare((0,0,1,2))
    assert prepare((0,0,1,2)) is original
    prepare((1,2,4,4))
    assert torch.equal(original, torch.as_tensor(source[[0,0,1,2]]).float().div(255.))
    source[4].fill(255)  # Reused IDs must not authorize pixels from another capture target.
    prepare((1,2,4,4), target='b')
    prepare((1,2,4,4), target='b', dtype=torch.float16)
    fallback = dict(images=source[:4])
    assert cache.prepare(fallback, torch.device('cpu'), torch.float16) is fallback['images']


@pytest.mark.parametrize(('x', 'carry', 'delta', 'predicted'), [
    (39, 0., (.5, .5), (39, 40)),
    (39, .3, (.3, 0.), (40, 40)),
    (79, 0., (.3, .3), (79, 79)),
])
def test_platon_preview_uses_integer_pixels_and_motion_carry(monkeypatch, x, carry, delta, predicted):
    from types import SimpleNamespace
    import torch
    from legamer.core.action_registry import CHANNELS_V2

    policy = make_policy().eval()
    policy.first_action_index = 1
    item = sample()
    state = replace(item['state'], width=80, height=60, cursor_uv=(x/79, 20/59),
                    cursor_position_valid=True, cursor_visible=True)
    item.update(state=state, motion_carry=(carry, 0.))
    button = CHANNELS_V2.index('LMB')
    commands = tuple(1 if x == 79 and i == button else 0 for i in range(112))
    moves = (ActionStepV2('a', 0, dx=delta[0]), ActionStepV2('b', 0, dx=delta[1], commands=commands),
             ActionStepV2('c', 0))
    forecast = policy._forecast
    checked = []

    def trace(state, count, **kwargs):
        result = forecast(state, count, **kwargs)
        checked.extend(result[1])
        return result

    monkeypatch.setattr(policy, '_forecast', trace)
    scripted = iter(moves)
    monkeypatch.setattr(policy.action, 'materialize', lambda *a, **kw: [SimpleNamespace(steps=[next(scripted)])])
    with torch.no_grad():
        plan = policy.predict_chunk(item)
    assert tuple(s.cursor_uv for s in checked[1:]) == tuple((px/79, 20/59) for px in predicted)
    assert tuple(s.last_executed[0] for s in checked[1:]) == (predicted[0]-x, predicted[1]-predicted[0])
    assert (plan.steps[1].dx, plan.steps[2].dx) == delta
    assert plan.steps[2].commands == commands and not checked[-1].held[button]


def test_platon_live_action_is_ready_before_same_text_readout():
    import torch

    sync=make_policy().eval()
    live=make_policy().eval()
    sync.generate_talk=live.generate_talk=True
    item=sample()
    with torch.no_grad():
        for index in range(4):
            tick=dict(item,decision_ns=item['decision_ns']+50_000_000*index)
            expected=sync.predict_chunk(tick)
            actual=live.predict_chunk(tick,defer_talk=True)
            assert actual==expected
            assert not live._last_out['text_emitted'] and live.last_talk is None
            live.finish_live_talk()
            torch.testing.assert_close(live._last_out['text_logits'],sync._last_out['text_logits'],rtol=0.,atol=0.)
            assert live.last_talk==sync.last_talk
            before=live.last_talk
            live.finish_live_talk()
            assert live.last_talk is before


def test_platon_real_forward_backward_forecast_fork_reset_and_no_lm_copy():
    import torch
    p=make_policy();s=sample();before={k:v.clone() for k,v in p.lm.state_dict().items()}
    out=p.loss(s);out['loss'].backward()
    assert torch.isfinite(out['loss']) and any(x.grad is not None and x.grad.abs().sum()>0 for x in p.vision.parameters())
    assert any(x.grad is not None for x in p.action.parameters()) and all(x.grad is None for x in p.lm.parameters())
    assert all(torch.equal(v,p.lm.state_dict()[k]) for k,v in before.items())
    assert not any(k.startswith('core.lm.') for k in p.learned_state_dict())
    p.eval()
    with torch.no_grad():
        p.predict_chunk(s);tick=p._state_bundle['tick'];center=p._state_bundle['center'];hand=p._state_bundle['action']
        p._forecast(__import__('hnets.action_v2',fromlist=['ActionStateV2']).ActionStateV2(**vars(s['state'])),4)
        assert p._state_bundle['tick']==tick and p._state_bundle['center'] is center and p._state_bundle['action'] is hand
        p.predict_chunk(dict(s,decision_ns=s['decision_ns']+50_000_000));assert p._state_bundle['tick']==2
        p.predict_chunk(dict(s,episode_id='other',decision_ns=s['decision_ns']+100_000_000));assert p._state_bundle['tick']==1

def test_timed_platon_restarts_from_observation_when_forecast_crosses_deadline(monkeypatch):
    from types import SimpleNamespace
    import torch
    import legamer.adapters.hnets as adapter

    policy = make_policy().eval()
    policy.first_action_index = 1
    policy.state_recipe = 'observed-state-v2'
    item = dict(sample(), capture_decision_ns=0, suffix_plan_lead_ns=15_000_000)
    clock = iter((35_000_000, 35_000_001, 65_000_000))
    monkeypatch.setattr(adapter, 'time', SimpleNamespace(monotonic_ns=lambda: next(clock),
                                                          perf_counter=adapter.time.perf_counter))
    forecast = policy._forecast
    calls = []
    monkeypatch.setattr(policy.action, 'materialize', lambda *a, **kw: [
        SimpleNamespace(steps=[ActionStepV2('stationary', 0)])])

    def trace(state, count, *, start_index, **kwargs):
        results = forecast(state, count, start_index=start_index, **kwargs)
        calls.append((start_index, results[1][0], results[2]))
        return results

    monkeypatch.setattr(policy, '_forecast', trace)
    with torch.no_grad():
        chunk = policy.predict_chunk(item)

    assert [index for index, _, _ in calls] == [1, 2]
    assert calls[0][1] == calls[1][1]
    assert calls[1][1].held == item['state'].held
    assert calls[1][1].cursor_uv == item['state'].cursor_uv
    assert policy.forecast_start_index == 2
    assert policy.forecast_checked_ns == 65_000_000
    assert chunk.steps[:2] == (ActionStepV2('0', 0), ActionStepV2('1', 50))
    assert chunk.steps[2:] == calls[1][2]
    assert policy._state_bundle['tick'] == 1


@pytest.mark.parametrize(('moves', 'requested_count', 'retained'), [
    ((1., 1., 0.), 4, (1.,)),
    ((1., 1.), 3, (1.,)),
    ((2.,), 4, ()),
    ((-1., 1., -1.), 4, (-1., 1., -1.)),
])
def test_timed_platon_keeps_only_the_in_bounds_prefix(monkeypatch, moves, requested_count, retained):
    from types import SimpleNamespace
    import torch
    import legamer.adapters.hnets as adapter

    policy = make_policy().eval()
    policy.first_action_index = 1
    item = sample()
    state = replace(item['state'], width=80, height=60, cursor_uv=(78/79,20/59),
                    cursor_position_valid=True)
    item.update(state=state, capture_decision_ns=0, suffix_plan_lead_ns=15_000_000)
    monkeypatch.setattr(adapter, 'time', SimpleNamespace(monotonic_ns=lambda: 30_000_000,
                                                          perf_counter=adapter.time.perf_counter))
    candidates = iter(moves)
    readouts = []

    def materialize(*args, **kwargs):
        dx = next(candidates)
        readouts.append(dx)
        return [SimpleNamespace(steps=[ActionStepV2('candidate', 0, dx=dx)])]

    monkeypatch.setattr(policy.action, 'materialize', materialize)
    with torch.no_grad():
        plan = policy.predict_chunk(item, commit_prefix=requested_count)

    assert policy.forecast_start_index == 1
    if retained:
        assert plan.commit_prefix == 1 + len(retained) == len(plan.steps)
        assert tuple((s.offset_ms, s.dx) for s in plan.steps[1:]) == tuple(
            (50*i, dx) for i, dx in enumerate(retained, 1))
    else:
        assert plan is None
    assert len(readouts) == min(requested_count-1, len(retained)+1)


@pytest.mark.parametrize('first_action_index', (0, 1))
def test_platon_training_forecast_matches_live_capabilities_without_changing_observations(monkeypatch, first_action_index):
    import torch
    from legamer.core.action_registry import CHANNELS_V2
    w,e=(CHANNELS_V2.index(key) for key in ('W','E'))
    caps=tuple(i==w for i in range(112))
    contract=replace(DeploymentContract(),capability_limits=caps)
    policy=make_policy(contract.frame_size,contract).eval()
    policy.first_action_index = first_action_index
    offline=sample(contract.frame_size,contract)
    observed=replace(offline['state'],supported=(False,)*112)
    offline.update(state=observed,training_capabilities=caps,channel_label_mask=((False,)*112,)*4)
    captured=[]
    forecast=policy._forecast

    def inspect(state,count,**kwargs):
        rows,states,steps=forecast(state,count,**kwargs)
        captured.append((states,steps))
        return rows,states,steps

    materialize = policy.action.materialize

    def stationary_readout(*args, **kwargs):
        # Isolate channel legality from randomly initialized, possibly out-of-bounds motion.
        plans = materialize(*args, **kwargs)
        return [replace(plan, steps=tuple(replace(step, dx=0., dy=0.) for step in plan.steps))
                for plan in plans]

    monkeypatch.setattr(policy.action, 'materialize', stationary_readout)
    monkeypatch.setattr(policy,'_forecast',inspect)
    with torch.no_grad():
        bias=policy.action.channel_head.bias.view(112,4)
        policy.action.channel_head.weight.zero_()
        bias.fill_(-20)
        bias[:,0]=20
        bias[[w,e],1]=30
        assert torch.isfinite(policy.loss(offline)['loss'])
        train_states,train_steps=captured[-1]
        assert train_steps[0].commands[w]==1 and train_steps[0].commands[e]==0
        assert not any(train_states[0].owned) and train_states[1].held[w] and train_states[1].owned[w]
        assert offline['state'] is observed and not any(observed.supported) and not any(observed.owned)
        assert not any(offline['channel_label_mask'][0])

        policy.reset_memory()
        live=policy.predict_chunk(dict(offline,state=replace(observed,supported=caps)))
        live_states,live_steps=captured[-1]
        assert tuple(train_states)==tuple(live_states) and tuple(train_steps)==tuple(live_steps)==live.steps[first_action_index:]
        assert live.steps[first_action_index].offset_ms == first_action_index * 50
        if first_action_index:
            assert live.steps[0] == ActionStepV2('0', 0)
            anchor = 10_000_000
            assert plan_phase(live, anchor, anchor + 35_000_000, timing_policy='live_suffix') == (1, anchor + 50_000_000)
            assert plan_phase(live, anchor, anchor + 35_000_001, timing_policy='live_suffix') == (2, anchor + 100_000_000)

        policy.reset_memory()
        unarmed=policy.predict_chunk(offline)
        assert not any(unarmed.capabilities) and not any(any(step.commands) for step in unarmed.steps)
        with pytest.raises(ValueError,match='training capabilities must equal'):
            policy.loss(dict(offline,training_capabilities=(True,)*112))


def test_platon_masks_only_release_of_foreign_hold(monkeypatch):
    import torch
    from legamer.core.action_registry import CHANNELS_V2

    lmb, w, e = (CHANNELS_V2.index(key) for key in ('LMB', 'W', 'E'))
    p = make_policy()
    p.first_action_index = 1
    item = sample()
    state = replace(item['state'],
                    held=tuple(i in (lmb, w) for i in range(112)),
                    owned=tuple(i == w for i in range(112)))
    commands = tuple(2 if i in (lmb, w) else 1 if i == e else 0 for i in range(112))
    targets = list(item['target_steps'])
    targets[1] = replace(targets[1], dx=7., wheel_y=1, commands=commands)
    item.update(state=state, target_steps=tuple(targets),
                action_loss_mask=np.array([False, True, False, False]))
    forecast = p._forecast
    observed = {}

    def inspect(state, count, **kwargs):
        rows, states, steps = forecast(state, count, **kwargs)
        for key in ('raw_channel_logits', 'wheel_logits', 'coarse_logits'):
            observed[key] = rows[0][key]
            observed[key].retain_grad()
        assert states[0].held[lmb] and not states[0].owned[lmb]
        assert states[0].held[w] and states[0].owned[w]
        return rows, states, steps

    monkeypatch.setattr(p, '_forecast', inspect)
    loss = p.loss(item)['loss']
    assert torch.isfinite(loss)
    loss.backward()
    button_grad = observed['raw_channel_logits'].grad.reshape(112, 4)
    assert not torch.count_nonzero(button_grad[lmb])
    assert button_grad[w, 2] < 0 and button_grad[e, 1] < 0
    assert observed['wheel_logits'].grad[0, 0, 2] < 0
    assert torch.count_nonzero(observed['coarse_logits'].grad)
    assert item['target_steps'][1].commands[lmb] == 2
    assert item['channel_label_mask'][1][lmb]


@pytest.mark.parametrize(('first_action_index','state_recipe'), (
    (0, 'confirmed-prior-step-v1'), (1, 'confirmed-prior-step-v1'), (1, 'observed-state-v2'),
))
def test_native_geometry_checkpoint_roundtrip_and_cadence_forgery_refusal(first_action_index, state_recipe):
    import torch
    c=DeploymentContract(frame_size=(448,768),spatial_recipe='aspect-letterbox-448x768-v1')
    p=make_policy((448,768),c).eval();p.training_capabilities=c.capability_limits;p.successful_updates=1
    p.first_action_index = first_action_index
    p.state_recipe = state_recipe
    payload=p.checkpoint_payload();q=make_policy((448,768),c).eval();q.load_policy_checkpoint(payload)
    assert q.first_action_index == first_action_index and q.state_recipe == state_recipe
    assert not q.artifact_verified and q.core.with_audio is False and q.core.central_every_n_ticks==2
    assert 'frozen_lm_sha256' not in q.checkpoint_payload()['metadata']
    s=sample((448,768),c)
    with torch.no_grad():
        a=p.predict_chunk(s);b=q.predict_chunk(s);assert a==b and len(a.steps)==4
    bad=copy.deepcopy(payload);bad['metadata']['central_every_n_ticks']=4
    with pytest.raises(ValueError,match='mismatch'):q.load_policy_checkpoint(bad)
    bad=copy.deepcopy(payload);bad['metadata']['recipe_hash']='0'*64
    with pytest.raises(ValueError,match='mismatch'):q.load_policy_checkpoint(bad)
    assert q.first_action_index == first_action_index and q.state_recipe == state_recipe
    with pytest.raises(ValueError):p.predict_chunk(dict(s,goal_text='[USER] no',goal_source='self'))


def test_platon_observed_state_does_not_depend_on_previous_receipt(monkeypatch):
    import torch
    from legamer.core.action_registry import CHANNELS_V2

    w = CHANNELS_V2.index('W')
    p = make_policy().eval()
    p.state_recipe = 'observed-state-v2'
    p.first_action_index = 1
    base = sample()
    current = replace(base['state'], cursor_uv=(.3,.7), cursor_visible=True, cursor_position_valid=True,
                      held=tuple(i==w for i in range(112)))
    with_step = dict(base, state=replace(current,last_executed=(23.,-2.,1.)),
                     committed_step=ActionStepV2('previous',0,dx=23.,dy=-2.,wheel_y=1))
    without_step = dict(base, state=current, committed_step=None)
    conditioning = []
    pack = p.action.pack

    def inspect(states, steps):
        conditioning.append((states[0], steps[0]))
        return pack(states, steps)

    monkeypatch.setattr(p.action, 'pack', inspect)
    first = p.predict_chunk(with_step)
    first_hidden = p._last_shared_hidden.clone()
    observed_a = conditioning[0]
    conditioning.clear()
    p.reset_memory()
    second = p.predict_chunk(without_step)
    observed_b = conditioning[0]
    assert first == second
    assert torch.equal(first_hidden, p._last_shared_hidden)
    assert observed_a == observed_b
    assert observed_a[0].cursor_uv == (.3,.7) and observed_a[0].held[w]
    assert observed_a[0].kind == 'STATE' and observed_a[1].kind == 'PAD'
    assert with_step['state'].last_executed == (23.,-2.,1.)


def test_ordered_chunk_sampler_never_crosses_episodes():
    from types import SimpleNamespace
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.dataset.mixed import TickReference
    ref=TickReference('game',None,'ui_client_px','b',1,50,None,None,True)
    t=object.__new__(MixedGameTrainer);t.stateful=True;t.chunk_steps=3;t.burn_in=3;t.frame_stack=1;t.rng=np.random.default_rng(1)
    t.mixed=SimpleNamespace(sample=lambda rng:ref)
    class DS:
        index=[('a',0),('a',1),('b',0),('b',1),('b',2)]
        episodes={'b':{'signals':[{'decision_ns':i*50} for i in range(3)]}}
        def __len__(self):return len(self.index)
    t.datasets={'game':DS()};t.lookup={'game':{v:i for i,v in enumerate(DS.index)}}
    t.drop_prob=.5;t._next_sample=lambda r,**kw:(r.game,r)
    rows,warm=t._ordered_samples();assert warm==1 and [s.tick_index for _,s in rows]==[0,1,2]
    assert all(s.episode_id=='b' for _,s in rows)

@pytest.mark.parametrize('observed_state', (False, True))
@pytest.mark.parametrize('boundary', ('discontinuity', 'target_version', 'control_source', 'input_epoch'))
def test_temporal_burn_in_stops_at_latest_observation_boundary(boundary, observed_state):
    from types import SimpleNamespace
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.dataset.mixed import TickReference

    samples = [dict(decision_ns=i*50, target_version='window', control_source='demo', input_epoch=0)
               for i in range(6)]
    if boundary=='discontinuity':
        samples[2][boundary]=True
    else:
        for sample in samples[2:]:
            sample[boundary] = 1 if boundary=='input_epoch' else 'changed'

    class DS:
        index=[('ep',i) for i in range(len(samples))]
        def __len__(self):
            return len(self.index)
        def load_chunk(self, indices):
            return [samples[i] for i in indices]

    trainer=object.__new__(MixedGameTrainer)
    trainer.policy = make_policy()
    if observed_state:
        trainer.policy.state_recipe = 'observed-state-v2'
    trainer.stateful=True;trainer.chunk_steps=2;trainer.burn_in=8;trainer.frame_stack=4
    trainer.rng=np.random.default_rng(1);trainer.drop_prob=0.
    start=TickReference('game',None,'ui_client_px','ep',4,200,None,None,True)
    trainer.mixed=SimpleNamespace(sample=lambda rng:start)
    trainer.datasets={'game':DS()};trainer.lookup={'game':{key:i for i,key in enumerate(DS.index)}}
    trainer._next_sample=lambda r,**kw:(r.game,kw['loaded'])
    rows,warm_count=trainer._ordered_samples()
    first = 0 if observed_state and boundary in ('control_source', 'input_epoch') else 2
    assert warm_count == 4 - first
    assert [item['decision_ns'] for _, item in rows] == list(range(first * 50, 300, 50))


def test_observed_platon_resets_memory_on_live_boundaries_but_not_recording_provenance():
    import torch

    policy = make_policy().eval()
    policy.state_recipe = 'observed-state-v2'
    item = sample()
    start = item['decision_ns']
    variants = [
        (dict(item, decision_ns=start + 1, control_source='user_takeover', input_epoch=2), False),
        (dict(item, decision_ns=start + 2, discontinuity=True), True),
        (dict(item, decision_ns=start + 3, target_version='another_window'), True),
        (dict(item, decision_ns=start + 3, target_version='another_window'), True),
        (dict(item, decision_ns=start + 4, target_version='another_window', episode_id='next_episode'), True),
    ]
    with torch.inference_mode():
        policy.features(item)
        for observation, resets in variants:
            previous = policy.reset_count
            policy.features(observation)
            assert policy.reset_count - previous == int(resets)


def test_inference_hud_source_text_and_action_visibility():
    from PySide6.QtWidgets import QApplication
    from legamer.ui.inference_hud import InferenceHUD
    app=QApplication.instance() or QApplication([]);hud=InferenceHUD(show_actions=False)
    hud.feed(dict(kind='instruction',instruction_version=2,goal_text='move',goal_source='user'))
    assert hud.goal.text=='[USER] move'
    hud.feed(dict(kind='instruction',instruction_version=1,goal_text='stale',goal_source='self'))
    assert hud.goal.text=='[USER] move'
    hud.feed(dict(kind='talk',text='보고 있어',at_ns=100));assert hud.subtitle.visible and hud.subtitle.text=='보고 있어'
    hud.feed(dict(kind='talk',text='old',at_ns=99));assert hud.subtitle.text=='보고 있어'
    hud.feed(dict(kind='deadman'));assert not hud.subtitle.visible and not any(w.isVisible() for w in hud.overlays)
    for w in hud.overlays:w.close()


def _record_aligned_training_episodes(root):
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from test_step3 import FakeClock, FakeBackend

    for ep in range(2):
        clock=FakeClock();backend=FakeBackend(clock)
        observer=BufferedInputObserver(123,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
        with CaptureSession(root,123,backend=backend,clock=clock,observer=observer,action_format='action-v2',motion=MotionSpec(),goal_text='[SYS2] go') as session:
            origin=clock.t;session.poll()
            for at in (60,110,160,210,260,310):
                clock.t=origin+at*1_000_000;observer.emit('move',value=(1.,0.));session.poll()


def test_mixed_frame_cache_total_budget_preserves_pixels_and_decode_count(tmp_path):
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.dataset.window import DecodedFrameCache

    root = tmp_path/'game'
    _record_aligned_training_episodes(root)
    budget = 16 * 1024 * 1024
    trainer = MixedGameTrainer(make_policy(), dict(game=root, second=root), cache_bytes=budget,
                               training_capabilities=(True,) * 112, keep_idle_ratio=1.)
    one, two = (trainer.datasets[name] for name in ('game', 'second'))
    eid = one.episode_ids[0]
    fid = one.episodes[eid]['frame_records'][0].frame_id
    order = (one, two, one, two)

    shared = one.cache
    assert shared is two.cache and shared.budget == budget
    shared_pixels = [ds.frame_image(eid, fid) for ds in order]
    assert shared.bytes_used <= budget

    one.cache, two.cache = DecodedFrameCache(budget), DecodedFrameCache(budget)
    separate_pixels = [ds.frame_image(eid, fid) for ds in order]
    for actual, expected in zip(shared_pixels, separate_pixels, strict=True):
        np.testing.assert_array_equal(actual, expected)
    assert shared.decoder_opens == one.cache.decoder_opens + two.cache.decoder_opens == 2


def test_ordered_real_training_burnin_detach_and_temporal_replay(tmp_path, monkeypatch):
    import torch
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.core.frame_stack import RecentFrameStack

    root = tmp_path/'game'
    _record_aligned_training_episodes(root)
    p=make_policy();trainer=MixedGameTrainer(p,dict(game=root),chunk_steps=2,burn_in=1,drop_prob=.5,recon_weight=0.,frame_stack=4,training_capabilities=(True,)*112,keep_idle_ratio=1.)
    assert trainer.datasets['game'].cache.budget == 128 * 1024 * 1024
    options = dict(training_capabilities=(True,) * 112, keep_idle_ratio=1.)
    short = MixedGameTrainer(p, dict(game=root, second=root), **options)
    first, second = (short.datasets[game] for game in ('game', 'second'))
    assert all(ep['replay'].indexed_video for ep in first.episodes.values())
    assert first.cache is second.cache and first.cache.budget == 32 * 1024 * 1024
    eid = first.episode_ids[0]
    fid = first.episodes[eid]['frame_records'][0].frame_id
    original_pixels = first.frame_image(eid, fid)
    distinct_pixels = np.bitwise_not(original_pixels)
    # Two dataset entries may have the same episode and frame IDs.
    with monkeypatch.context() as patch:
        patch.setattr(second.episodes[eid]['replay'], 'indexed_images', lambda *_: (distinct_pixels,))
        np.testing.assert_array_equal(second.frame_image(eid, fid), distinct_pixels)
        np.testing.assert_array_equal(first.frame_image(eid, fid), original_pixels)
    assert first.cache.decoder_opens == 2
    assert not hasattr(short.mixed.games['game'][0], 'action')
    random = MixedGameTrainer(p, dict(game=root, second=root), stateful=False, **options)
    assert random.datasets['game'].cache is random.datasets['second'].cache
    assert random.datasets['game'].cache.budget == 128 * 1024 * 1024
    visits=[];original=p.features
    def observe(item):
        visits.append((item['episode_id'],item['decision_ns'],torch.is_grad_enabled(),item['goal_text']))
        return original(item)
    p.features=observe
    for _ in range(2):
        visits.clear();row=trainer.train_step();assert np.isfinite(row['loss'])
        assert len({v[0] for v in visits})==1 and [v[1] for v in visits]==sorted(v[1] for v in visits)
        assert any(v[2] for v in visits) and len({v[3] for v in visits})==1
        from legamer.adapters.hnets import detached
        assert p._state_bundle['central_memory'].grad_fn is None
    # Exact recorded/live 4-frame trace comparison, without importing future frames.
    ds=trainer.datasets['game'];eid=ds.episode_ids[0];episode=ds.episodes[eid]
    from collections import Counter
    decode = ds._decode_aligned_action
    decodes = Counter()

    def count_actions(row, packed_mask):
        decodes[row['tick_index']] += 1
        return decode(row, packed_mask)

    indices = (0, 0, 1)
    with monkeypatch.context() as patch:
        patch.setattr(ds, '_decode_aligned_action', count_actions)
        references = [ds[i] for i in indices]
        assert sum(decodes.values()) > len(decodes)
        unique_actions = set(decodes)
        # Earlier trainer steps may have populated the persistent cache. Check
        # both cold de-duplication and reuse of the resulting warm entries.
        ds._training_actions.clear()
        decodes.clear()
        clips = ds.load_chunk(iter(indices))
        assert decodes == dict.fromkeys(unique_actions, 1)
        ds.load_chunk(iter(indices))
        assert decodes == dict.fromkeys(unique_actions, 1)
    assert np.shares_memory(clips[0]['images'], clips[1]['images'])
    for clip, reference in zip(clips, references):
        np.testing.assert_array_equal(clip['images'], reference['images'])
        np.testing.assert_array_equal(clip['action_loss_mask'], reference['action_loss_mask'])
        for key in ('frame_ids', 'state', 'target_steps', 'channel_label_mask',
                    'observation_supported', 'actuator_capabilities', 'committed_step'):
            assert clip[key] == reference[key]
    assert not np.shares_memory(clips[0]['images'], references[0]['images'])
    ring=RecentFrameStack(frame_size=p.frame_size);j=0
    for i,(which,tick) in enumerate(ds.index):
        if which!=eid:continue
        s=ds[i];records=episode['frame_records']
        while j<len(records) and records[j].available_ns<=s['decision_ns']:
            r=records[j];ring.push(ds.frame_image(eid,r.frame_id),capture_ns=r.capture_ns,available_ns=r.available_ns,frame_seq=r.frame_seq,frame_id=r.frame_id,target_version=r.target_version);j+=1
        live=ring.snapshot()
        assert np.array_equal(live['images'],s['images']) and live['frame_ids']==s['frame_ids']
        assert max(s['frame_available_ns'])<=s['decision_ns']

    path=next((root/'signals').glob('*.parquet'))
    path.write_bytes(path.read_bytes()+b'changed')
    with pytest.raises(ValueError,match='asset checksum/path mismatch'):
        MixedGameTrainer(p,dict(game=root),**options)

def test_with_audio_explicit_inputs_and_shared_instruction_mailbox():
    import torch
    from legamer.runtime.async_pipeline import AsyncPipeline,AsyncConfig,BackendSpec,_instruction
    p=make_policy(with_audio=True).eval();s=sample()
    with pytest.raises(ValueError,match='audio_inputs'):p.features(s)
    s['audio_inputs']=dict(mel=torch.zeros(1,5,80),acoustic=torch.zeros(1,5,8),audio_valid=torch.zeros(1,5,dtype=torch.bool),audio_noise=torch.zeros(1,2,3,160))
    with torch.no_grad():p.predict_chunk(s,commit_prefix=1)
    runtime=AsyncPipeline(BackendSpec('test_temporal_runtime:FakeCapture'),BackendSpec('test_temporal_runtime:FakePolicy'),BackendSpec('test_temporal_runtime:FakeActuator',dict(audit='unused')),config=AsyncConfig(width=8,height=8))
    try:
        runtime.set_instruction('[USER] stop',source='user',ttl_ns=10,now_ns=100)
        active=_instruction(runtime.slots[3],109)
        assert active['goal_text']=='[USER] stop' and active['goal_source']=='user'
        assert _instruction(runtime.slots[3],110)==dict(active,goal_text='',goal_source=None)
    finally:runtime.stop()


def test_offline_platon_hash_cache_rechecks_same_stat_checkpoint(tmp_path, monkeypatch):
    from dataclasses import asdict
    import hashlib
    import io
    import os
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.dataset import recorder
    from legamer.tools import stt_model_hash

    if not stt_model_hash._on_local_ntfs(tmp_path):
        pytest.skip('persistent checkpoint digests require fixed Windows NTFS')
    source = make_policy()
    checkpoint = dict(model=source.lm.state_dict(), config=asdict(source.lm.cfg), step=5000)
    path = tmp_path/'base.pt'
    folder = tmp_path/'hashes'
    options = dict(device='cpu', architecture='unified_platon', action_format='action-v2',
                   vision_cfg=source.vision.cfg.to_dict(), _offline_lm_hash_cache=folder)

    def save():
        file = io.BytesIO()
        torch.save(checkpoint, file)
        data = file.getvalue()
        path.write_bytes(data)
        return hashlib.sha256(data).hexdigest()

    expected = save()
    full = stt_model_hash.file_sha256
    reads = []

    def trace(path):
        reads.append(path)
        return full(path)

    monkeypatch.setattr(stt_model_hash, 'file_sha256', trace)
    monkeypatch.setattr(recorder, 'digest', trace)
    assert HNetBCPolicy.from_checkpoint(path, **options).frozen_lm_sha256 == expected
    assert HNetBCPolicy.from_checkpoint(path, **options).frozen_lm_sha256 == expected
    assert reads == [path]
    assert HNetBCPolicy.from_checkpoint(
        path, _expected_frozen_lm_sha256=expected, **options).frozen_lm_sha256 == expected
    assert reads == [path, path]

    before = path.stat()
    key = next(name for name, tensor in checkpoint['model'].items()
               if tensor.is_floating_point() and tensor.ndim >= 2 and torch.count_nonzero(tensor))
    checkpoint['model'][key] = checkpoint['model'][key] * .5
    changed = save()
    os.utime(path, ns=(before.st_atime_ns, before.st_mtime_ns))
    after = path.stat()
    assert (after.st_size, after.st_mtime_ns) == (before.st_size, before.st_mtime_ns)
    assert changed != expected
    assert HNetBCPolicy.from_checkpoint(path, **options).frozen_lm_sha256 == changed
    assert reads == [path, path, path]
    with pytest.raises(ValueError, match='frozen LM SHA-256 mismatch'):
        HNetBCPolicy.from_checkpoint(path, _expected_frozen_lm_sha256=expected, **options)
    assert reads == [path, path, path, path]


def test_real_backend_checkpoint_loader_fake_live_and_protection_failure(tmp_path,monkeypatch):
    from dataclasses import asdict
    import torch
    import hashlib
    import shutil
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime.async_backends import HNetPolicyBackend
    c=DeploymentContract(frame_size=(448,768),spatial_recipe='aspect-letterbox-448x768-v1')
    source=make_policy((448,768),c)
    base=dict(model=source.lm.state_dict(),config=asdict(source.lm.cfg),step=5000)
    lm_path=tmp_path/'base.pt';artifact=tmp_path/'policy.pt'
    torch.save(base,lm_path)
    vision_cfg=source.vision.cfg.to_dict()
    options=dict(device='cpu',architecture='unified_platon',action_format='action-v2',deployment_contract=c.to_dict())
    p=HNetBCPolicy.from_checkpoint(lm_path,vision_cfg=vision_cfg,**options)
    p.training_capabilities=c.capability_limits;p.successful_updates=1
    payload=p.checkpoint_payload()
    assert payload['metadata']['frozen_lm_sha256']==hashlib.sha256(lm_path.read_bytes()).hexdigest()
    torch.save(payload,artifact)

    copied=tmp_path/'renamed.pt'
    shutil.copyfile(lm_path,copied)
    backend=HNetPolicyBackend(copied,vision_config=vision_cfg,policy_checkpoint=artifact,**options)
    from hnets.action_codec import encode_chunk as encode_hnet_chunk
    from legamer.core.codec import decode_chunk, encode_chunk

    predict_chunk = backend.policy.predict_chunk
    emitted = []

    def record_chunk(*args, **kwargs):
        chunk = predict_chunk(*args, **kwargs)
        emitted.append(chunk)
        return chunk

    s=sample((448,768),c);backend.prewarm(s)
    monkeypatch.setattr(backend.policy, 'predict_chunk', record_chunk)
    chunk=backend.predict_chunk(s,commit_prefix=4)
    assert chunk is emitted[0]
    wire = encode_chunk(chunk)
    assert wire == encode_chunk(decode_chunk(encode_hnet_chunk(emitted[0])))
    assert decode_chunk(wire) == chunk
    assert backend.validated_artifact and chunk.action_format=='action-v2' and len(chunk.steps)==4
    assert backend.policy._state_bundle['tick']==1
    backend.close()

    wrong_lm=tmp_path/'other-step5000.pt'
    key=next(key for key,value in base['model'].items()
             if value.is_floating_point() and value.ndim>=2 and torch.count_nonzero(value))
    original=base['model'][key]
    base['model'][key]=original*.5
    assert not torch.equal(original,base['model'][key])
    assert base['step']==5000
    torch.save(base,wrong_lm)
    checkpoint_load=torch.load
    with monkeypatch.context() as patch:
        reads=[]
        def inspect(path,**kwargs):
            reads.append(path)
            return checkpoint_load(path,**kwargs)
        patch.setattr(torch,'load',inspect)
        with pytest.raises(ValueError,match='frozen LM SHA-256 mismatch'):
            HNetPolicyBackend(wrong_lm,vision_config=vision_cfg,policy_checkpoint=artifact,**options)
        assert reads==[artifact]

    legacy=tmp_path/'unpinned.pt'
    payload['metadata'].pop('frozen_lm_sha256')
    torch.save(payload,legacy,_use_new_zipfile_serialization=False)
    offline=HNetPolicyBackend(lm_path,vision_config=vision_cfg,policy_checkpoint=legacy,**options)
    try:
        assert not offline.validated_artifact
        assert 'frozen_lm_sha256' not in offline.policy.checkpoint_payload()['metadata']
        assert offline.predict_chunk(s,commit_prefix=4).action_format=='action-v2'
    finally:offline.close()
    from PySide6.QtWidgets import QApplication
    from types import SimpleNamespace
    from legamer.ui.inference_hud import InferenceHUD
    app=QApplication.instance() or QApplication([])
    class FailedProtection:
        def apply(self,hwnd):return SimpleNamespace(ok=False,reason='denied')
    monkeypatch.delenv('QT_QPA_PLATFORM',raising=False)
    monkeypatch.setattr('legamer.ui.hud.native_allowed',lambda:True)
    hud=InferenceHUD(protection=FailedProtection())
    with pytest.raises(RuntimeError,match='capture protection'):hud.show()
    assert not any(w.isVisible() for w in hud.overlays)
    for w in hud.overlays:w.close()


@pytest.mark.parametrize('bad_artifact',(False,True))
def test_platon_cuda_backend_validates_before_precast_and_first_device_move(monkeypatch,bad_artifact):
    import torch
    from legamer.adapters.hnets import HNetBCPolicy
    from legamer.runtime import async_backends

    import weakref

    calls=[]
    source_weights=[]

    def load_artifact(*args, **kwargs):
        tensor = torch.ones(2, dtype=torch.float32)
        source_weights.append(weakref.ref(tensor))
        return {'learned': {'test': tensor}}

    class Policy:
        frame_stack=4
        frame_size=(448,768)
        artifact_verified=False
        deployment_contract=None

        def eval(self):return self

        def load_policy_checkpoint(self,value):
            assert value['learned']['test'] is source_weights[0]() and value['learned']['test'].dtype==torch.float32
            calls.append('validate')
            if bad_artifact:raise ValueError('rejected learned tensor')

        def to(self,device):
            assert device=='cuda'
            calls.append('transfer')
            return self

    policy=Policy()
    def from_checkpoint(*args, **kwargs):
        assert kwargs['device']=='cpu'
        calls.append('construct')
        return policy

    def cast(constructed,linear):
        assert constructed is policy and linear is torch.nn.Linear
        assert source_weights[0]() is None
        calls.append('precast')

    monkeypatch.setattr(HNetBCPolicy,'from_checkpoint',from_checkpoint)
    monkeypatch.setattr(torch,'load',load_artifact)
    monkeypatch.setattr(async_backends,'_store_live_projections_fp16',cast)
    options=dict(device='cuda',architecture='unified_platon',action_format='action-v2',
                 policy_checkpoint='learned.pt')
    if bad_artifact:
        with pytest.raises(ValueError, match='rejected learned tensor'):
            async_backends.HNetPolicyBackend('base.pt',**options)
        assert calls==['construct','validate']
    else:
        backend=async_backends.HNetPolicyBackend('base.pt',**options)
        assert calls==['construct','validate','precast','transfer']
        backend.close()


def test_pending_tap_forecast_is_conservative_and_byte_zero_budget():
    import torch
    p=make_policy().eval();p.generate_talk=True;p.max_talk_bytes=0;s=sample()
    bits=(True,)+(False,)*111
    s['state']=replace(s['state'],held=bits,owned=bits,pending_tap=bits)
    with torch.no_grad():chunk=p.predict_chunk(s)
    assert all(step.commands[0]==0 for step in chunk.steps) and p.last_talk is None


def test_confirmed_interval_age_and_nonterminal_cleanup_never_reset_stop():
    from test_action_v2_execution import setup
    c,_,clock,*_=setup()
    try:
        plan=ActionChunkV2('future',(ActionStepV2('s',0,1.,0.,commands=(1,)+(0,)*111),),1,start_ms=35,available_at_ms=0,obs_id=c.binding.obs_id,lease_until_ms=c.binding.lease_until_ms,capabilities=(True,)*112)
        assert c.submit(plan)
        clock.ms=35;assert c.tick()
        assert c.confirmed_step(84_999_999) is None
        assert c.confirmed_step(85_000_000).step_id=='s'
        assert c.confirmed_step(135_000_000) is None
        assert c.complete_plan('ttl_expired') and not c.stop_event.is_set() and not c.driver.owned
        assert c.confirmed_step(85_000_000) is None
        c.stop('user_stop');assert not c.complete_plan('ttl_expired') and c.stop_event.is_set()
    finally:c.close()


def test_real_spawn_instruction_expiry_returns_to_autonomous_and_keeps_running(tmp_path):
    from test_temporal_runtime import _runtime,_start_ready,_assert_clean
    runtime,audit=_runtime(tmp_path,delay=.13)
    _start_ready(runtime);runtime.set_instruction('go',source='user',ttl_ns=300_000_000)
    result=runtime.wait(1.5);state=_assert_clean(runtime,result,audit)
    assert result['inferences']>=3 and not any(e['kind']=='error' for e in result['events'])
    assert any(e['kind']=='instruction_cleared' and e['goal_text']=='' for e in result['events'])
    assert any(e['kind']=='instruction' and e['goal_text']=='' for e in result['events'])
    assert state['reason']=='shutdown'


def test_production_suffix_enqueue_uses_original_phase_and_future_controller_queue():
    from test_action_v2_execution import setup
    from legamer.runtime.async_backends import SafeActuatorBackend
    c,_,clock,*_=setup();backend=object.__new__(SafeActuatorBackend);backend.controller=c
    p=ActionChunkV2('p',tuple(ActionStepV2(str(i),i*50,dx=1.) for i in range(4)),4,capabilities=(True,)*112)
    try:
        assert backend.submit_plan(p,anchor_ms=0,start_index=1)
        assert [at for at,_,_ in c.core._queue]==[50,100,150]
        clock.ms=50;assert c.tick() and c.cursor[0]==81
        clock.ms=100;assert c.tick() and c.cursor[0]==82
        assert c.complete_plan('ttl_expired') and not c.core._queue and not c.stop_event.is_set()
    finally:c.close()
