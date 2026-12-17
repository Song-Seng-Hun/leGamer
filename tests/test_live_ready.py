"""Live stale-suffix handling uses fake drivers/clocks only."""
from dataclasses import replace
from types import SimpleNamespace
import copy,json
import numpy as np
import pytest
from legamer.runtime.chunk_runner import plan_phase
from legamer.runtime.async_pipeline import AsyncConfig
from legamer.runtime.instruction_slot import InstructionSlot
from legamer.core.action_v2 import ActionChunkV2,ActionStepV2,ActionStateV2,MotionSpec
from test_action_v2_execution import setup,chunk,cmds

def test_policy_leads_edges_and_horizon():
    p=ActionChunkV2('p',tuple(ActionStepV2(str(i),i*50,commands=cmds('F5',1) if i==0 else (0,)*112) for i in range(4)),4,capabilities=(True,)*112)
    assert AsyncConfig().plan_lead_ms==35 and AsyncConfig(timing_policy='live_suffix').plan_lead_ms==15
    assert plan_phase(p,0,30_000_000,timing_policy='live_suffix')==(1,50_000_000)
    with pytest.raises(ValueError,match='expired_action_edge'):plan_phase(p,0,30_000_000)
    with pytest.raises(ValueError,match='expired_horizon'):plan_phase(p,0,190_000_000,timing_policy='live_suffix')
    for lead in (0,50,True,1.5):
        with pytest.raises(ValueError):AsyncConfig(plan_lead_ms=lead)
    with pytest.raises(ValueError):AsyncConfig(timing_policy='invented')

def test_transient_late_preserves_previous_plan_and_hard_gates():
    for mode in ('strict','live_suffix'):
        c,b,t,d,m=setup();c.timing_policy=mode
        try:
            assert c.submit(chunk(m,ActionStepV2('future',0),start=100))
            queued=list(c.core._queue);t.ms=10
            assert not c.submit(chunk(m,ActionStepV2('late',0),name='late'))
            assert c.last_rejection=='late_chunk'
            assert c.stop_event.is_set()==(mode=='strict')
            if mode=='live_suffix':
                assert c.core._queue==queued
                bad=replace(chunk(m,ActionStepV2('bad',0),start=20),obs_id='wrong')
                assert not c.submit(bad) and c.stop_event.is_set() and c.reason=='stale_obs'
        finally:c.close()

def test_skip_legality_only_rejects_suffix_and_still_blocks_out_of_bounds():
    c,b,t,d,m=setup();c.timing_policy='live_suffix'
    try:
        c.core.held[0]=True;c.core.owned[0]=True
        bad=chunk(m,ActionStepV2('click',0,commands=(3,)+(0,)*111),start=50)
        assert not c.submit(bad,skipped_prefix=True)
        assert not c.stop_event.is_set() and c.last_rejection.startswith('click requires released')
        assert not c.submit(chunk(m,ActionStepV2('outside',0,dx=-256.),start=50),skipped_prefix=True)
        assert c.reason=='out_of_bounds' and c.stop_event.is_set()
    finally:c.close()

def test_wide_policy_loss_checkpoint_and_mismatch():
    import torch
    from test_align3 import make_policy,sample
    from legamer.adapters.hnets import UnifiedPlatonPolicy
    p0=make_policy();p=UnifiedPlatonPolicy(p0.lm,vision_cfg=p0.vision.cfg,motion=MotionSpec(axis_range=(768.,448.)),realtime_accel='off')
    assert p.action.cfg.anchor_layout=='multiscale13' and p.action.anchors.shape==(169,2)
    s=sample();s['motion']=MotionSpec(axis_range=(768.,448.));s['target_steps']=tuple(replace(x,dx=650.,dy=-400.) for x in s['target_steps'])
    loss=p.loss(s)['loss'];assert torch.isfinite(loss);loss.backward()
    assert p.action.residual_head.weight.grad is not None
    p.training_capabilities=(True,)*112;payload=p.checkpoint_payload()
    assert payload['metadata']['action_config']['motion_axis_range']==[768.,448.]
    assert payload['metadata']['action_config']['anchor_layout']=='multiscale13'
    p.load_policy_checkpoint(payload)
    bad=copy.deepcopy(payload);bad['metadata']['action_config']['anchor_layout']='uniform9'
    with pytest.raises(ValueError,match='mismatch'):p.load_policy_checkpoint(bad)
    with pytest.raises(ValueError,match='mismatch'):p0.load_policy_checkpoint(payload)
    p0.training_capabilities=(True,)*112;legacy=p0.checkpoint_payload()
    legacy['metadata']['action_config'].pop('motion_axis_range');legacy['metadata']['action_config'].pop('anchor_layout')
    p0.load_policy_checkpoint(legacy)

def test_masked_middle_row_retains_tbptt_gradient(monkeypatch):
    import torch
    import legamer.adapters.trainer as mod
    class Policy(torch.nn.Module):
        def __init__(self):
            super().__init__();self.w=torch.nn.Parameter(torch.tensor(2.));self.lm=torch.nn.Linear(1,1).requires_grad_(False);self.successful_updates=0
        def reset_memory(self,*a):self.h=torch.tensor(0.)
        def features(self,item):self.h=self.h+self.w*item['x']
        def detach_memory(self):self.h=self.h.detach()
    p=Policy();t=object.__new__(mod.MixedGameTrainer);t.policy=p;t.optimizer=torch.optim.SGD([p.w],lr=0.);t.use_cuda=False;t.scaler=None;t.grad_clip=100.;t.use_quality_weights=False;t.recon_weight=0.
    rows=[dict(x=1.,action_loss_mask=np.array([True])),dict(x=3.,action_loss_mask=np.array([False])),dict(x=0.,action_loss_mask=np.array([True]))]
    t._ordered_samples=lambda:([('g',s) for s in rows],0)
    def loss(policy,item,**kw):
        policy.features(item);v=policy.h
        return dict(loss=v,action_loss=v,recon_loss=v*0,weighted_policy_loss=v)
    monkeypatch.setattr(mod,'compute_joint_step_loss',loss)
    row=t.train_step()
    assert row['grad_norm']==pytest.approx(2.5) and p.w.grad is None
    t._ordered_samples=lambda:([('g',rows[1])],0)
    with pytest.raises(ValueError,match='no supervised'):t.train_step()

@pytest.mark.parametrize('case',['expired','late_chunk','click requires released channel: LMB','hard','stale_instruction','forecast_phase_missed'])
def test_actuator_drops_do_not_refresh_or_starve_deadman(monkeypatch,case):
    import queue,threading
    import legamer.runtime.async_pipeline as ap
    from legamer.core.codec import chunk_from_json_value, chunk_json_value
    from legamer.core.action_v2 import ActionStateV2
    now=[190_000_000 if case=='expired' else 30_000_000]
    monkeypatch.setattr(ap.time,'monotonic_ns',lambda:now[0])
    p=ActionChunkV2('p',tuple(ActionStepV2(str(i),i*50,commands=cmds('F5',1) if i==0 else (0,)*112) for i in range(4)),4,capabilities=(True,)*112)
    payload=json.dumps(dict(chunk=chunk_json_value(p),instruction_version=0,goal_text='',produced_ns=10_000_000,state_sampled_ns=0,state_valid=True,deployment_contract=None,observation_capture_ns=0,action_anchor_ns=0,frame_seq=1,target_version='runtime')).encode()
    wire_chunk = json.loads(payload)["chunk"]
    assert isinstance(wire_chunk, dict)
    assert chunk_from_json_value(wire_chunk) == p
    class Slot:
        def read(self,after=0):
            if after>=3:now[0]+=400_000_000  # Bound a broken no-tick implementation too.
            data=json.loads(payload);capture=max(0,now[0]-(190_000_000 if case=='expired' else 30_000_000))
            data.update(observation_capture_ns=capture,action_anchor_ns=capture,produced_ns=capture+10_000_000)
            if case == 'forecast_phase_missed':
                data['forecast_start_index'] = 0
            return after+1,json.dumps(data).encode()
        def write(self,data):pass
    class Backend:
        last_rejection=case if case!='hard' else 'out_of_bounds'
        last_rejection_transient=case!='hard'
        def state(self):return ActionStateV2()
        def submit_plan(self,*a,**kw):
            assert case != 'forecast_phase_missed'
            return False
        ticks=0
        def tick(self):self.ticks+=1;now[0]+=200_000_000;return True
        def stop(self,reason):self.reason=reason
    b=Backend();stop=threading.Event();ready=threading.Event();ready.set();events=queue.Queue()
    instruction=InstructionSlot()
    if case=='stale_instruction':
        instruction.inject('new',source='user',now_ns=now[0])
    snapshot=json.dumps(instruction.snapshot(now[0])).encode()
    slots=(None,Slot(),Slot(),SimpleNamespace(read=lambda:(1,snapshot)))
    if case=='hard':
        with pytest.raises(RuntimeError,match='rejected plan'):ap._actuator_loop(b,AsyncConfig(timing_policy='live_suffix'),slots,stop,ready,events,[0]*4)
        return
    ap._actuator_loop(b,AsyncConfig(timing_policy='live_suffix'),slots,stop,ready,events,[0]*4)
    assert stop.is_set() and b.reason=='deadman' and b.ticks==2
    kinds=[v['kind'] for v in list(events.queue)]
    assert ('expired_horizon_dropped' if case=='expired' else 'stale_instruction' if case=='stale_instruction' else 'plan_dropped') in kinds
    if case == 'forecast_phase_missed':
        drop = next(v for v in events.queue if v['kind'] == 'plan_dropped')
        assert (drop['reason'], drop['forecast_start_index'], drop['eligible_index']) == (case, 0, 1)

@pytest.mark.parametrize('v2', [False, True])
def test_post_tick_state_observation_is_shared_between_hud_and_model(v2):
    import queue
    import threading
    from dataclasses import replace
    from legamer.core.codec import ActionState
    from legamer.core.deployment import ActuatorSnapshot
    from legamer.runtime.async_pipeline import _actuator_loop

    stop=threading.Event()
    events=queue.Queue()
    state=ActionStateV2() if v2 else ActionState()
    confirmed=ActionStepV2('confirmed',0,dx=7,dy=-2) if v2 else None

    class Backend:
        reads=0
        def state(self):
            self.reads+=1
            return replace(state,last_executed=(float(self.reads),0.,0.))

        def confirmed_step(self,now_ns):
            return confirmed

        def tick(self):
            stop.set()

    class Slot:
        def read(self,after=0):
            return None

        def write(self,encoded):
            self.packets.append(ActuatorSnapshot.from_dict(json.loads(encoded)))

    backend=Backend()
    slot=Slot()
    slot.packets=[]
    snapshot=json.dumps(InstructionSlot().snapshot(0)).encode()
    slots=(None,Slot(),slot,SimpleNamespace(read=lambda:(1,snapshot)))
    _actuator_loop(backend,AsyncConfig(),slots,stop,threading.Event(),events,[0]*4)
    assert backend.reads==2  # Initial publication and one observation after the tick.
    initial,post_tick=slot.packets
    hud=events.get_nowait()
    assert hud['sampled_ns']==post_tick.sampled_ns>=initial.sampled_ns
    assert hud['held']==list(post_tick.state.held)
    assert hud['motion']==list(post_tick.state.last_executed[:2])==([7,-2] if v2 else [2.,0.])
    assert post_tick.committed_step==confirmed


@pytest.mark.parametrize('edge',[False,True])
def test_real_suffix_backend_only_drops_legality_when_edges_were_skipped(edge):
    from legamer.runtime.async_backends import SafeActuatorBackend
    c,b,t,d,m=setup();c.timing_policy='live_suffix'
    try:
        c.core.held[0]=True;c.core.owned[0]=True
        backend=object.__new__(SafeActuatorBackend);backend.controller=c
        p=chunk(m,ActionStepV2('skip',0,commands=cmds('F5',1) if edge else (0,)*112),ActionStepV2('illegal',50,commands=(3,)+(0,)*111))
        assert not backend.submit_plan(p,anchor_ms=0,start_index=1)
        assert backend.last_rejection_transient==edge
        assert c.stop_event.is_set()==(not edge)
    finally:c.close()

def test_child_configures_actual_safe_actuator_and_rejects_unconfigured_wrapper(monkeypatch):
    import queue,threading
    from types import SimpleNamespace
    import legamer.runtime.async_pipeline as ap
    from legamer.runtime.async_backends import SafeActuatorBackend
    from legamer.exec.controller import IntentBinding
    from test_step4 import Backend
    import legamer.capture.backend as cap
    monkeypatch.setattr(cap,'Win32Backend',Backend)
    checked=[]
    def loop(backend,*args):checked.append(backend.controller.timing_policy)
    monkeypatch.setattr(ap,'_actuator_loop',loop)
    spec=ap.BackendSpec(SafeActuatorBackend,dict(binding=vars(IntentBinding(123,42,Backend().state.geometry,'f0',10**12))))
    stop=threading.Event();ack=threading.Event();events=queue.Queue()
    ap._child('actuator',spec,AsyncConfig(timing_policy='live_suffix'),(),stop,threading.Event(),ack,events,[0]*4)
    assert checked==['live_suffix'] and ack.is_set() and not any(v['kind']=='error' for v in events.queue)
    class Wrapper:
        def stop(self,reason):pass
        def close(self):return True
    events=queue.Queue()
    ap._child('actuator',ap.BackendSpec(Wrapper),AsyncConfig(timing_policy='live_suffix'),(),threading.Event(),threading.Event(),threading.Event(),events,[0]*4)
    assert any('configure_timing' in v.get('message','') for v in events.queue)

def test_real_platon_middle_mask_keeps_gradient_burnin_and_tail_do_not(monkeypatch):
    import torch
    from test_align3 import make_policy,sample
    from legamer.adapters.trainer import MixedGameTrainer
    p=make_policy();t=object.__new__(MixedGameTrainer);t.policy=p;t.optimizer=torch.optim.SGD([v for v in p.parameters() if v.requires_grad],lr=0.);t.use_cuda=False;t.scaler=None;t.grad_clip=100.;t.use_quality_weights=False;t.recon_weight=0.
    rows=[]
    for i in range(5):
        s=sample();s['decision_ns']+=i*50_000_000;s['committed_step']=ActionStepV2('observed',0);s['action_loss_mask']=np.full(4,i in (1,3),dtype=bool);rows.append(('g',s))
    t._ordered_samples=lambda:(rows,1)
    original=p.features;visits=[];middle=[]
    def observe(s):
        result=original(s);visits.append(torch.is_grad_enabled())
        if s['decision_ns']==rows[2][1]['decision_ns']:
            from torch.utils._pytree import tree_leaves
            for value in tree_leaves(p._state_bundle):
                if torch.is_tensor(value) and value.requires_grad:value.retain_grad();middle.append(value)
        return result
    monkeypatch.setattr(p,'features',observe)
    t.train_step()
    assert visits==[False,True,True,True,False]
    assert any(value.grad is not None and value.grad.abs().sum()>0 for value in middle)
    assert p._state_bundle['central_memory'].grad_fn is None and not p._in_chunk


@pytest.mark.parametrize('case',['due','30ms','31ms','stop','focus','lease','goal_changed','deadman','stale_buttons','stale_cursor','stale_carry','stale_motion_idle'])
def test_same_instruction_replacement_services_only_due_legal_edges(monkeypatch,case):
    import queue
    import threading
    from legamer.core.codec import encode_chunk
    from legamer.runtime import async_pipeline as ap
    from legamer.runtime.async_backends import SafeActuatorBackend

    controller,window,clock,driver,motion=setup()
    controller.timing_policy='live_suffix'
    monkeypatch.setattr(ap.time,'monotonic_ns',clock.now_ns)
    stop=threading.Event()
    ready=threading.Event()
    ready.set()
    instruction=InstructionSlot()
    first=chunk(motion,ActionStepV2('skip',0),ActionStepV2('key-down',50,commands=cmds('F5',1)),name='first')
    second=chunk(motion,ActionStepV2('skip',0),ActionStepV2('key-up',50,commands=cmds('F5',2)),name='second')
    if case == 'stale_buttons':
        first = replace(first, steps=first.steps + (ActionStepV2('old-release', 100, commands=cmds('F5', 2)),), commit_prefix=3)
        second = replace(second, steps=(second.steps[0], ActionStepV2('new-tap', 50, commands=cmds('F5', 3))))
    motion_case = case in ('stale_cursor', 'stale_carry', 'stale_motion_idle')
    observed_motion = (*controller.cursor, *controller.carry)
    if motion_case:
        first_move = .3 if case == 'stale_carry' else 1.
        first = replace(first, steps=(first.steps[0], ActionStepV2('old-move', 50, dx=first_move),
                                      ActionStepV2('old-rest', 100, dx=2.)), commit_prefix=3)
        second = replace(second, steps=(second.steps[0], ActionStepV2('new-move', 50, dx=0. if case == 'stale_motion_idle' else .3)))
    gate_time={'30ms':80,'31ms':81,'deadman':400}.get(case, 56)
    class Mailbox:
        reads=0
        def read(self,_):
            self.reads+=1
            if self.reads==3:
                clock.ms=gate_time+50
                return None
            if self.reads>3:
                stop.set()
                return None
            clock.ms=20 if self.reads==1 else gate_time
            if self.reads==2:
                if case=='stop':controller.request_stop('priority_stop')
                if case=='focus':
                    window.state=replace(window.state,foreground=False)
                if case=='lease':controller.core.lease_until_ms=clock.ms
                if case=='goal_changed':instruction.inject('changed',source='user',now_ns=clock.now_ns())
            proposal,anchor=(first,0) if self.reads==1 else (second,gate_time)
            handoff = dict(chunk=encode_chunk(proposal),instruction_version=0,goal_text='',
                produced_ns=anchor*1_000_000,state_sampled_ns=anchor*1_000_000,state_valid=True,deployment_contract=None,
                observation_capture_ns=anchor*1_000_000,action_anchor_ns=anchor*1_000_000,frame_seq=self.reads,target_version='runtime')
            if (case == 'stale_buttons' or motion_case) and self.reads == 2:
                handoff.update(forecast_start_index=1, observed_buttons='0'*112, state_sampled_ns=20_000_000)
                if motion_case:
                    handoff['observed_motion'] = observed_motion
            return self.reads,json.dumps(handoff).encode()
    class Backend(SafeActuatorBackend):
        def __init__(self):
            self.controller=controller
        def state(self):
            return controller.core.snapshot(cursor_position_valid=True)
    events=queue.Queue()
    slots=(None,Mailbox(),SimpleNamespace(write=lambda payload:None),
           SimpleNamespace(read=lambda:(1,json.dumps(instruction.snapshot(clock.now_ns())).encode())))
    try:
        if case in ('31ms','stop','focus','lease'):
            with pytest.raises(RuntimeError,match='safety gate stopped'):
                ap._actuator_loop(Backend(),ap.AsyncConfig(timing_policy='live_suffix'),slots,stop,ready,events,[0]*4)
            assert controller.reason=={'31ms':'late_chunk','stop':'priority_stop','focus':'focus_lost','lease':'lease_expired'}[case]
        else:
            ap._actuator_loop(Backend(),ap.AsyncConfig(timing_policy='live_suffix'),slots,stop,ready,events,[0]*4)
        if case in ('due','30ms'):
            applied=[(row['proposal_id'],row['driver_calls'][0]['kind']) for row in controller.ledger.rows
                     if row['status']=='executed' and row['driver_calls']]
            assert len(applied)==2
            assert [kind for _,kind in applied]==['down','up']
            accepted=[row['proposal_id'] for row in controller.ledger.rows
                      if row['status']=='accepted' and row['accepted']]
            assert len(accepted)==2 and applied[0][0]==accepted[0]
        elif case == 'stale_buttons':
            assert not controller.stop_event.is_set()
            applied = [(row['proposal_id'], row['driver_calls'][0]['kind']) for row in controller.ledger.rows
                       if row['status'] == 'executed' and row['driver_calls']]
            assert applied == [('first:50', 'down'), ('first:50', 'up')]
            drops = [event for event in events.queue if event['kind'] == 'plan_dropped']
            assert [event['reason'] for event in drops] == ['stale_button_state']
            assert len([event for event in events.queue if event['kind'] == 'replace']) == 1
            assert controller.last_rejection_transient
        elif motion_case:
            assert not controller.stop_event.is_set()
            drops = [event for event in events.queue if event['kind'] == 'plan_dropped']
            if case == 'stale_motion_idle':
                assert [r['x'] for r in driver.calls] == [81]
                assert not drops
            else:
                assert [r['x'] for r in driver.calls] == ([82] if case == 'stale_carry' else [81, 83])
                assert [event['reason'] for event in drops] == ['stale_motion_state']
                assert controller.last_rejection_transient and controller.active_id == 'first:50'
        else:
            assert not driver.calls
        assert not driver.owned
    finally:controller.close()
