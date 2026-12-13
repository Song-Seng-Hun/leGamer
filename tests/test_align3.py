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

def test_native_geometry_checkpoint_roundtrip_and_cadence_forgery_refusal():
    import torch
    c=DeploymentContract(frame_size=(448,768),spatial_recipe='aspect-letterbox-448x768-v1')
    p=make_policy((448,768),c).eval();p.training_capabilities=c.capability_limits;p.successful_updates=1
    payload=p.checkpoint_payload();q=make_policy((448,768),c).eval();q.load_policy_checkpoint(payload)
    assert q.artifact_verified and q.core.with_audio is False and q.core.central_every_n_ticks==2
    s=sample((448,768),c)
    with torch.no_grad():
        a=p.predict_chunk(s);b=q.predict_chunk(s);assert a==b and len(a.steps)==4
    bad=copy.deepcopy(payload);bad['metadata']['central_every_n_ticks']=4
    with pytest.raises(ValueError,match='mismatch'):q.load_policy_checkpoint(bad)
    bad=copy.deepcopy(payload);bad['metadata']['recipe_hash']='0'*64
    with pytest.raises(ValueError,match='mismatch'):q.load_policy_checkpoint(bad)
    with pytest.raises(ValueError):p.predict_chunk(dict(s,goal_text='[USER] no',goal_source='self'))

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


def test_ordered_real_training_burnin_detach_and_temporal_replay(tmp_path):
    import torch
    from legamer.capture.session import CaptureSession
    from legamer.capture.input_observer import BufferedInputObserver
    from legamer.adapters.trainer import MixedGameTrainer
    from legamer.core.frame_stack import RecentFrameStack
    from test_step3 import FakeClock,FakeBackend
    root=tmp_path/'game'
    for ep in range(2):
        clock=FakeClock();backend=FakeBackend(clock)
        observer=BufferedInputObserver(123,backend,clock,state_reader=lambda:([False]*112,[True]*112),action_format='action-v2')
        with CaptureSession(root,123,backend=backend,clock=clock,observer=observer,action_format='action-v2',motion=MotionSpec(),goal_text='[SYS2] go') as session:
            origin=clock.t;session.poll()
            for at in (60,110,160,210,260,310):
                clock.t=origin+at*1_000_000;observer.emit('move',value=(1.,0.));session.poll()
    p=make_policy();trainer=MixedGameTrainer(p,dict(game=root),chunk_steps=2,burn_in=1,drop_prob=.5,recon_weight=0.,frame_stack=4,training_capabilities=(True,)*112,keep_idle_ratio=1.)
    assert trainer.datasets['game'].cache.budget == 128 * 1024 * 1024
    options = dict(training_capabilities=(True,) * 112, keep_idle_ratio=1.)
    short = MixedGameTrainer(p, dict(game=root), **options)
    assert all(ep['replay'].indexed_video for ep in short.datasets['game'].episodes.values())
    assert short.datasets['game'].cache.budget == 32 * 1024 * 1024
    assert not hasattr(short.mixed.games['game'][0], 'action')
    random = MixedGameTrainer(p, dict(game=root), stateful=False, **options)
    assert random.datasets['game'].cache.budget == 128 * 1024 * 1024
    explicit = MixedGameTrainer(p, dict(game=root), cache_bytes=16 * 1024 * 1024, **options)
    assert explicit.datasets['game'].cache.budget == 16 * 1024 * 1024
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
    clips = ds.load_chunk([0, 0, 1])
    assert np.shares_memory(clips[0]['images'], clips[1]['images'])
    for clip, index in zip(clips, (0, 0, 1)):
        reference = ds[index]
        np.testing.assert_array_equal(clip['images'], reference['images'])
        np.testing.assert_array_equal(clip['action_loss_mask'], reference['action_loss_mask'])
        assert clip['frame_ids'] == reference['frame_ids']
    assert not np.shares_memory(clips[0]['images'], ds[0]['images'])
    ring=RecentFrameStack(frame_size=p.frame_size);j=0
    for i,(which,tick) in enumerate(ds.index):
        if which!=eid:continue
        s=ds[i];records=episode['frame_records']
        while j<len(records) and records[j].available_ns<=s['decision_ns']:
            r=records[j];ring.push(ds.frame_image(eid,r.frame_id),capture_ns=r.capture_ns,available_ns=r.available_ns,frame_seq=r.frame_seq,frame_id=r.frame_id,target_version=r.target_version);j+=1
        live=ring.snapshot(s['decision_ns'])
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


def test_real_backend_checkpoint_loader_fake_live_and_protection_failure(tmp_path,monkeypatch):
    from dataclasses import asdict
    import torch
    from legamer.runtime.async_backends import HNetPolicyBackend
    c=DeploymentContract(frame_size=(448,768),spatial_recipe='aspect-letterbox-448x768-v1')
    p=make_policy((448,768),c).eval();p.training_capabilities=c.capability_limits;p.successful_updates=1
    lm_path=tmp_path/'base.pt';artifact=tmp_path/'policy.pt'
    torch.save(dict(model=p.lm.state_dict(),config=asdict(p.lm.cfg),step=5),lm_path)
    torch.save(p.checkpoint_payload(),artifact)
    backend=HNetPolicyBackend(lm_path,device='cpu',architecture='unified_platon',action_format='action-v2',vision_config=p.vision.cfg.to_dict(),policy_checkpoint=artifact,deployment_contract=c.to_dict())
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
