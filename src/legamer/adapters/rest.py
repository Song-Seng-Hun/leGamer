"""Bounded collect -> offline score -> quality BC update. No resource on import."""
from pathlib import Path
import json,gc,os
import numpy as np


def _release_cuda():
    import torch
    gc.collect()
    if torch.cuda.is_initialized():torch.cuda.empty_cache()


class OfflineGradePhase:
    """Owns its offline judge only inside score. Factory must not preload a GPU model."""
    def __init__(self,rules,*,embedder_factory=None,roi_detector=None,sample_stride=5,ffmpeg=None):
        self.rules=tuple(rules);self.factory=embedder_factory;self.roi_detector=roi_detector;self.stride=sample_stride;self.ffmpeg=ffmpeg;self.embedder=None
        if (embedder_factory is None)==(roi_detector is None):raise ValueError('exactly one score backend required')
    def __call__(self,root):
        from .auto_grader import grade_dataset_offline
        try:
            if self.factory is not None:self.embedder=self.factory()
            return grade_dataset_offline(root,self.rules,embedder=self.embedder,roi_detector=self.roi_detector,sample_stride=self.stride,ffmpeg=self.ffmpeg)
        finally:self.close()
    def close(self):
        if self.embedder is not None:
            try:self.embedder.close()
            finally:self.embedder=None


def run_rest_round(policy,*,round_dir,rollout_fn,grade_fn,train_steps=8,trainer_kwargs=None):
    """Callbacks are synchronous owners: collect must close its game/executor, and
    score must construct its judge inside the callback and release it before return.
    OfflineGradePhase enforces that for the built-in route. Hidden external callback
    GPU references cannot be audited here; never capture a preloaded judge in them.
    """
    if type(train_steps) is not int or train_steps<1:raise ValueError('positive bounded training steps required')
    root=Path(round_dir)
    if root.exists() and any(root.iterdir()):raise ValueError('ReST requires a fresh empty round directory')
    root.mkdir(parents=True,exist_ok=True);episodes=root/'episodes';kwargs=dict(trainer_kwargs or {});base_roots=dict(kwargs.pop('base_roots',{}))
    if 'round' in base_roots or kwargs.get('use_quality_weights',True) is not True:raise ValueError('round root reserved and quality weighting mandatory')
    kwargs['use_quality_weights']=True;device=next(policy.parameters()).device;phase='collect'
    def save(value):
        temp=root/'round_summary.tmp'
        with temp.open('w',encoding='utf8') as f:json.dump(value,f,ensure_ascii=False,allow_nan=False,indent=2);f.flush();os.fsync(f.fileno())
        os.replace(temp,root/'round_summary.json')
    try:
        try:
            import torch
            policy.eval()
            with torch.no_grad():collected=rollout_fn(policy,episodes)
        finally:
            policy.zero_grad(set_to_none=True);policy.reset_memory('discontinuity');policy.to('cpu');_release_cuda()
        phase='score'
        try:scored=grade_fn(episodes)
        finally:
            close=getattr(grade_fn,'close',None)
            if close is not None:close()
            _release_cuda()
        phase='update';policy.to(device)
        from .trainer import MixedGameTrainer, _quality_reference_weights
        trainer=MixedGameTrainer(policy,{'round':episodes,**base_roots},**kwargs)
        weights = [float(weight) for game in trainer.mixed.game_names
                   for _, batch in _quality_reference_weights(
                       trainer.datasets[game], trainer.mixed.games[game], trainer.quality_weights[game],
                   ) for weight in batch]
        if not weights or min(weights)<=0:raise RuntimeError('nonpositive quality tick reached update')
        history=trainer.train_steps(train_steps)
        if not all(np.isfinite(row['loss']) for row in history):raise RuntimeError('nonfinite ReST update')
        checkpoint=trainer.save_checkpoint(root/'updated_policy.pt')
        result=dict(status='complete',phase='update',collected=collected,scored=scored,train_steps=train_steps,mean_loss=float(np.mean([r['loss'] for r in history])),quality_weight_min=min(weights),quality_weight_max=max(weights),sampled_quality_weights=[r['quality_weight'] for r in history],checkpoint=str(checkpoint),base_roots={k:str(v) for k,v in base_roots.items()},round_dir=str(root))
        save(result);return result
    except Exception as error:
        save(dict(status='failed',phase=phase,error=type(error).__name__+': '+str(error)));raise


def synthetic_demo_components():
    """One own-HiT policy plus scripted collector and visible-indicator ROI judge."""
    import torch
    from dataclasses import replace
    from .hnets import HNetBCPolicy,HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec
    from ..envs.synthetic_ui import SYNTHETIC_CAPABILITIES, SyntheticUIEnv
    from ..runtime.teacher_adapter import SyntheticUITeacherAdapter,rollout_teacher_to_dataset
    from ..runtime.roi_detector import RoiBox,RoiTemplate,RoiStateDetector,extract_roi_patch
    from .auto_grader import GradeRule
    torch.set_num_threads(1);torch.manual_seed(71)
    cfg=HierarchicalHNetConfig(stages=(StageSpec(dim=32,enc_layers=1,dec_layers=1,target_ratio=.5,head_dim=16,gdn_chunk_size=8,gate_rank=16,skip_dropout=0.),),center=CenterSpec(dim=64,pattern='GA',head_dim=16,kv_ratio=2,n_sinks=2,gdn_chunk_size=8,gate_rank=16,lattice_dim=16),n_depth_regs=2,attnres_dyn_rank=8)
    policy=HNetBCPolicy(HierarchicalHNetLM(cfg),max_center_tokens=32)
    policy.training_capabilities=SYNTHETIC_CAPABILITIES
    class DemoUI(SyntheticUIEnv):
        def observe(self):
            obs=super().observe();image=obs.image.copy();image[:,:16,:16]=np.array([0,0,0] if self._done else [255,255,255],np.uint8)[:,None,None]
            return replace(obs,image=image)
    adapter=SyntheticUITeacherAdapter()
    def collect(policy,root):
        return rollout_teacher_to_dataset(DemoUI,lambda obs,space:next(a.id for a in space.actions if a.name.startswith('click_') and a.name[6:] in obs.goal_text.lower()),adapter,root,episodes=2,min_return=1.,seed=11)
    box=RoiBox(0,0,16/256,16/256);red=np.zeros((3,256,256),np.uint8);red[:,:16,:16]=255;green=red.copy();green[:,:16,:16]=np.array([0,0,0],np.uint8)[:,None,None]
    templates=[RoiTemplate('pending',box,extract_roi_patch(red,box),threshold=.99),RoiTemplate('done',box,extract_roi_patch(green,box),threshold=.99)]
    rules=[GradeRule('pending',reward=-2.,window_ms=100,cooldown_ms=2000),GradeRule('done',reward=1.,outcome='win',cooldown_ms=2000)]
    grader=OfflineGradePhase(rules,roi_detector=RoiStateDetector(templates,min_consecutive=1),sample_stride=1)
    return policy,collect,grader


def run_synthetic_demo(round_dir,*,train_steps=2):
    """Engineered white=pending/black=done pixels test wiring, not learned skill."""
    policy,collect,grader=synthetic_demo_components()
    return run_rest_round(policy,round_dir=round_dir,rollout_fn=collect,grade_fn=grader,train_steps=train_steps,trainer_kwargs=dict(keep_idle_ratio=1.,drop_prob=0.))
