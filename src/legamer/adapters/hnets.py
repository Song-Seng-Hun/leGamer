"""Explicit opt-in H-nets policy. No fallback model or implicit source checkout."""
import os
import sys
from pathlib import Path
from dataclasses import replace
import torch
from torch import nn

_source=os.environ.get('LEGAMER_HNETS_SOURCE')
if _source:
    root=Path(_source).resolve()
    if not (root/'hnets'/'model.py').is_file(): raise ImportError('LEGAMER_HNETS_SOURCE is not an H-nets source root')
    sys.path.insert(0,str(root))
try:
    from hnets.model import HierarchicalHNetConfig,HierarchicalHNetLM,StageSpec,CenterSpec
    from hnets.vision_hit import VisionHiTConfig,VisionHiTEncoder,CentralPrefixAdapter
    from hnets.action_hnet import ActionHNet,ActionHNetConfig
    from hnets.action_codec import ActionState as HActionState
    from hnets.multimodal_session import MultimodalSession,PlatonSlotFusion
except ImportError as exc:
    raise ImportError('H-nets adapter requires torch and an installed H-nets package or LEGAMER_HNETS_SOURCE') from exc


class HNetBCPolicy(nn.Module):
    """B=1 four-frame window policy; reset tape each decision in train and eval.

    Frozen text LM stays FP32/eval. Caller uses CUDA FP16 autocast. Synthetic UI
    exposes LMB only; profile conversion is an explicit old-H-nets boundary.
    """
    def __init__(self,lm,*,horizon=4,vision_cfg=None):
        super().__init__()
        self.lm=lm.requires_grad_(False).eval()
        d=lm.cfg.center.dim
        self.vision=VisionHiTEncoder(vision_cfg or VisionHiTConfig(patch_size=32,d_lv1=64,d_lv2=96,d_lv3=d,
            heads_lv1=4,heads_lv2=4,heads_lv3=16,num_slots=2,window_size=2,ffn_mult=2.))
        self.vision_adapter=CentralPrefixAdapter(d)
        self.action=ActionHNet(ActionHNetConfig(d_center=d,hidden_dim=64,horizon=horizon))
        self.fusion=PlatonSlotFusion(d)
        self.session=MultimodalSession(self.lm,vision_adapter=self.vision_adapter,action_model=self.action,
                                      platon_fusion=self.fusion,max_center_tokens=256)

    @classmethod
    def from_checkpoint(cls,path,*,device='cuda',horizon=4,vision_cfg=None):
        checkpoint=torch.load(path,map_location='cpu',mmap=True,weights_only=False)
        saved=dict(checkpoint['config'])
        saved['stages']=tuple(StageSpec(**s) for s in saved['stages']); saved['center']=CenterSpec(**saved['center'])
        lm=HierarchicalHNetLM(HierarchicalHNetConfig(**saved))
        lm.load_state_dict(checkpoint['model'],strict=True)
        model=cls(lm,horizon=horizon,vision_cfg=vision_cfg).to(device)  # No half conversion: lattice weights must stay FP32.
        model.source_step=checkpoint['step']
        return model

    def train(self,mode=True):
        super().train(mode); self.lm.eval()
        return self

    def _state(self,state):
        if state.profile!='ui_client_px': raise ValueError('pilot supports the UI pixel profile only')
        values=dict(vars(state)); values['profile']=self.action.cfg.profiles[0]
        return HActionState(**values)

    def features(self,sample):
        device=next(self.parameters()).device
        self.session.reset()
        state=self._state(sample['state'])
        ids=torch.tensor([list(sample['goal_text'].encode('utf-8'))],device=device,dtype=torch.long)
        with torch.no_grad():
            self.session.consume_text(ids,self.session.stamp(0,source='goal'))
        images=torch.tensor(sample['images'],device=device,dtype=torch.float32)/255.
        packet=self.vision(images)
        tokens=self.vision_adapter.project_vision(packet)
        valid=torch.tensor([fid is not None for fid in sample['frame_ids']],device=device,dtype=torch.bool)
        # Repeated old frames are real observed history; only absent frames use PAD.
        padding=self.fusion.modal_pad['vision'].view(1,1,-1).to(tokens.dtype)
        tokens=torch.where(valid[:,None,None],tokens,padding).reshape(1,-1,tokens.size(-1))
        action_token=self.action.central_adapter.project(self.action.state_encoder([state]))
        self.session.consume_aligned_slot({'vision':tokens,'action':action_token},self.session.stamp(1,source='window'),idle_modalities=('audio',))
        self.session.consume_action(state,self.session.stamp(2,source='snapshot'))
        return self.session.action_readout(),state

    def loss(self,sample):
        hidden,state=self.features(sample)
        device=hidden.device
        steps=sample['target_steps']
        targets=dict(dx=torch.tensor([[s.dx for s in steps]],device=device),dy=torch.tensor([[s.dy for s in steps]],device=device),
            channels=torch.tensor([[s.commands for s in steps]],device=device),wheel=torch.tensor([[s.wheel_y for s in steps]],device=device),
            text=torch.tensor([[int(s.text is not None) for s in steps]],device=device))
        mask=torch.tensor(sample['action_loss_mask'][None],device=device,dtype=torch.bool)
        return self.action.compute_action_losses(hidden,[state],targets,valid_steps=mask)

    @torch.no_grad()
    def predict(self,sample):
        hidden,state=self.features(sample)
        return self.action.generate_action_chunk(hidden,[state],commit_prefix=1)['chunks'][0].steps[0]

    def learned_state_dict(self):
        return {k:v.detach().cpu() for k,v in self.state_dict().items() if not k.startswith('lm.')}
