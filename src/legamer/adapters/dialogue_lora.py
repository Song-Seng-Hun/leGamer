"""Head-only dialogue adaptation over the native shared multimodal text stream.

Torch is imported only when a neural class/function is used. Base LM parameters
stay frozen; the default head-only target does not change center cache shapes.
"""
import math
from ..dataset.dialogue import END_TURN


def __getattr__(name):
    if name in globals():return globals()[name]
    if name not in ('LoRALinear','SpeakGateHead'):raise AttributeError(name)
    import torch
    from torch import nn
    class LoRALinear(nn.Module):
        def __init__(self,base,rank=4,alpha=8.):
            super().__init__()
            if not isinstance(base,nn.Linear) or type(rank) is not int or rank<1 or not math.isfinite(alpha) or alpha<=0:raise ValueError('Linear base, positive rank/alpha required')
            self.base=base.requires_grad_(False);self.rank=rank;self.alpha=float(alpha)
            self.lora_A=nn.Parameter(base.weight.new_empty(rank,base.in_features))
            self.lora_B=nn.Parameter(base.weight.new_zeros(base.out_features,rank))
            nn.init.kaiming_uniform_(self.lora_A,a=math.sqrt(5))
        @property
        def weight(self):return self.base.weight
        @property
        def bias(self):return self.base.bias
        @property
        def in_features(self):return self.base.in_features
        @property
        def out_features(self):return self.base.out_features
        def forward(self,x):return self.base(x)+(x@self.lora_A.T)@self.lora_B.T*(self.alpha/self.rank)
    class SpeakGateHead(nn.Module):
        def __init__(self,d_center):
            super().__init__();self.proj=nn.Linear(d_center,1)
        def forward(self,hidden):return self.proj(hidden).squeeze(-1)
    globals().update(LoRALinear=LoRALinear,SpeakGateHead=SpeakGateHead)
    return globals()[name]


def freeze_lm_base_keep_lora(policy):
    policy.lm.requires_grad_(False).eval()
    for module in policy.lm.modules():
        if isinstance(module,__getattr__('LoRALinear')):
            module.lora_A.requires_grad_(True);module.lora_B.requires_grad_(True)


def attach_dialogue_lora(policy,*,rank=4,alpha=8.,target_names=('lm_head',)):
    from torch import nn
    cls=__getattr__('LoRALinear');targets=tuple(target_names)
    if not targets or len(set(targets))!=len(targets):raise ValueError('unique LoRA targets required')
    # Validate all targets before changing any module.
    modules=[policy.lm.get_submodule(name) for name in targets]
    for module in modules:
        if not isinstance(module,(nn.Linear,cls)):raise ValueError('LoRA target must be Linear')
        if isinstance(module,cls) and (module.rank!=rank or module.alpha!=alpha):raise ValueError('existing LoRA configuration differs')
    for name,module in zip(targets,modules):
        if not isinstance(module,cls):
            parent,_,leaf=name.rpartition('.');setattr(policy.lm.get_submodule(parent) if parent else policy.lm,leaf,cls(module,rank,alpha))
    freeze_lm_base_keep_lora(policy)
    return targets


def extract_lora_state_dict(policy):
    return {name:value.detach().cpu().clone() for name,value in policy.lm.named_parameters() if name.endswith(('.lora_A','.lora_B'))}


def load_lora_state_dict(policy,state):
    import torch
    current={name:value for name,value in policy.lm.named_parameters() if name.endswith(('.lora_A','.lora_B'))}
    if set(current)!=set(state) or any(not torch.is_tensor(state[k]) or current[k].shape!=state[k].shape or not torch.isfinite(state[k]).all() for k in current):raise ValueError('LoRA keys/shapes/values mismatch')
    with torch.no_grad():
        for key,value in current.items():value.copy_(state[key])
    freeze_lm_base_keep_lora(policy)


def _consume_bytes(policy,ids,at_ms=0):
    """Respect the native single-event center budget even for long chat input."""
    import torch
    session=policy.session;outputs=[]
    for chunk in ids.split(session.max_center_tokens,dim=1):
        stamp=session.stamp(max(int(at_ms),session.last_available_at_ms),source='host')
        outputs.append(session.consume_text(chunk,stamp)['logits'])
    return torch.cat(outputs,dim=1)


def compute_text_ar_loss(policy,input_ids,target_ids,*,mask=None,at_ms=0):
    import torch
    from torch.nn import functional as F
    device=next(policy.lm.parameters()).device
    ids=torch.as_tensor(input_ids,device=device,dtype=torch.long);targets=torch.as_tensor(target_ids,device=device,dtype=torch.long)
    if ids.ndim==1:ids=ids[None]
    if targets.ndim==1:targets=targets[None]
    if ids.ndim!=2 or ids.shape[0]!=1 or ids.shape!=targets.shape or ids.shape[1]==0 or ((ids<0)|(ids>257)).any() or ((targets!=-100)&((targets<0)|(targets>255))).any():raise ValueError('aligned nonempty single-stream byte input/targets required')
    if mask is not None:
        keep=torch.as_tensor(mask,device=device,dtype=torch.bool).reshape(targets.shape);targets=targets.masked_fill(~keep,-100)
    logits=_consume_bytes(policy,ids,at_ms)
    valid=targets!=-100
    return F.cross_entropy(logits[valid].float(),targets[valid]) if valid.any() else logits.sum()*0.


def generate_reply_text(policy,prompt_text,*,max_new_bytes=64,temperature=0.):
    import torch
    if not isinstance(prompt_text,str) or type(max_new_bytes) is not int or not 0<=max_new_bytes<=4096 or not math.isfinite(temperature) or temperature<0:raise ValueError('text prompt, bounded byte budget and nonnegative temperature required')
    if not max_new_bytes:return ''
    device=next(policy.lm.parameters()).device;session=policy.session
    prompt=prompt_text.encode('utf8')[-2048:].decode('utf8',errors='ignore').encode('utf8') or b'[ASSISTANT] '
    def consume(ids):
        return _consume_bytes(policy,torch.tensor([list(ids)],device=device,dtype=torch.long))[0,-1,:256].float()
    data=bytearray()
    with torch.no_grad():
        logits=consume(prompt)
        for _ in range(max_new_bytes):
            token=int(logits.argmax()) if temperature==0 else int(torch.multinomial((logits/temperature).softmax(-1),1))
            data.append(token);logits=consume([token])
            if data.endswith(END_TURN.encode()):del data[-len(END_TURN):];break
    # Replacement characters can expand malformed bytes; bound the returned UTF-8 too.
    return data.decode('utf8',errors='replace').encode('utf8')[:max_new_bytes].decode('utf8',errors='ignore')


def predict_with_dialogue(policy,sample,*,speak_gate,speak_threshold=.5,force_reply=False,max_new_bytes=64):
    import torch
    if not 0<=speak_threshold<=1:raise ValueError('speak_threshold must be in [0,1]')
    with torch.no_grad():
        hidden,state=policy.features(sample)
        action=policy.action.generate_action_chunk(hidden,[state],commit_prefix=1,first_step_only=policy.session.accel_active)['chunks'][0].steps[0]
        prob=float(speak_gate(hidden).sigmoid().mean())
        reply=generate_reply_text(policy,f'[USER] {sample.get("goal_text","")}{END_TURN}[ASSISTANT] ',max_new_bytes=max_new_bytes) if force_reply or prob>=speak_threshold else ''
    return action,reply,prob
