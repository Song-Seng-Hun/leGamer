"""Opt-in pen wire and native/stub executor boundaries. No Torch/Qt import."""
from dataclasses import dataclass,field,fields,asdict,replace
import json
from .core.action_devices import PenValues,NO_PEN,PEN_ENABLED,bits,ReleaseReceipt,SPECS,GamepadValues,VRValues,DeviceArtifact,ActionPair
from .core.action_v2 import ActionChunkV2

@dataclass(frozen=True)
class PenActionChunk(ActionChunkV2):
    _schema='kbm-pen-v1'
    schema:str='kbm-pen-v1'
    pen_steps:tuple=()
    pen_capabilities:tuple=NO_PEN
    def __post_init__(self):
        # Validate the unchanged112 base carrier before the typed sidecar.
        base={f.name:getattr(self,f.name) for f in fields(ActionChunkV2)};base['schema']='action-v2'
        ActionChunkV2(**base)
        bits(self.pen_capabilities,8)
        if self.schema!='kbm-pen-v1' or len(self.pen_steps)!=len(self.steps) or any(type(x) is not PenValues for x in self.pen_steps):raise ValueError('one typed pen8 record per microstep required')
    def kbm_chunk(self):
        values={f.name:getattr(self,f.name) for f in fields(ActionChunkV2)};values['schema']='action-v2'
        return ActionChunkV2(**values)

def encode_pen_chunk(value):
    return json.dumps(dict(format='kbm-pen-v1',kbm=asdict(value.kbm_chunk()),pen=[p.to_dict() for p in value.pen_steps],pen_capabilities=value.pen_capabilities),allow_nan=False,separators=(',',':'))

def decode_pen_chunk(payload):
    from .core.action_v2 import decode_v2_chunk
    value=json.loads(payload)
    if not isinstance(value,dict) or set(value)!={'format','kbm','pen','pen_capabilities'} or value['format']!='kbm-pen-v1':raise ValueError('complete kbmpen envelope required')
    base=decode_v2_chunk(json.dumps(value['kbm']))
    return PenActionChunk(**dict(vars(base),schema='kbm-pen-v1',pen_steps=tuple(PenValues.from_dict(p) for p in value['pen']),pen_capabilities=tuple(value['pen_capabilities'])))

class DesktopExecutor:
    schema_id='kbm_pen-v1'
    def __init__(self,controller):
        if not controller.is_v2:raise ValueError('desktop adapter requires112ch controller')
        self.controller=controller;self.capabilities=tuple(controller.core.allowed)+NO_PEN
        self.live=controller.driver.kind=='win32'
    def is_quiescent(self):return not self.controller.driver.owned and not self.controller.core._queue
    def execute(self,command):
        if isinstance(command,PenActionChunk):
            if any(command.pen_capabilities):raise PermissionError('PT_PEN injection is not implemented; SendInput is KBM only')
            command=command.kbm_chunk()
        if type(command) is not ActionChunkV2:raise ValueError('typed desktop action required')
        return self.controller.submit(command)
    def release_all(self):
        ok=self.controller.complete_plan('device_handover')
        return ReleaseReceipt(ok,tuple(self.controller.pending_cleanup))

class NonLiveExecutor:
    """Schema-only gamepad/VR boundary; never silently emits a fake native action."""
    live=False
    def __init__(self,device):
        if device not in ('gamepad','vr_6dof'):raise ValueError('known non-live device required')
        spec=SPECS[device];self.device=device;self.schema_id=spec.schema_id;self.capabilities=(True,)*len(spec.names)
        self.neutral=GamepadValues() if device=='gamepad' else VRValues();self.last=None
    def is_quiescent(self):return self.last is None or self.last==self.neutral
    def execute(self,command):raise PermissionError('non-live '+self.device+' driver; native execution unavailable')
    def release_all(self):
        self.last=self.neutral
        return ReleaseReceipt(True)

class NonLiveActionAdapter:
    central_dim=1024
    def __init__(self,device):
        if device not in ('gamepad','vr_6dof'):raise ValueError('known stub adapter required')
        self.schema_id=SPECS[device].schema_id;self.state=None
    def reset(self):self.state=None
    def decode(self,*args,**kwargs):raise NotImplementedError('device-specific outer Action H-Net not trained/implemented')

def stub_pair(device):
    spec=SPECS[device]
    artifact=DeviceArtifact(device,spec.schema_id,spec.schema_hash,(True,)*len(spec.names))
    return ActionPair(NonLiveActionAdapter(device),NonLiveExecutor(device),artifact)


def desktop_pair(policy,controller):
    """Pair the actual action outer with a host-bound controller; central is untouched.

    Use coordinator-owned decode/dispatch calls, not concurrent direct policy
    inference. This is a single-owner session API, not a cross-process IPC swap.
    """
    from hnets.action_pen import OuterActionSession
    if getattr(policy,'architecture',None)!='unified_platon':raise ValueError('desktop pair requires unified_platon')
    def reset_outer(state):
        if policy._state_bundle is not None:
            policy._state_bundle=dict(policy._state_bundle,action=state,action_remaining=0,chunk_offset=-1,chunk_id=-1)
    adapter=OuterActionSession(policy.action,reset_callback=reset_outer)
    trained=policy.training_capabilities or tuple(controller.core.allowed)
    caps=tuple(a and b for a,b in zip(trained,controller.core.allowed))+(PEN_ENABLED if policy.pen_enabled else NO_PEN)
    spec=SPECS['desktop']
    artifact=DeviceArtifact('desktop',spec.schema_id,spec.schema_hash,caps,trained=bool(policy.artifact_verified and not policy.pen_enabled))
    return ActionPair(adapter,DesktopExecutor(controller),artifact)
