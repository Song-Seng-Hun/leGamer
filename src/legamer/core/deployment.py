"""Versioned v2 deployment recipe. No Torch, native APIs or authority inference."""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
from dataclasses import dataclass,field,fields,asdict
from .action import MotionSpec,motion_config_dict,motion_config_kwargs,state_from_dict
from .action_registry import PHYSICAL_CHANNELS,CHANNEL_TABLE_ID,CHANNEL_TABLE_HASH
from .codec import SCAN_CODES
from .native_channels import PHYSICAL_CAPABILITIES
from .schema import ns
from .vision_geometry import CANVAS_HW,LEGACY_SQUARE_HW,RECIPE

NATIVE_UI_CAPABILITIES=PHYSICAL_CAPABILITIES
LEGACY_SPATIAL_RECIPE='full-target-bilinear-square-v1'
SOURCE_TAG = {'self': '[SELF]', 'sys2': '[SYS2]', 'user': '[USER]'}

@dataclass(frozen=True)
class DeploymentContract:
    version:str='legamer-deployment-v1'
    action_format:str=ACTION_WIRE_FORMAT
    action_profile:str='ui_client_px'
    motion:MotionSpec=field(default_factory=MotionSpec)
    channel_table_id:str=CHANNEL_TABLE_ID
    channel_table_hash:str=CHANNEL_TABLE_HASH
    capability_limits:tuple=NATIVE_UI_CAPABILITIES
    capture_target:str='window_client'
    view_transform:str='window-client-full-v1'
    frame_size:tuple|None=None
    spatial_recipe:str|None=None
    recording_encoding:str='h264_yuv420p'
    recording_crf:int=20
    live_encoding:str='rgb_uint8'
    goal_recipe:str='source-tags-v1'
    def __post_init__(self):
        if self.frame_size is None:
            size = LEGACY_SQUARE_HW if self.spatial_recipe == LEGACY_SPATIAL_RECIPE else CANVAS_HW
            object.__setattr__(self, 'frame_size', size)
        if self.spatial_recipe is None:
            recipe = LEGACY_SPATIAL_RECIPE if self.frame_size == LEGACY_SQUARE_HW else RECIPE
            object.__setattr__(self, 'spatial_recipe', recipe)
        if self.version!='legamer-deployment-v1' or self.action_format!=ACTION_WIRE_FORMAT or not isinstance(self.motion,MotionSpec) or self.motion.profile!=self.action_profile:raise ValueError('deployment format/profile/MotionSpec mismatch')
        if (self.channel_table_id,self.channel_table_hash)!=(CHANNEL_TABLE_ID,CHANNEL_TABLE_HASH):raise ValueError('deployment registry mismatch')
        if not isinstance(self.capability_limits,tuple) or len(self.capability_limits)!=112 or any(type(x) is not bool for x in self.capability_limits):raise ValueError('deployment capability limits require112 booleans')
        views={'window_client':'window-client-full-v1','monitor':'monitor-full-v1'}
        if self.capture_target not in views or self.view_transform!=views[self.capture_target]:raise ValueError('capture target/view transform mismatch')
        if not isinstance(self.frame_size,tuple) or len(self.frame_size)!=2 or any(type(x) is not int or not 16<=x<=4096 for x in self.frame_size):raise ValueError('invalid deployment frame size')
        if self.spatial_recipe not in (LEGACY_SPATIAL_RECIPE,RECIPE) or self.recording_encoding not in ('h264_yuv420p','lossless_rgb') or type(self.recording_crf) is not int or not 0<=self.recording_crf<=51 or self.live_encoding!='rgb_uint8' or self.goal_recipe!='source-tags-v1':raise ValueError('unsupported deployment preprocessing/conditioning recipe')
    @classmethod
    def for_capture(cls,target='window_client',**kwargs):return cls(capture_target=target,view_transform={'window_client':'window-client-full-v1','monitor':'monitor-full-v1'}[target],**kwargs)
    def to_dict(self):
        value = {item.name: getattr(self, item.name) for item in fields(self)}
        value['capability_limits'] = list(value['capability_limits'])
        value['frame_size'] = list(value['frame_size'])
        value['motion'] = motion_config_dict(self.motion)
        return value
    @classmethod
    def from_dict(cls,value):
        if not isinstance(value,dict) or set(value)!={f.name for f in fields(cls)}:raise ValueError('complete verified deployment recipe required; legacy recipe is unverified')
        d = dict(value)
        if d['frame_size'] is None or d['spatial_recipe'] is None:
            raise ValueError('serialized deployment requires explicit spatial fields')
        d['motion'] = MotionSpec(**motion_config_kwargs(d['motion'], require_axis_range=True))
        d['capability_limits']=tuple(d['capability_limits']);d['frame_size']=tuple(d['frame_size']);return cls(**d)
    def match_actuator_motion(self,binding):
        values=dict(binding)
        axes=values.setdefault('axis_range',self.motion.axis_range)
        transform=values.setdefault('coordinate_transform_id',self.motion.coordinate_transform_id)
        if (values.get('action_format',ACTION_WIRE_FORMAT)!=self.action_format
                or values.get('profile','ui_client_px')!=self.action_profile
                or not isinstance(axes,(tuple,list)) or tuple(axes)!=self.motion.axis_range
                or transform!=self.motion.coordinate_transform_id):
            raise ValueError('actuator/deployment binding mismatch')
        values['axis_range']=self.motion.axis_range
        return values

    def require_native(self):
        if self.capture_target!='window_client' or self.frame_size not in (LEGACY_SQUARE_HW,CANVAS_HW):raise ValueError('native deployment requires matching selected-window recipe')
        if (self.frame_size==CANVAS_HW) != (self.spatial_recipe==RECIPE):raise ValueError('native spatial recipe mismatch')
        if self.motion.coordinate_transform_id not in ('client-physical:identity-v1','raw-counts:identity-v1'):raise ValueError('unsupported native coordinate transform')
        if any(a and not b for a,b in zip(self.capability_limits,NATIVE_UI_CAPABILITIES)):raise ValueError('native extended key/Xbutton capability unsupported')
    def match(self,value):
        other=value if isinstance(value,DeploymentContract) else self.from_dict(value)
        if other!=self:raise ValueError('deployment contract mismatch (format/profile/motion/FOV/spatial/capabilities/conditioning)')
        return other

def _goal_parts(text, source):
    if not isinstance(text,str):raise ValueError('goal text required')
    text=text.strip()
    for known,tag in SOURCE_TAG.items():
        if text.startswith(tag):
            if source is not None and source!=known:raise ValueError('goal source/tag mismatch')
            return text, known, tag
    source='user' if source is None else source
    if source not in SOURCE_TAG:raise ValueError('unknown goal source')
    return text, source, ''


def format_goal(text,source=None):
    text, source, tag = _goal_parts(text, source)
    if text and not tag:
        text = f'{SOURCE_TAG[source]} {text}'
    return text, source

@dataclass(frozen=True)
class ActuatorSnapshot:
    state:object
    sampled_ns:int
    valid:bool=True
    committed_step:object=None
    motion_carry:tuple|None=None
    def __post_init__(self):
        ns(self.sampled_ns)
        if type(self.valid) is not bool:raise ValueError('state validity must be explicit bool')
        if self.committed_step is not None:
            from .action import ActionStep
            if type(self.committed_step) is not ActionStep or getattr(self.state,'action_format',None)!=ACTION_WIRE_FORMAT:raise ValueError('confirmed microstep requires Action state')
        if self.motion_carry is not None and (
                getattr(self.state, 'action_format', None) != ACTION_WIRE_FORMAT
                or type(self.motion_carry) is not tuple or len(self.motion_carry) != 2
                or any(type(value) not in (int, float) or not -.5 <= value <= .5 for value in self.motion_carry)):
            raise ValueError('invalid Action motion carry')
    def to_dict(self):
        value=dict(state=asdict(self.state),sampled_ns=self.sampled_ns,state_valid=self.valid)
        if self.motion_carry is not None:value['motion_carry']=self.motion_carry
        if self.committed_step is not None:value['committed_step']=asdict(self.committed_step)
        return value
    @classmethod
    def from_dict(cls,value):
        if set(value) - {'committed_step', 'motion_carry'} != {'state', 'sampled_ns', 'state_valid'}:
            raise ValueError('timestamped typed actuator snapshot required')
        step=value.get('committed_step')
        if step is not None:
            from .action import ActionStep
            step=dict(step);step['commands']=tuple(step['commands']);step=ActionStep(**step)
        carry = value.get('motion_carry')
        if carry is not None:
            if not isinstance(carry, (list, tuple)):
                raise ValueError('invalid Action motion carry')
            carry = tuple(carry)
        return cls(state_from_dict(value['state']),value['sampled_ns'],value['state_valid'],step,carry)
