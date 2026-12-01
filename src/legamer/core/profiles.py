"""Named action units and optional-stream settings. No device or ML imports."""
from dataclasses import dataclass
from enum import Enum

class ActionProfile(str, Enum):
    UI_CLIENT_PX = 'ui_client_px'
    GAME_RAW_COUNTS = 'game_raw_counts'

class TrackStatus(str, Enum):
    ACTIVE = 'active'
    UNAVAILABLE = 'unavailable'
    PAUSED = 'paused'
    ENDED = 'ended'

class DataView(str, Enum):
    LIVE_ASOF = 'live_asof'
    HINDSIGHT_GOAL = 'hindsight_goal'
    LABEL_ONLY = 'label_only'

@dataclass(frozen=True)
class StreamSettings:
    capture_enabled: bool = False
    retain_media: bool = False
    use_in_policy: bool = False

    def __post_init__(self):
        if any(type(v) is not bool for v in (self.capture_enabled,self.retain_media,self.use_in_policy)):
            raise ValueError('stream settings must be booleans')
        if not self.capture_enabled and (self.retain_media or self.use_in_policy):
            raise ValueError('capture required for retention or live policy input')
