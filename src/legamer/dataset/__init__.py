"""Optional NumPy/PyArrow/FFmpeg dataset API. Core imports remain lightweight."""
__all__=['EpisodeRecorder','ReplayEnv','list_episodes','ObservationAssembler','LeGamerWindowDataset']

def __getattr__(name):
    if name=='EpisodeRecorder':
        from .recorder import EpisodeRecorder
        return EpisodeRecorder
    if name in ('ReplayEnv','list_episodes'):
        from . import replay
        return getattr(replay,name)
    if name in ('ObservationAssembler','LeGamerWindowDataset'):
        from . import window
        return getattr(window,name)
    raise AttributeError(name)
