"""Deterministic v2 CPU fixture for the offline RL smoke runner."""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
import numpy as np

from ..capture.backend import WindowState
from ..capture.input_observer import BufferedInputObserver
from ..capture.session import CaptureSession
from ..dataset.replay import list_episodes


def record_rl_fixture(root):
    class Clock:
        now = 1_000_000_000
        def now_ns(self):
            return self.now
        def metadata(self):
            return {"kind": "synthetic-rl"}

    class Backend:
        frame = 0
        def status(self, hwnd):
            return WindowState(hwnd, 42, width=256, height=256, cursor_x=80, cursor_y=80,
                               cursor_visible=True)
        def capture_client(self, state):
            image = np.full((3, 256, 256), 100, np.uint8)
            image[:, :16, :16] = 255 if self.frame < 3 else 0
            self.frame += 1
            return image

    clock, backend = Clock(), Backend()
    observer = BufferedInputObserver(123, backend, clock,
                                     state_reader=lambda: ([False]*112, [True]*112),
                                     action_format=ACTION_WIRE_FORMAT)
    with CaptureSession(root, 123, backend=backend, clock=clock, observer=observer,
                        action_format=ACTION_WIRE_FORMAT) as capture:
        origin = clock.now
        for i in range(8):
            clock.now = origin + i*50_000_000 + 1_000_000
            if i == 1:
                observer.emit("down", "F5")
            if i == 2:
                observer.emit("up", "F5")
            if i in (1, 2, 4):
                observer.emit("move", value=(5., .25))
            capture.poll()
    episode_id, = list_episodes(root)
    return episode_id


def synthetic_rl_components():
    import torch
    from .auto_grader import GradeRule
    from .hnets import CenterSpec, HierarchicalHNetConfig, HierarchicalHNetLM, HNetBCPolicy, StageSpec, VisionHiTConfig
    from .rest import OfflineGradePhase
    from ..runtime.roi_detector import RoiBox, RoiStateDetector, RoiTemplate, extract_roi_patch

    torch.set_num_threads(1)
    torch.manual_seed(71)
    lm_cfg = HierarchicalHNetConfig(
        stages=(StageSpec(dim=32, enc_layers=1, dec_layers=1, target_ratio=.5,
                          head_dim=16, gdn_chunk_size=8, gate_rank=16),),
        center=CenterSpec(dim=64, pattern="GA", head_dim=16, kv_ratio=2, n_sinks=2,
                          gdn_chunk_size=8, gate_rank=16, lattice_dim=16),
        n_depth_regs=2, attnres_dyn_rank=8)
    vision = VisionHiTConfig(img_size=256, patch_size=32, d_lv1=32, d_lv2=48, d_lv3=64,
                             heads_lv1=4, heads_lv2=4, heads_lv3=4, num_slots=32,
                             n_registers=4, window_size=2, t_patch=1)
    policy = HNetBCPolicy(HierarchicalHNetLM(lm_cfg), architecture="unified_haru",
                          action_format=ACTION_WIRE_FORMAT, vision_cfg=vision, max_center_tokens=128)
    policy.training_capabilities = (True,)*112

    def collect(_policy, root):
        return {"episode_id": record_rl_fixture(root), "action_format": ACTION_WIRE_FORMAT}

    box = RoiBox(0, 0, 16/256, 16/256)
    pending = np.full((3, 256, 256), 255, np.uint8)
    done = np.zeros_like(pending)
    templates = [RoiTemplate("pending", box, extract_roi_patch(pending, box), threshold=.99),
                 RoiTemplate("done", box, extract_roi_patch(done, box), threshold=.99)]
    grader = OfflineGradePhase([GradeRule("pending", reward=-1., window_ms=100),
                                GradeRule("done", reward=1., outcome="win", window_ms=100)],
                               roi_detector=RoiStateDetector(templates, min_consecutive=1),
                               sample_stride=1)
    return policy, collect, grader
