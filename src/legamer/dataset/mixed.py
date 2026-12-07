"""Multi-game folder resolution, aspect-fit sizing, idle filtering, and weighted dataset blending.

Pure Python/NumPy/PyArrow module (torch/PyQt-free). Preserves input profiles
(`ui_client_px` vs `game_raw_counts`) without silently mixing incompatible spaces.
"""
from dataclasses import dataclass
import json
import math
from pathlib import Path
import re
import unicodedata
import numpy as np
import pyarrow.parquet as pq
from ..core.codec import ActionStep, MOTION
from .replay import list_episodes

NEUTRAL_MOTION_BIN = MOTION.quantize(0.0)


def aspect_fit_even(width, height, max_long_side=768, *, upscale=False):
    """Fit (width, height) within max_long_side preserving aspect ratio, even dims >= 16."""
    if type(width) is not int or type(height) is not int or width < 2 or height < 2:
        raise ValueError('width and height must be integers >= 2')
    if type(max_long_side) is not int or max_long_side < 16:
        raise ValueError('max_long_side must be an integer >= 16')
    long_side = max(width, height)
    scale = 1.0 if (not upscale and long_side <= max_long_side) else max_long_side / long_side
    out_w = max(16, int(round(width * scale / 2.0)) * 2)
    out_h = max(16, int(round(height * scale / 2.0)) * 2)
    if out_w > max_long_side:
        out_w = (max_long_side // 2) * 2
    if out_h > max_long_side:
        out_h = (max_long_side // 2) * 2
    return out_w, out_h


def sanitize_game_name(process_name):
    """Idempotent Unicode Windows folder component; executable paths use basename."""
    if not isinstance(process_name,str) or not process_name:return 'unknown_game'
    stem=Path(process_name.replace('\\','/')).name
    if stem.lower().endswith('.exe'):stem=stem[:-4]
    stem=unicodedata.normalize('NFC',stem).lower()
    # Letters/numbers include Hangul/jamo. All other runs become one separator.
    cleaned=re.sub(r'[^\w-]+','_',stem).strip('_-')[:64].rstrip('_-')
    if not cleaned:return 'unknown_game'
    device=unicodedata.normalize('NFKC',cleaned)
    if device in ('con','prn','aux','nul') or re.fullmatch(r'(com|lpt)[1-9]',device):cleaned+='_game'
    return cleaned


def resolve_game_folder(base_root, process_name):
    """Return <base_root>/<sanitized_game_name> with path-traversal guard."""
    root = Path(base_root).resolve()
    name = sanitize_game_name(process_name)
    target = (root / name).resolve()
    if target.parent != root:
        raise ValueError('resolved game folder escaped base_root')
    return target


def is_active_action(step):
    """Return True if an ActionStep performs any motion, wheel, channel event, or text commit."""
    if step.dx != NEUTRAL_MOTION_BIN or step.dy != NEUTRAL_MOTION_BIN:
        return True
    if step.wheel_y != 0 or step.text is not None:
        return True
    return any(code != 0 for code in step.commands)


@dataclass(frozen=True)
class IdleFilterResult:
    kept_indices: tuple[int, ...]
    total_valid: int
    active_count: int
    idle_total: int
    idle_kept: int


def filter_idle_ticks(signal_rows, *, keep_idle_ratio=0.05, rng=None):
    """Keep 100% of active supervised ticks and sample keep_idle_ratio of pure-idle ticks.

    Follows the Lumine-1 ~95% idle filtering rule while retaining intentional waiting
    samples so the policy can still abstain/wait when appropriate.
    """
    if not (0.0 <= keep_idle_ratio <= 1.0) or not math.isfinite(keep_idle_ratio):
        raise ValueError('keep_idle_ratio must be in [0, 1]')
    generator = rng if rng is not None else np.random.default_rng(0)
    kept = []
    total_valid = 0
    active_count = 0
    idle_total = 0
    idle_kept = 0
    for idx, row in enumerate(signal_rows):
        if not row.get('loss_mask', False):
            continue
        if row.get('action_format','action-v1')!='action-v1':raise ValueError('v1 idle filter cannot reinterpret action-v2 labels')
        raw_action = row.get('action_json')
        if not raw_action:
            continue
        total_valid += 1
        data = json.loads(raw_action)
        step = ActionStep(
            step_id=str(data.get('step_id', idx)),
            offset_ms=int(data.get('offset_ms', 0)),
            dx=int(data.get('dx', NEUTRAL_MOTION_BIN)),
            dy=int(data.get('dy', NEUTRAL_MOTION_BIN)),
            wheel_y=int(data.get('wheel_y', 0)),
            commands=tuple(int(c) for c in data.get('commands', (0,) * 63)),
            text=data.get('text'),
        )
        if is_active_action(step):
            active_count += 1
            kept.append(idx)
        else:
            idle_total += 1
            if keep_idle_ratio >= 1.0 or (keep_idle_ratio > 0.0 and float(generator.random()) < keep_idle_ratio):
                idle_kept += 1
                kept.append(idx)
    return IdleFilterResult(tuple(kept), total_valid, active_count, idle_total, idle_kept)


def discover_game_roots(base_root):
    """Discover per-game dataset folders under base_root that contain committed episodes."""
    root = Path(base_root).resolve()
    if not root.is_dir():
        return {}
    found = {}
    if (root / 'meta' / 'episodes').is_dir() and list_episodes(root):
        found[root.name] = root
        return found
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / 'meta' / 'episodes').is_dir():
            if list_episodes(child):
                found[child.name] = child
    return found


@dataclass(frozen=True)
class TickReference:
    game: str
    root: Path
    profile: str
    episode_id: str
    tick_index: int
    decision_ns: int
    frame_id: str | None
    action: ActionStep
    is_active: bool


class MixedGameDataset:
    """Balanced multi-game dataset blender with idle filtering and profile preservation.

    Sampling modes:
      - 'equal': every game gets equal sampling probability regardless of recording volume.
      - 'sqrt': probability proportional to sqrt(game_ticks) to soften volume skew.
      - 'proportional': probability proportional to raw tick count.
      - dict[str, float]: explicit per-game weights.
    """
    def __init__(self, game_roots, *, keep_idle_ratio=0.05, weighting='equal', seed=0, allowed_profiles=None):
        if isinstance(game_roots, (str, Path)):
            game_roots = discover_game_roots(game_roots)
        if not isinstance(game_roots, dict) or not game_roots:
            raise ValueError('MixedGameDataset requires a non-empty mapping of game -> dataset_root')
        self.keep_idle_ratio = keep_idle_ratio
        self.allowed_profiles = set(allowed_profiles) if allowed_profiles is not None else None
        self.games = {}
        self.stats = {}
        filter_rng = np.random.default_rng(seed)

        for game, path in sorted(game_roots.items()):
            root = Path(path).resolve()
            info_path = root / 'meta' / 'info.json'
            info = json.loads(info_path.read_text(encoding='utf-8')) if info_path.is_file() else {}
            if info.get('action_format','action-v1')!='action-v1':raise ValueError('mixed v1 policy dataset cannot consume action-v2 until Step B')
            profile = str(info.get('profile', 'ui_client_px'))
            if self.allowed_profiles is not None and profile not in self.allowed_profiles:
                continue
            refs = []
            totals = dict(episodes=0, total_valid=0, active=0, idle_total=0, idle_kept=0)
            for eid in list_episodes(root):
                sig_path = root / 'signals' / f'{eid}.parquet'
                if not sig_path.is_file():
                    continue
                rows = pq.read_table(sig_path).to_pylist()
                res = filter_idle_ticks(rows, keep_idle_ratio=keep_idle_ratio, rng=filter_rng)
                totals['episodes'] += 1
                totals['total_valid'] += res.total_valid
                totals['active'] += res.active_count
                totals['idle_total'] += res.idle_total
                totals['idle_kept'] += res.idle_kept
                for idx in res.kept_indices:
                    r = rows[idx]
                    data = json.loads(r['action_json'])
                    step = ActionStep(
                        step_id=str(data.get('step_id', idx)),
                        offset_ms=int(data.get('offset_ms', 0)),
                        dx=int(data.get('dx', NEUTRAL_MOTION_BIN)),
                        dy=int(data.get('dy', NEUTRAL_MOTION_BIN)),
                        wheel_y=int(data.get('wheel_y', 0)),
                        commands=tuple(int(c) for c in data.get('commands', (0,) * 63)),
                        text=data.get('text'),
                    )
                    refs.append(TickReference(
                        game=game, root=root, profile=profile, episode_id=eid,
                        tick_index=int(r['tick_index']), decision_ns=int(r['decision_ns']),
                        frame_id=r.get('frame_id'), action=step, is_active=is_active_action(step),
                    ))
            if refs:
                self.games[game] = refs
                self.stats[game] = dict(profile=profile, kept=len(refs), **totals)

        if not self.games:
            raise ValueError('no supervised ticks available across game_roots')
        self.game_names = tuple(self.games.keys())
        self.probabilities = self._compute_probabilities(weighting)

    def _compute_probabilities(self, weighting):
        if isinstance(weighting, dict):
            raw = []
            for name in self.game_names:
                w = float(weighting.get(name, 0.0))
                if not math.isfinite(w) or w < 0.0:
                    raise ValueError(f'invalid weight for game {name}')
                raw.append(w)
            total = sum(raw)
            if total <= 0.0:
                raise ValueError('explicit weights must sum to a positive value')
            return np.array([w / total for w in raw], dtype=np.float64)
        if weighting == 'equal':
            return np.full(len(self.game_names), 1.0 / len(self.game_names), dtype=np.float64)
        if weighting == 'sqrt':
            counts = np.array([math.sqrt(len(self.games[n])) for n in self.game_names], dtype=np.float64)
            return counts / counts.sum()
        if weighting == 'proportional':
            counts = np.array([float(len(self.games[n])) for n in self.game_names], dtype=np.float64)
            return counts / counts.sum()
        raise ValueError(f'unknown weighting mode: {weighting}')

    def sample(self, rng):
        """Sample one TickReference using balanced per-game probabilities."""
        game_idx = int(rng.choice(len(self.game_names), p=self.probabilities))
        refs = self.games[self.game_names[game_idx]]
        return refs[int(rng.integers(len(refs)))]

    def sample_batch(self, batch_size, rng):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        return [self.sample(rng) for _ in range(batch_size)]
