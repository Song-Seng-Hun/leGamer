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
from .action_labels import decode_training_label
from .replay import _ArrowRows,_VerifiedSignalAsset,_episode_markers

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
    neutral=0. if getattr(step,'action_format','action-v1')=='action-v2' else NEUTRAL_MOTION_BIN
    if step.dx != neutral or step.dy != neutral:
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


def _classify_idle_ticks(signal_rows, action_format):
    for idx, row in enumerate(signal_rows):
        if not row.get('loss_mask', False):
            continue
        if row.get('action_format','action-v1')!=action_format:raise ValueError('idle filter action format mismatch')
        step, _ = decode_training_label(row.get('action_json'), action_format)
        yield idx, row, step, is_active_action(step)


def filter_idle_ticks(signal_rows, *, keep_idle_ratio=0.05, rng=None, action_format='action-v1', _on_keep=None):
    """Keep 100% of active supervised ticks and sample keep_idle_ratio of pure-idle ticks.

    Follows the Lumine-1 ~95% idle filtering rule while retaining intentional waiting
    samples so the policy can still abstain/wait when appropriate.
    The internal callback consumes each retained row's position, row, and decoded action state.
    """
    return _filter_classified_ticks(_classify_idle_ticks(signal_rows, action_format),
                                    keep_idle_ratio=keep_idle_ratio, rng=rng, on_keep=_on_keep)


def _filter_classified_ticks(classified, *, keep_idle_ratio, rng, on_keep):
    if not (0.0 <= keep_idle_ratio <= 1.0) or not math.isfinite(keep_idle_ratio):
        raise ValueError('keep_idle_ratio must be in [0, 1]')
    generator = rng if rng is not None else np.random.default_rng(0)
    kept = []
    total_valid = 0
    active_count = 0
    idle_total = 0
    idle_kept = 0
    for idx, row, step, active in classified:
        total_valid += 1
        if active:
            active_count += 1
        else:
            idle_total += 1
            if not (keep_idle_ratio >= 1.0 or (keep_idle_ratio > 0.0 and float(generator.random()) < keep_idle_ratio)):
                continue
            idle_kept += 1
        kept.append(idx)
        if on_keep is not None:
            on_keep(idx, row, step, active)
    return IdleFilterResult(tuple(kept), total_valid, active_count, idle_total, idle_kept)


def discover_game_roots(base_root):
    """Discover per-game dataset folders under base_root that contain committed episodes."""
    return {game:root for game,root,_ in _discover_games(base_root)}


def _discover_games(base_root, *, marker_reader=None):
    root = Path(base_root).resolve()
    if not root.is_dir():
        return
    markers=list(_episode_markers(root, marker_reader=marker_reader))
    if markers:
        yield root.name,root,markers
        return
    for child in sorted(root.iterdir()):
        if child.is_dir() and (child / 'meta' / 'episodes').is_dir():
            markers=list(_episode_markers(child, marker_reader=marker_reader))
            if markers:
                yield child.name,child,markers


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


@dataclass(frozen=True, slots=True)
class _TrainingTickReference:
    game: str
    root: Path
    episode_id: str
    tick_index: int
    decision_ns: int


class MixedGameDataset:
    """Balanced multi-game dataset blender with idle filtering and profile preservation.

    Sampling modes:
      - 'equal': every game gets equal sampling probability regardless of recording volume.
      - 'sqrt': probability proportional to sqrt(game_ticks) to soften volume skew.
      - 'proportional': probability proportional to raw tick count.
      - dict[str, float]: explicit per-game weights.
    """
    def __init__(self, game_roots, *, keep_idle_ratio=0.05, weighting='equal', seed=0, allowed_profiles=None, action_format='action-v1', _training_index=False, _window_split=None, _window_factory=None):
        if action_format not in ('action-v1','action-v2'):raise ValueError('unknown action format')
        self.action_format=action_format
        if isinstance(game_roots, (str, Path)):
            games=list(_discover_games(game_roots))
        elif isinstance(game_roots,dict):
            games=[(game,Path(path).resolve(),None) for game,path in sorted(game_roots.items())]
        else:
            games=[]
        if not games:
            raise ValueError('MixedGameDataset requires a non-empty mapping of game -> dataset_root')
        self.keep_idle_ratio = keep_idle_ratio
        self.allowed_profiles = set(allowed_profiles) if allowed_profiles is not None else None
        self.games = {}
        self.stats = {}
        self._window_inputs = {}
        self._windows = {}
        filter_rng = np.random.default_rng(seed)

        for game,root,markers in games:
            root=root.resolve()
            info_path = root / 'meta' / 'info.json'
            has_info = info_path.is_file()
            info = json.loads(info_path.read_text(encoding='utf-8')) if has_info else {}
            if info.get('action_format','action-v1')!=action_format:raise ValueError('mixed dataset action format mismatch')
            profile = str(info.get('profile', 'ui_client_px'))
            if self.allowed_profiles is not None and profile not in self.allowed_profiles:
                continue
            refs = []
            window_inputs=[]
            totals = dict(episodes=0, total_valid=0, active=0, idle_total=0, idle_kept=0)
            sources = markers if markers is not None else list(_episode_markers(root))
            dataset_info = info if has_info else None
            if _window_split is not None:
                for eid, marker in sources:
                    meta = json.loads(marker['meta_json'])
                    if meta['split'] == _window_split:
                        # The window factory verifies and consumes each source in turn.
                        shared = (_VerifiedSignalAsset(root, eid, marker)
                                  if _window_factory is None and (root / 'signals' / f'{eid}.parquet').is_file()
                                  else None)
                        window_inputs.append((eid, marker, meta, shared))
            window = _window_factory(root, dataset_info, window_inputs) if _window_factory and window_inputs else None
            if _window_factory and window is None:
                continue
            if window is not None:
                episode_rows = ((eid, window.training_signal_rows(eid)) for eid in window.episodes)
            else:
                verified = {eid: shared for eid, _, _, shared in window_inputs if shared is not None}
                episode_rows = ((eid, _ArrowRows(verified[eid].read() if eid in verified else pq.read_table(path)))
                                for eid, _ in sources
                                if (path := root / 'signals' / f'{eid}.parquet').is_file())
            for eid, rows in episode_rows:
                def add_reference(_position, row, step, active):
                    tick_index = int(row['tick_index'])
                    decision_ns = int(row['decision_ns'])
                    if _training_index:
                        refs.append(_TrainingTickReference(game, root, eid, tick_index, decision_ns))
                    else:
                        refs.append(TickReference(
                            game=game, root=root, profile=profile, episode_id=eid,
                            tick_index=tick_index, decision_ns=decision_ns,
                            frame_id=row.get('frame_id'), action=step, is_active=active,
                        ))

                candidates = window._cached_training_candidates(eid) if _training_index and window is not None else None
                if candidates is None:
                    res = filter_idle_ticks(rows, keep_idle_ratio=keep_idle_ratio, rng=filter_rng,
                                            action_format=action_format, _on_keep=add_reference)
                else:
                    def add_candidate(_position, row, _step, _active):
                        tick, at = row
                        refs.append(_TrainingTickReference(game, root, eid, int(tick), int(at)))

                    columns = [candidates[name].to_numpy() for name in ('tick', 'anchor', 'active')]
                    classified = ((i, (tick, at), None, active)
                                  for i, (tick, at, active) in enumerate(zip(*columns, strict=True)))
                    res = _filter_classified_ticks(classified, keep_idle_ratio=keep_idle_ratio,
                                                   rng=filter_rng, on_keep=add_candidate)
                totals['episodes'] += 1
                totals['total_valid'] += res.total_valid
                totals['active'] += res.active_count
                totals['idle_total'] += res.idle_total
                totals['idle_kept'] += res.idle_kept
            if refs:
                self.games[game] = refs
                self.stats[game] = dict(profile=profile, kept=len(refs), **totals)
                if window is not None:
                    self._windows[game] = window
                elif _window_split is not None:
                    self._window_inputs[game] = (dataset_info, window_inputs)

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
        """Sample one reference using balanced per-game probabilities."""
        game_idx = int(rng.choice(len(self.game_names), p=self.probabilities))
        refs = self.games[self.game_names[game_idx]]
        return refs[int(rng.integers(len(refs)))]

    def sample_batch(self, batch_size, rng):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError('batch_size must be a positive integer')
        return [self.sample(rng) for _ in range(batch_size)]
