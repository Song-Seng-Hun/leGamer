"""Offline judges only. External embeddings never enter the own-HiT policy."""
from contextlib import closing
from dataclasses import dataclass,asdict
from itertools import islice
from functools import lru_cache, partial
from hashlib import sha256
from inspect import getsource
from pathlib import Path
from typing import Protocol
import gc,math,json,platform
import numpy as np
from ..dataset.decoded_frame_disk_cache import DecodedFrameDiskCache, FRAME_BLOCK_SIZE
from ..dataset.episode_sidecar import episode_sidecar_path
from ..dataset.feedback import FeedbackEvent,read_episode_feedback,write_episode_feedback
from ..dataset.replay import ReplayEnv,_episode_markers
from ..dataset.recorder import digest
from ..tools.stt_model_hash import cached_weight_sha256, file_sha256_read_session
from ..runtime import roi_detector as roi
from ..dataset import video as video_decoder
from .grade_embedding_cache import (
    cached_embedding_scores, cached_grade_inputs, cached_roi_scores, cached_rule_vectors,
    cached_grade_matches,
)

MAX_IMAGE_BATCH_SIZE = 8


@dataclass(frozen=True)
class GradeRule:
    name:str
    prompts:tuple[str,...]=()
    reference_patches:tuple=()
    threshold:float=.30
    reward:float=0.
    outcome:str|None=None
    window_ms:int=0
    cooldown_ms:int=2000
    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name.strip() or len(self.name)>80 or any(ord(c)<32 for c in self.name):raise ValueError('valid rule name required')
        if not isinstance(self.prompts,tuple) or any(not isinstance(p,str) or not p.strip() or len(p)>512 for p in self.prompts):raise ValueError('bounded prompt tuple required')
        if not isinstance(self.reference_patches,tuple) or not math.isfinite(self.threshold) or not -1<=self.threshold<=1 or not math.isfinite(self.reward) or self.outcome not in (None,'win','loss','neutral'):raise ValueError('invalid grade rule')
        if any(type(n) is not int or n<0 for n in (self.window_ms,self.cooldown_ms)):raise ValueError('nonnegative grade windows required')


class ScreenEmbedder(Protocol):
    def embed_images(self,frames_chw_uint8)->np.ndarray:...
    def embed_texts(self,texts)->np.ndarray:...
    def close(self):...


def _model_file_snapshot(folder):
    files = []
    for path in sorted(folder.rglob('*')):
        if path.is_file() and not any(part.startswith('.') for part in path.relative_to(folder).parts):
            stat = path.stat()
            files.append((path, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns, stat.st_ino))
    return tuple(files)


class EmbeddingGemma2Embedder:
    """Cached/local weights only; construct after game/policy GPU resources release.

    Official AutoProcessor chat-template + mask-aware mean pool + FP32 L2 norm:
    https://huggingface.co/docs/transformers/main/model_doc/embedding_gemma2
    No model is loaded on module import; no policy vision dependency is changed.
    """
    def __init__(self,model_path_or_id,*,device='cpu',local_files_only=True,trust_remote_code=False,
                 model_hash_cache=None):
        if not model_path_or_id or not local_files_only:raise ValueError('prestage local/cached model weights; downloads are disabled')
        import torch
        self.device=torch.device(device);self.model=None;self.processor=None
        self._closed = False
        self._trust_remote_code = trust_remote_code
        self.image_cache_identity = None
        self._model_snapshot = None
        folder = Path(model_path_or_id)
        self._model_id = str(folder.resolve()) if folder.is_dir() else str(model_path_or_id)
        if folder.is_dir() and not trust_remote_code:
            from importlib.metadata import version

            try:
                folder = Path(self._model_id)
                snapshot = _model_file_snapshot(folder)
                files = []
                for name, *_ in snapshot:
                    if model_hash_cache is not None and name.suffix.lower() in ('.safetensors', '.bin', '.pt'):
                        content_hash = cached_weight_sha256(name, model_hash_cache)
                    else:
                        content_hash = digest(name)
                    files.append((name.relative_to(folder).as_posix(), content_hash))
                gpu = (torch.cuda.get_device_name(self.device), torch.cuda.get_device_capability(self.device),
                       torch.backends.cuda.matmul.allow_tf32, torch.backends.cudnn.allow_tf32,
                       torch.backends.cudnn.version(), torch.backends.cudnn.benchmark,
                       torch.backends.cudnn.deterministic,
                       torch.backends.cuda.matmul.allow_fp16_reduced_precision_reduction) if self.device.type == 'cuda' else None
                # Both reference vectors and screen batches contain normalized
                # embeddings. Scoring rules and sidecar writes do not enter either.
                vector_recipe = [getsource(function) for function in (
                    self.__init__, self._load_model, self._embed, self.embed_images,
                    self.embed_texts, _normalized, _grading_inputs,
                )]
                recipe = (vector_recipe, files, str(self.device), gpu, platform.node(),
                          torch.__version__, torch.version.cuda, str(torch.get_default_dtype()),
                          torch.get_num_threads(), torch.get_float32_matmul_precision(), torch.backends.mkldnn.enabled,
                          torch.backends.mkldnn.deterministic,
                          torch.are_deterministic_algorithms_enabled(),
                          version('transformers'), version('pillow'), np.__version__)
                if files and _model_file_snapshot(folder) == snapshot:
                    self.image_cache_identity = sha256(json.dumps(recipe, separators=(',', ':')).encode()).hexdigest()
                    self._model_snapshot = snapshot
            except (OSError, LookupError, TypeError):
                pass  # A foreign or unreadable model directory does not get a cache identity.
        if self.image_cache_identity is None:
            self._load_model()

    def _load_model(self):
        if self._closed:
            raise RuntimeError('offline embedder is closed')
        if self.model is not None:
            return
        import torch
        from transformers import AutoModel,AutoProcessor

        def check_snapshot():
            if self._model_snapshot is not None and _model_file_snapshot(Path(self._model_id)) != self._model_snapshot:
                raise ValueError('offline model files changed after fingerprinting')

        try:
            check_snapshot()
            self.processor=AutoProcessor.from_pretrained(self._model_id,local_files_only=True,trust_remote_code=self._trust_remote_code)
            self.model=AutoModel.from_pretrained(self._model_id,local_files_only=True,trust_remote_code=self._trust_remote_code,torch_dtype=torch.float16 if self.device.type=='cuda' else torch.float32).to(self.device).eval()
            check_snapshot()
        except BaseException:self.close();raise

    def _embed(self,contents):
        import torch
        self._load_model()
        conversations=[[{'role':'user','content':content}] for content in contents]
        inputs=self.processor.apply_chat_template(conversations,tokenize=True,return_dict=True,return_tensors='pt',padding=True).to(self.device)
        with torch.inference_mode():
            tokens=self.model(**inputs).last_hidden_state.float();mask=inputs['attention_mask'].unsqueeze(-1).float()
            pooled=(tokens*mask).sum(1)/mask.sum(1).clamp_min(1)
            return torch.nn.functional.normalize(pooled,p=2,dim=-1).cpu().numpy()
    def embed_images(self,frames_chw_uint8):
        from PIL import Image
        frames=np.asarray(frames_chw_uint8)
        if frames.dtype!=np.uint8 or frames.ndim!=4 or frames.shape[1]!=3:raise ValueError('NCHW uint8 images required')
        return self._embed([[{'type':'image','image':Image.fromarray(frame.transpose(1,2,0))}] for frame in frames])
    def embed_texts(self,texts):return self._embed([[{'type':'text','text':text}] for text in texts])
    def close(self):
        loaded = self.model is not None or self.processor is not None
        self._closed = True
        self.model = self.processor = None
        if loaded:
            gc.collect()
            import torch
            if torch.cuda.is_initialized():torch.cuda.empty_cache()


def _normalized(values):
    values=np.asarray(values,dtype=np.float32)
    if values.ndim!=2 or not len(values) or not np.isfinite(values).all():raise ValueError('finite batch embeddings required')
    norms=np.linalg.norm(values,axis=1,keepdims=True)
    if (norms<=1e-12).any():raise ValueError('zero embedding cannot be a judge')
    return values/norms


class _EmbeddingRuleScores:
    def __init__(self, rules, references):
        self.rules = rules
        self.references = references
        dimensions = {vectors.shape[1] for vectors in references}
        if len(references) == 1:
            self.matrix = references[0]
        else:
            self.matrix = np.concatenate(references) if len(dimensions) == 1 else None
        self.starts = np.cumsum([0, *(len(vectors) for vectors in references[:-1])])
        self.thresholds = np.asarray([rule.threshold for rule in rules], dtype=np.float64)
        # For normalized FP32 rows, allow for both dot products' rounding
        # errors even when BLAS uses different accumulation orders.
        self.roundoff = 4 * max(dimensions) * np.finfo(np.float32).eps

    def exact_scores(self, value):
        if self.matrix is None or value.shape != self.matrix.shape[1:]:
            raise ValueError('image/text embedding dimensions differ')
        # Same per-rule dot product used by the threshold boundary check.
        return np.fromiter((np.max(ref @ value) for ref in self.references), dtype=np.float32,
                           count=len(self.rules))

    def matches(self, value):
        if self.matrix is None or value.shape != self.matrix.shape[1:]:
            raise ValueError('image/text embedding dimensions differ')
        if len(self.rules) == 1:
            return [self.rules[0]] if float(np.max(self.matrix @ value)) >= self.rules[0].threshold else []
        scores = np.maximum.reduceat(self.matrix @ value, self.starts)
        margins = scores.astype(np.float64) - self.thresholds
        passed = margins >= 0
        for index in np.flatnonzero(np.abs(margins) <= self.roundoff):
            score = float(np.max(self.references[index] @ value))
            passed[index] = score >= self.rules[index].threshold
        return [self.rules[index] for index in np.flatnonzero(passed)]


def _grading_frames(replay, indices, frame_disk):
    indices = iter(indices)
    index = next(indices, None)
    if index is None:
        return
    if frame_disk is not None:
        with frame_disk.read_session() as lookup:
            if frame_disk.sequence_verified(frame_disk.sequence_key(replay), lookup=lookup):
                while index is not None:
                    start = index // FRAME_BLOCK_SIZE * FRAME_BLOCK_SIZE
                    stop = min(start + FRAME_BLOCK_SIZE, len(replay.frames))
                    images = frame_disk.read(replay, start, stop, lookup=lookup)
                    if images is None:
                        break
                    while index is not None and index < stop:
                        yield index, images[index-start]
                        index = next(indices, None)
    if index is not None:
        # One full verified scan on a miss. Do not score an already emitted frame again.
        with closing(replay.observations()) as observations:
            for current, obs in enumerate(observations):
                if current == index:
                    yield index, obs.image
                    index = next(indices, None)


def _grading_inputs(replay, sample_stride, embedder, image_batch_size, frames):
    with closing(frames(range(0, len(replay.frames), sample_stride))) as sampled:
        samples = ((int(replay.frames[index]['available_ns']), image) for index, image in sampled)
        if embedder is None:
            yield from samples
            return
        while batch := list(islice(samples, image_batch_size)):
            timestamps, images = zip(*batch)
            frames = images[0][None] if len(images) == 1 else np.stack(images)
            vectors = _normalized(embedder.embed_images(frames))
            del batch, images, frames
            if len(vectors) != len(timestamps):
                raise ValueError('one embedding per sampled frame required')
            yield from zip(timestamps, vectors, strict=True)


def grade_episode_offline(dataset_root,episode_id,rules,*,embedder=None,roi_detector=None,sample_stride=5,ffmpeg=None,write_sidecar=True,image_batch_size=1,frame_disk_cache=None):
    frame_disk = DecodedFrameDiskCache(frame_disk_cache, read_only=True) if frame_disk_cache is not None else None
    return _grade_episode(dataset_root, episode_id, tuple(rules), {}, embedder=embedder,
                          roi_detector=roi_detector, sample_stride=sample_stride, ffmpeg=ffmpeg,
                          write_sidecar=write_sidecar, image_batch_size=image_batch_size, _frame_disk=frame_disk)


def _grade_episode(dataset_root,episode_id,rules,references,*,embedder=None,roi_detector=None,sample_stride=5,ffmpeg=None,write_sidecar=True,image_batch_size=1,
                   _marker=None, _cached_file_digest=None, _frame_disk=None):
    if not rules or len({r.name for r in rules})!=len(rules) or type(sample_stride) is not int or sample_stride<1 or (embedder is None)==(roi_detector is None):raise ValueError('unique rules, positive stride, exactly one offline backend required')
    if type(image_batch_size) is not int or not 1 <= image_batch_size <= MAX_IMAGE_BATCH_SIZE:
        raise ValueError(f'image batch size must be in 1..{MAX_IMAGE_BATCH_SIZE}')
    replay = ReplayEnv(dataset_root, episode_id, ffmpeg=ffmpeg, _marker=_marker,
                       _reuse_video_digest=True, _reuse_signal_digest=True,
                       _cached_file_digest=_cached_file_digest)
    def scan():
        return _scan_grade_matches(dataset_root, replay, rules, references, embedder=embedder, roi_detector=roi_detector,
                                   sample_stride=sample_stride, image_batch_size=image_batch_size,
                                   frames=partial(_grading_frames, replay, frame_disk=_frame_disk))

    identity = getattr(embedder, 'image_cache_identity', None)
    sampled, hits = cached_grade_matches(replay, identity, rules, sample_stride, image_batch_size,
                                         _grade_match_revision, scan)
    events = []
    for at, index in hits:
        rule = rules[index]
        summary = rule.outcome is not None and rule.window_ms == 0
        events.append(FeedbackEvent(episode_id, at, 'auto_grade', rule.reward,
                                    event_tag='episode_summary' if summary else 'auto:'+rule.name,
                                    outcome=rule.outcome, window_ms=rule.window_ms))
    existing = read_episode_feedback(dataset_root, episode_id)
    retained, previous = [], []
    for row in existing:
        (previous if row['source'] == 'auto_grade' else retained).append(row)
    ambiguous = sum(row['source'] == 'posthoc' and row['event_tag'].startswith('auto:') for row in retained)
    previous_keys = {json.dumps(row, sort_keys=True) for row in previous}
    updated = [asdict(event) for event in dict.fromkeys(events)]
    for row in updated:
        row['reward'] = float(row['reward'])
    updated_keys = {json.dumps(row, sort_keys=True) for row in updated}
    added = len(updated_keys - previous_keys)
    removed = sum(json.dumps(row, sort_keys=True) not in updated_keys for row in previous)
    backup = None
    if write_sidecar:
        path = episode_sidecar_path(dataset_root, episode_id, 'feedback')
        if updated != previous or path.is_symlink() or not path.is_file():
            if removed:
                write_episode_feedback(dataset_root, episode_id, retained + updated, previous_auto=previous)
                backup = f'feedback-auto-previous/{episode_id}.parquet'
            else:
                write_episode_feedback(dataset_root, episode_id, retained + updated)
    return dict(episode_id=episode_id,sampled_frames=sampled,matched_events=len(events),added_events=added,
                removed_events=removed,previous_auto_backup=backup,ambiguous_posthoc_events=ambiguous,
                positive=sum(e.reward>0 for e in events),negative=sum(e.reward<0 for e in events))


def _scan_grade_matches(dataset_root, replay, rules, references, *, embedder, roi_detector,
                        sample_stride, image_batch_size, frames):
    by_name = {rule.name: index for index, rule in enumerate(rules)}
    if roi_detector is not None:
        if not {t.name for t in roi_detector.templates}<=set(by_name):raise ValueError('ROI names require grade rules')
        roi_detector.reset()
    elif not references:
        rule_vectors = []
        identity = getattr(embedder, 'image_cache_identity', None)
        for rule in rules:
            vectors=[]
            if rule.prompts:
                vectors.append(cached_rule_vectors(
                    dataset_root, identity, rule.name, 'text', rule.prompts,
                    lambda: _normalized(embedder.embed_texts(rule.prompts)),
                ))
            if rule.reference_patches:
                vectors.append(cached_rule_vectors(
                    dataset_root, identity, rule.name, 'image', rule.reference_patches,
                    lambda: _normalized(embedder.embed_images(np.stack(rule.reference_patches))),
                ))
            if not vectors:raise ValueError('embedding grade requires prompts or reference images')
            rule_vectors.append(np.concatenate(vectors))
        references['scorer'] = _EmbeddingRuleScores(rules, rule_vectors)
    hits=[];last={};sampled=0
    matches_from_scores = None
    roi_scores = type(roi_detector) is roi.RoiStateDetector
    if roi_scores:
        try:
            # This cache stores raw per-frame similarities, before rule debounce.
            sources = tuple(getsource(function) for function in (
                roi.RoiStateDetector.__init__, roi.RoiStateDetector.reset, roi.RoiStateDetector.scores,
                roi._frame, roi._indices, roi._extract, roi._center_stats, roi._similarity,
                ReplayEnv.observations, ReplayEnv._check_image, video_decoder.decode_frames,
                video_decoder._decode_sync_args, video_decoder._video_process, video_decoder._read_rgb_frame,
            ))
        except (OSError, TypeError):
            identity = None
        else:
            identity = (np.__version__, platform.node(), sources, [
                (tuple(asdict(t.roi).values()), t.patch_gray.shape,
                 sha256(t.patch_gray.astype('<f4', copy=False)).hexdigest())
                for t in roi_detector.templates
            ])
        vectors = cached_roi_scores(replay, identity, sample_stride, roi_detector, frames)
        match_roi = roi_detector.update_scores
    else:
        identity = getattr(embedder, 'image_cache_identity', None)
        vectors = cached_grade_inputs(
            replay, identity, sample_stride, image_batch_size,
            lambda: _grading_inputs(replay, sample_stride, embedder, image_batch_size, frames),
        )
        match_roi = roi_detector.update if roi_detector is not None else None
        scorer = references.get('scorer')
        # Small rule sets cost less to score directly than to open another cache file.
        if (identity is not None and scorer is not None and len(rules) >= 8
            and scorer.matrix is not None and len(scorer.matrix) >= 64):
            def exact_scores(inputs):
                with closing(inputs):
                    for at, vector in inputs:
                        yield at, scorer.exact_scores(vector)

            embeddings = vectors
            vectors = cached_embedding_scores(replay, identity, sample_stride, image_batch_size,
                                              scorer.references, lambda: exact_scores(embeddings))
            matches_from_scores = scorer.thresholds
    with closing(vectors) as inputs:
        for at, value in inputs:
            sampled += 1
            matches = []
            if match_roi is not None:
                match = match_roi(value, at)
                if match is not None:
                    matches = [by_name[match.name]]
            elif matches_from_scores is not None:
                matches = np.flatnonzero(value >= matches_from_scores)
            else:
                matches = (by_name[rule.name] for rule in references['scorer'].matches(value))
            for index in matches:
                rule = rules[index]
                if at-last.get(index,-10**30)<rule.cooldown_ms*1_000_000:continue
                last[index]=at
                hits.append((at, int(index)))
    return sampled, hits


@lru_cache(maxsize=1)
def _grade_match_revision():
    sources = (_scan_grade_matches, _EmbeddingRuleScores, _grading_inputs, _normalized, FeedbackEvent)
    try:
        checksum = sha256(''.join(getsource(source) for source in sources).encode()).hexdigest()
    except (OSError, TypeError):
        return None
    return checksum, np.__version__, platform.node()


def grade_dataset_offline(dataset_root,rules,*,frame_disk_cache=None,**kwargs):
    frame_disk = DecodedFrameDiskCache(frame_disk_cache, read_only=True) if frame_disk_cache is not None else None
    episodes = list(_episode_markers(dataset_root))
    references = {}
    rules = tuple(rules) if episodes else ()
    with file_sha256_read_session() as cached_digest:
        rows = [
            _grade_episode(dataset_root, eid, rules, references, _marker=marker,
                           _cached_file_digest=cached_digest, _frame_disk=frame_disk, **kwargs)
            for eid, marker in episodes
        ]
    return dict(episodes=len(rows),events=sum(r['matched_events'] for r in rows),positive=sum(r['positive'] for r in rows),negative=sum(r['negative'] for r in rows),details=rows)
