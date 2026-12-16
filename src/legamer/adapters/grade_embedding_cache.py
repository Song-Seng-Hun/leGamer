"""Bounded disposable matrices of verified offline grading inputs."""
from contextlib import closing
from hashlib import sha256
from math import isqrt
from pathlib import Path
from struct import Struct
from tempfile import NamedTemporaryFile
import json
import os

import numpy as np

from ..dataset.aligned_label_cache import maintain_cache_directory
from ..dataset.video_digests import video_tool_digest

_WIDTH = Struct('<I')
_MAX_BYTES = 16 * 1024 * 1024
_FOLDER_BYTES = 256 * 1024**2
_FOLDER_ENTRIES = 2048
_SCREEN_SLOTS = 4
_MIN_GRADE_MATCH_SAMPLES = 240


def _read_matrix(path, key, count, dtype, *, denser=None):
    try:
        with path.open('rb') as stream:
            file_key = stream.read(32)
            signature = stream.read(32)
            step = 1
            if file_key != key:
                alternate = denser(file_key) if denser is not None and len(file_key) == 32 else None
                if alternate is None:
                    return None
                count, step = alternate
            payload = stream.read(_MAX_BYTES + _WIDTH.size + 1)
            if _WIDTH.size < len(payload) <= _MAX_BYTES + _WIDTH.size:
                width, = _WIDTH.unpack_from(payload)
                row_size = width*dtype.itemsize
                data_size = len(payload) - _WIDTH.size
                if (row_size and data_size % row_size == 0
                    and (count is None or data_size == count*row_size)
                    and sha256(payload).digest() == signature):
                    matrix = np.frombuffer(payload, dtype=dtype, offset=_WIDTH.size).reshape(-1, width)
                    if np.isfinite(matrix).all():
                        return matrix[::step]
    except OSError:
        pass
    return None


def _write_matrix(path, key, matrix):
    if matrix.nbytes > _MAX_BYTES:
        return
    temporary = None
    try:
        path.parent.mkdir(exist_ok=True)
        shape = _WIDTH.pack(matrix.shape[1])
        raw = memoryview(np.ascontiguousarray(matrix)).cast('B')
        checksum = sha256(shape)
        checksum.update(raw)
        with NamedTemporaryFile(dir=path.parent, prefix='grade-', suffix='.tmp', delete=False) as stream:
            temporary = Path(stream.name)
            stream.write(key)
            stream.write(checksum.digest())
            stream.write(shape)
            stream.write(raw)
        os.replace(temporary, path)
        maintain_cache_directory(path.parent, path, len(raw) + _WIDTH.size + 64, suffix='.bin',
                                 byte_limit=_FOLDER_BYTES, file_limit=_FOLDER_ENTRIES, temp_prefix='grade-')
    except OSError:
        pass  # Derived grading caches are optional.
    finally:
        if temporary is not None:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass


def cached_rule_vectors(root, identity, rule_name, kind, values, compute):
    if identity is None:
        return compute()
    folder = Path(root) / '.grade-references'
    slot = sha256(rule_name.encode()).hexdigest()
    path = folder / f'{kind}-{slot}.bin'
    if folder.is_symlink() or path.is_symlink():
        return compute()
    inputs = values
    if kind == 'image':
        inputs = []
        for image in values:
            pixels = np.ascontiguousarray(image)
            inputs.append((pixels.shape, pixels.dtype.str, sha256(pixels).hexdigest()))
    key = sha256(json.dumps(('legamer-grade-references-v1', identity, kind, inputs),
                            ensure_ascii=False, separators=(',', ':')).encode()).digest()
    dtype = np.dtype('<f4')
    matrix = _read_matrix(path, key, len(values), dtype)
    if matrix is None:
        matrix = compute()
        if len(matrix) == len(values):
            _write_matrix(path, key, matrix.astype(dtype, copy=False))
    return matrix


def _grade_input_recipe(replay, namespace, identity):
    try:
        decoder = Path(replay.ffmpeg).resolve(strict=True)
        eid = replay.episode_id
        checksums = replay._asset_checksums
        return (namespace, identity, video_tool_digest(decoder),
                checksums[f'videos/screen/{eid}.mp4'], checksums[f'frames/screen/{eid}.parquet'])
    except OSError:
        return None


def _recipe_key(recipe, *options):
    return sha256(json.dumps((*recipe, *options), separators=(',', ':')).encode()).digest()


def _grade_input_key(replay, namespace, identity, *options):
    recipe = _grade_input_recipe(replay, namespace, identity)
    return _recipe_key(recipe, *options) if recipe is not None else None


def cached_grade_inputs(replay, identity, stride, batch_size, inputs):
    recipe = None if identity is None else _grade_input_recipe(replay, 'legamer-grade-vectors-v1', identity)
    key = None if recipe is None else _recipe_key(recipe, stride, batch_size)
    frame_count = len(replay.frames)
    alternatives = None

    def denser(file_key):
        nonlocal alternatives
        if alternatives is None:
            alternatives = {}
            for divisor in range(1, min(isqrt(stride), frame_count - 1) + 1):
                if stride % divisor == 0:
                    for step in (divisor, stride // divisor):
                        if step < stride and step < frame_count:
                            alternatives[_recipe_key(recipe, step, 1)] = (
                                (frame_count + step - 1) // step, stride // step)
        return alternatives.get(file_key)

    # Multiple images can change numerical output and batch composition.
    yield from _cached_frame_matrix(replay, key, stride, inputs,
                                    denser=denser if batch_size == 1 and stride > 1 else None)


def cached_embedding_scores(replay, identity, stride, batch_size, references, scores):
    reference_ids = [(ref.shape, sha256(ref.astype('<f4', copy=False)).hexdigest()) for ref in references]
    key = _grade_input_key(replay, 'legamer-embedding-scores-v1', identity,
                           stride, batch_size, reference_ids, np.__version__)
    yield from _cached_frame_matrix(replay, key, stride, scores, folder_name='.grade-embedding-scores',
                                    width=len(references))


def _cached_frame_matrix(replay, key, stride, inputs, *, folder_name='.grade-embeddings', width=None, denser=None):
    if key is None:
        yield from inputs()
        return
    dtype = np.dtype('<f4')
    folder = replay.root / folder_name
    if folder.is_symlink():
        yield from inputs()
        return
    eid = replay.episode_id
    slots = [folder / f'{eid}.bin', *(folder / f'{eid}.{i}.bin' for i in range(1, _SCREEN_SLOTS))]
    slots = [path for path in slots if not path.is_symlink()]
    if not slots:
        yield from inputs()
        return
    count = (len(replay.frames) + stride - 1) // stride
    matrix = None
    for path in slots:
        matrix = _read_matrix(path, key, count, dtype, denser=denser)
        if matrix is not None and (width is None or matrix.shape[1] == width):
            break
        matrix = None
    if matrix is not None:
        yield from ((int(replay.frames[i]['available_ns']), vector)
                    for i, vector in zip(range(0, len(replay.frames), stride), matrix, strict=True))
        return

    matrix = None
    written = 0
    with closing(inputs()) as generated:
        for offset, (timestamp, vector) in enumerate(generated):
            if offset == 0 and count * vector.size * dtype.itemsize <= _MAX_BYTES:
                matrix = np.empty((count, vector.size), dtype=dtype)
            if matrix is not None:
                matrix[offset] = vector
                written += 1
            yield timestamp, vector
    if matrix is not None and written == count:
        oldest = None
        for path in slots:
            try:
                modified = path.stat().st_mtime_ns
            except FileNotFoundError:
                _write_matrix(path, key, matrix)
                break
            except OSError:
                continue
            if oldest is None or modified < oldest[0]:
                oldest = (modified, path)
        else:
            if oldest is not None:
                _write_matrix(oldest[1], key, matrix)


def cached_roi_scores(replay, identity, stride, detector, frames):
    folder = replay.root / '.grade-roi-scores'
    path = folder / f'{replay.episode_id}.bin'
    key = None
    if (identity is not None and not folder.is_symlink() and not path.is_symlink()
        and not any((base/'staging_manifest.json').is_file() for base in (replay.root, replay.root.parent))):
        key = _grade_input_key(replay, 'legamer-roi-frame-scores-v2', identity)
    frame_count = len(replay.frames)
    width = len(detector.templates)
    dtype = np.dtype('<f8')
    count = (frame_count + stride - 1) // stride
    if key is None or count * (width + 1) * dtype.itemsize > _MAX_BYTES:
        with closing(frames(range(0, frame_count, stride))) as sampled:
            for index, image in sampled:
                yield (int(replay.frames[index]['available_ns']),
                       np.fromiter(detector.scores(image), dtype=dtype, count=width))
        return

    requested = np.arange(0, frame_count, min(stride, frame_count), dtype=np.intp)
    saved = _read_matrix(path, key, None, dtype)
    if saved is None or saved.shape[1] != width + 1:
        saved = np.empty((0, width + 1), dtype=dtype)
    else:
        frame_ids = saved[:, 0]
        if (frame_ids[0] < 0 or frame_ids[-1] >= frame_count or np.any(frame_ids != np.floor(frame_ids))
            or np.any(frame_ids[1:] <= frame_ids[:-1])):
            saved = np.empty((0, width + 1), dtype=dtype)
    positions = np.searchsorted(saved[:, 0], requested)
    hit = positions < len(saved)
    hit[hit] = saved[positions[hit], 0] == requested[hit]

    if hit.all():
        for index, pos in zip(requested, positions, strict=True):
            yield int(replay.frames[int(index)]['available_ns']), saved[pos, 1:]
        return

    missing = len(requested) - np.count_nonzero(hit)
    added = None
    if (missing + len(saved)) * (width + 1) * dtype.itemsize <= _MAX_BYTES:
        added = np.empty((missing, width + 1), dtype=dtype)

    stored = 0
    with closing(frames(map(int, requested[~hit]))) as sampled:
        for cursor, index in enumerate(requested):
            if hit[cursor]:
                scores = saved[positions[cursor], 1:]
            else:
                frame_index, image = next(sampled)
                if frame_index != index:
                    raise ValueError('grading frame index mismatch')
                scores = np.fromiter(detector.scores(image), dtype=dtype, count=width)
                if added is not None:
                    added[stored, 0] = index
                    added[stored, 1:] = scores
                    stored += 1
            yield int(replay.frames[index]['available_ns']), scores
        next(sampled, None)  # Finish source verification before storing ROI scores.
    if added is not None and stored == missing:
        merged = np.concatenate((saved, added))
        _write_matrix(path, key, merged[np.argsort(merged[:, 0])])


def cached_grade_matches(replay, identity, rules, stride, batch_size, revision, scan):
    if identity is None:
        return scan()
    count = (len(replay.frames) + stride - 1) // stride
    if count < _MIN_GRADE_MATCH_SAMPLES:
        return scan()
    folder = replay.root / '.grade-matches'
    path = folder / f'{replay.episode_id}.bin'
    if (folder.is_symlink() or path.is_symlink()
        or any((base/'staging_manifest.json').is_file() for base in (replay.root, replay.root.parent))):
        return scan()
    implementation = revision()
    if implementation is None:
        return scan()
    rules_key = []
    for rule in rules:
        patches = []
        for image in rule.reference_patches:
            pixels = np.ascontiguousarray(image)
            patches.append((pixels.shape, pixels.dtype.str, sha256(pixels).hexdigest()))
        rules_key.append((rule.name, rule.prompts, patches, rule.threshold, rule.reward,
                          rule.outcome, rule.window_ms, rule.cooldown_ms))
    key = _grade_input_key(replay, 'legamer-grade-matches-v1', identity, stride, batch_size,
                           implementation, rules_key)
    if key is None:
        return scan()

    # The first row records the input count, including when there are no matches.
    dtype = np.dtype('<i8')
    matrix = _read_matrix(path, key, None, dtype)
    if matrix is not None and matrix.shape[1] == 2 and tuple(matrix[0]) == (count, -1):
        times, indices = matrix[1:].T
        if (np.all(times >= 0) and np.all(times[1:] >= times[:-1])
            and np.all((indices >= 0) & (indices < len(rules)))):
            return count, [tuple(row) for row in matrix[1:].tolist()]
    sampled, hits = scan()
    if sampled == count and (len(hits) + 1) * 2 * dtype.itemsize <= _MAX_BYTES:
        _write_matrix(path, key, np.asarray([(count, -1), *hits], dtype=dtype))
    return sampled, hits
