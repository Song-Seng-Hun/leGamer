"""Causal recorded screen + raw-input context for offline commentary teachers."""
from bisect import bisect_right
from collections import OrderedDict
from contextlib import ExitStack, closing, contextmanager, nullcontext
from functools import partial
from operator import itemgetter
from pathlib import Path
import base64,hashlib,io,json,sqlite3

from ..core.episode_id import validate_episode_id
from ..tools.stt_cache_limits import cache_page_limit, write_with_pressure
from .decoded_frame_disk_cache import DecodedFrameDiskCache, FRAME_BLOCK_SIZE
from .staging_asset_cache import archive_stamp

_FRAME_CACHE_BYTES = 32 * 1024 * 1024
_SOURCE_CACHE_SIZE = 2
_SCENE_CACHE_BYTES = 256 * 1024**2
_MAX_SCENE_PNG_BYTES = 1024 * 1024
_SCENE_WRITE_BATCH_BYTES = 4 * _MAX_SCENE_PNG_BYTES
_SCENE_WRITE_BATCH_ROWS = 16


def _video_signature(path):
    stamp = archive_stamp(path)
    if stamp is not None:
        return stamp
    try:
        stat = path.stat()
    except FileNotFoundError:
        return None
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


@contextmanager
def _scene_cache_rows(cache):
    with ExitStack() as stack:
        db = None

        def lookup(key):
            nonlocal db
            try:
                if db is None:
                    if not cache.is_file() or cache.is_symlink():
                        return None
                    db = stack.enter_context(closing(sqlite3.connect(cache.as_uri()+'?mode=ro', uri=True, timeout=.1)))
                with closing(db.execute('SELECT png, sha256 FROM scene_images_v1 WHERE key=? AND length(png)<=?',
                                        (key, _MAX_SCENE_PNG_BYTES))) as rows:
                    return rows.fetchone()
            except (OSError, sqlite3.Error):
                return None

        yield lookup


def _write_scene_rows(cache, rows):
    if cache.is_symlink():
        return
    rows = tuple(row for row in rows if len(row[1]) <= _MAX_SCENE_PNG_BYTES)
    if not rows:
        return
    try:
        cache.parent.mkdir(parents=True, exist_ok=True)
        with closing(sqlite3.connect(cache, timeout=.1)) as db:
            if not cache_page_limit(db, _SCENE_CACHE_BYTES):
                return
            with db:
                db.execute('CREATE TABLE IF NOT EXISTS scene_images_v1 ('
                           'key TEXT PRIMARY KEY, png BLOB NOT NULL, sha256 TEXT NOT NULL)')

            def save():
                db.executemany('INSERT OR REPLACE INTO scene_images_v1 SELECT ?, ?, ? '
                               'WHERE NOT EXISTS (SELECT 1 FROM scene_images_v1 '
                               'WHERE key=? AND sha256=? AND png=?)',
                               ((key, png, checksum, key, checksum, png) for key, png, checksum in rows))

            def evict():
                page_size, = db.execute('PRAGMA page_size').fetchone()
                needed = sum(len(png) + page_size for _, png, _ in rows) + page_size
                last = None
                with closing(db.execute('SELECT rowid, length(png) FROM scene_images_v1 ORDER BY rowid')) as entries:
                    for last, size in entries:
                        needed -= size
                        if needed <= 0:
                            break
                if last is not None:
                    db.execute('DELETE FROM scene_images_v1 WHERE rowid<=?', (last,))

            write_with_pressure(db, save, evict)
    except (OSError, sqlite3.Error):
        pass  # Derived image caching is optional.


class RecordedDialogueContext:
    """Only finalized recording assets, never evaluator outcomes or future input.

    Two screen observations within the preceding2s are packed in chronological
    order. The latest must be<=1s old. ReplayEnv verifies recorded asset hashes;
    no live capture, OS hooks, input execution or ML is used.
    """
    def __init__(self,dataset_root,*,scene_image_cache=None,frame_disk_cache=None):
        self.root = Path(dataset_root).resolve()
        self.scene_image_cache = Path(scene_image_cache).absolute() if scene_image_cache is not None else None
        self.frame_disk = (DecodedFrameDiskCache(frame_disk_cache, read_only=True)
                           if frame_disk_cache is not None else None)
        if (self.frame_disk is not None and self.scene_image_cache is not None
                and self.scene_image_cache.resolve() == self.frame_disk.path):
            raise ValueError('scene image and frame caches require distinct paths')
        self.sources = OrderedDict()
        self._video_signatures = {}
        self._cached_source = None
        self._frames = OrderedDict()

    def _indexed_context_frames(self, source, path, signature, indices):
        if _video_signature(path) != signature:
            raise ValueError('asset checksum/path mismatch')

        start, stop = indices[0], indices[-1] + 1
        if self._cached_source is source and self._frames:
            overlap_start = min(stop, max(start, next(iter(self._frames))))
            overlap_stop = max(overlap_start, min(stop, next(reversed(self._frames)) + 1))
        else:
            self._frames.clear()
            overlap_start = overlap_stop = start

        selected = []
        retained = OrderedDict()
        retained_bytes = 0
        # Retain the latest contiguous suffix, including intermediate checked
        # frames. A later request may select one of them as an endpoint.
        for lo, hi, reuse in (
            (start, overlap_start, False),
            (overlap_start, overlap_stop, True),
            (overlap_stop, stop, False),
        ):
            if lo == hi:
                continue
            images = (self._frames[index][1] for index in range(lo, hi)) if reuse else (
                source.iter_indexed_images(lo, hi)
            )
            with closing(images):
                for index, image in zip(range(lo, hi), images, strict=True):
                    checksum = source.frames[index]['decoded_image_sha256']
                    if reuse and checksum != self._frames[index][0]:
                        raise ValueError('decoded frame checksum mismatch')
                    if index in indices:
                        selected.append(image)
                    retained[index] = checksum, image
                    retained_bytes += image.nbytes
                    while retained_bytes > _FRAME_CACHE_BYTES:
                        _, (_, evicted) = retained.popitem(last=False)
                        retained_bytes -= evicted.nbytes

        if _video_signature(path) != signature:
            raise ValueError('asset checksum/path mismatch')
        self._cached_source = source
        self._frames = retained
        return selected

    def _disk_context_frames(self, source, path, signature, indices):
        if _video_signature(path) != signature:
            raise ValueError('asset checksum/path mismatch')
        disk = self.frame_disk
        starts = sorted({index // FRAME_BLOCK_SIZE * FRAME_BLOCK_SIZE for index in indices})
        if source.indexed_video:
            # Check the intermediate frames just as the indexed decoder does.
            starts = range(starts[0], starts[-1] + 1, FRAME_BLOCK_SIZE)
        selected = []
        with disk.read_session() as lookup:
            if not source.indexed_video:
                try:
                    key = disk.sequence_key(source)
                except OSError:
                    return None
                if not disk.sequence_verified(key, lookup=lookup):
                    return None
            for start in starts:
                stop = min(start + FRAME_BLOCK_SIZE, len(source.frames))
                block = disk.read(source, start, stop, lookup=lookup)
                if block is None:
                    return None
                selected.extend(block[index - start] for index in indices if start <= index < stop)
        if _video_signature(path) != signature:
            raise ValueError('asset checksum/path mismatch')
        return selected

    def _compose_png(self, source, path, signature, indices):
        from PIL import Image
        import numpy as np

        pixels_by_frame = (self._disk_context_frames(source, path, signature, indices)
                           if self.frame_disk is not None else None)
        if pixels_by_frame is None:
            if source.indexed_video:
                pixels_by_frame = self._indexed_context_frames(source, path, signature, indices)
            else:
                stop = indices[-1] + 1
                with closing(source.observations()) as observations:
                    pixels_by_frame = [obs.image for index, obs in zip(range(stop), observations)
                                       if index in indices]
        images = []
        for frame in pixels_by_frame:
            im = Image.fromarray(np.ascontiguousarray(frame.transpose(1,2,0)))
            im.thumbnail((384,384))
            images.append(im)
        canvas=Image.new('RGB',(sum(im.width for im in images),max(im.height for im in images)))
        x=0
        for im in images:canvas.paste(im,(x,0));x+=im.width
        stream=io.BytesIO();canvas.save(stream,format='PNG')
        return stream.getvalue()

    @contextmanager
    def read_session(self):
        cache = self.scene_image_cache
        if cache is None:
            yield self
            return
        pending = {}
        pending_bytes = 0

        def flush():
            nonlocal pending_bytes
            if pending:
                _write_scene_rows(cache, ((key, *value) for key, value in pending.items()))
                pending.clear()
                pending_bytes = 0

        def enqueue(key, pixels, checksum):
            nonlocal pending_bytes
            if pending_bytes + len(pixels) > _SCENE_WRITE_BATCH_BYTES:
                flush()
            pending[key] = pixels, checksum
            pending_bytes += len(pixels)
            if len(pending) >= _SCENE_WRITE_BATCH_ROWS:
                flush()

        with _scene_cache_rows(cache) as read:
            def lookup(key):
                return pending[key] if key in pending else read(key)

            try:
                yield partial(self, _png_lookup=lookup, _png_enqueue=enqueue)
            finally:
                flush()

    def _scene_png(self, source, path, signature, selected, *, png_lookup=None, png_enqueue=None):
        indices = [row['video_index'] for row in selected]
        cache = self.scene_image_cache
        if cache is None or cache.is_symlink():
            pixels = self._compose_png(source, path, signature, indices)
            return pixels, hashlib.sha256(pixels).hexdigest()

        from PIL import __version__, features

        if _video_signature(path) != signature:
            raise ValueError('asset checksum/path mismatch')
        eid = source.episode_id
        checksums = source._asset_checksums
        identity = ('dialogue-scene-png-v1', __version__, features.version_codec('zlib'),
                    checksums[f'videos/screen/{eid}.mp4'], checksums[f'frames/screen/{eid}.parquet'],
                    [(row['video_index'], row['decoded_image_sha256']) for row in selected])
        key = hashlib.sha256(json.dumps(identity, separators=(',', ':')).encode()).hexdigest()
        with (_scene_cache_rows(cache) if png_lookup is None else nullcontext(png_lookup)) as lookup:
            hit = lookup(key)
        if hit is not None:
            pixels, checksum = hit
            if isinstance(pixels, bytes) and hashlib.sha256(pixels).hexdigest() == checksum:
                if _video_signature(path) != signature:
                    raise ValueError('asset checksum/path mismatch')
                return pixels, checksum

        pixels = self._compose_png(source, path, signature, indices)
        if _video_signature(path) != signature:
            raise ValueError('asset checksum/path mismatch')
        checksum = hashlib.sha256(pixels).hexdigest()
        if len(pixels) <= _MAX_SCENE_PNG_BYTES:
            if png_enqueue is None:
                _write_scene_rows(cache, ((key, pixels, checksum),))
            else:
                png_enqueue(key, pixels, checksum)
        return pixels, checksum

    def __call__(self,episode_id,tick_ns,*,_png_lookup=None,_png_enqueue=None):
        from .replay import ReplayEnv
        if episode_id not in self.sources:
            validate_episode_id(episode_id)
            path = self.root / 'videos' / 'screen' / f'{episode_id}.mp4'
            signature = _video_signature(path)
            if episode_id in self._video_signatures and self._video_signatures[episode_id] != signature:
                raise ValueError('asset checksum/path mismatch')
            source = ReplayEnv(self.root, episode_id, _reuse_video_digest=True, _video_digest_read_only=True)
            if source.indexed_video or self.scene_image_cache is not None or self.frame_disk is not None:
                if _video_signature(path) != signature:
                    raise ValueError('asset checksum/path mismatch')
                self._video_signatures[episode_id] = signature
            self.sources[episode_id] = source, path, signature
            if len(self.sources) > _SOURCE_CACHE_SIZE:
                _, (evicted, _, _) = self.sources.popitem(last=False)
                if self._cached_source is evicted:
                    self._cached_source = None
                    self._frames.clear()
        else:
            self.sources.move_to_end(episode_id)
        source, path, signature = self.sources[episode_id]
        # Replay validates time order and capture/occurrence <= availability.
        window_start = tick_ns - 2_000_000_000
        frame_time = itemgetter('available_ns')
        latest = bisect_right(source.frames, tick_ns, key=frame_time) - 1
        if latest < 0 or tick_ns - frame_time(source.frames[latest]) > 1_000_000_000:
            return None
        last = source.frames[latest]
        earlier = bisect_right(source.frames, frame_time(last) - 500_000_000,
                               hi=latest, key=frame_time) - 1
        selected = [last]
        if earlier >= 0 and frame_time(source.frames[earlier]) >= window_start:
            selected.insert(0, source.frames[earlier])
        pixels, checksum = self._scene_png(source, path, signature, selected,
                                           png_lookup=_png_lookup, png_enqueue=_png_enqueue)
        recent_events, event_count = source._input_events_between(window_start, tick_ns, limit=128)
        actions = [
            dict(available_ns=e.available_ns, kind=e.kind, channel=e.channel,
                 value=None if e.kind == 'text' else e.value)
            for e in recent_events
        ]
        return dict(frame_times=[r['available_ns'] for r in selected],actions=actions,
                    action_events_total=event_count,actions_truncated=event_count>128,
                    image_sha256=checksum,
                    image_url='data:image/png;base64,'+base64.b64encode(pixels).decode('ascii'))
