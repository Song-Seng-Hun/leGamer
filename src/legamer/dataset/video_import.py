"""Bounded, torch-free offline video ingestion. Labels stay absent until offline IDM."""
from array import array
from contextlib import closing
from dataclasses import asdict
from ..core.action import MotionSpec
from ..core.action_registry import ACTION_WIRE_FORMAT, PHYSICAL_CHANNELS
from ..core.window_labels import action_label_config, label_config_id
from inspect import getsource
from pathlib import Path
from uuid import uuid4
import hashlib,json,math,os,shutil,subprocess
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from ..core.writer_lease import open_writer_lease
from ..core.schema import EpisodeMeta,FrameRecord
from ..core.atomic_json import write_json_atomic
from ..core.episode_id import validate_episode_id
from ..core.profiles import ActionProfile
from .mixed import aspect_fit_even,resolve_game_folder
from .recorder import EpisodeRecorder,digest
from .replay import _asset_path,_required_episode_assets,_verified_asset
from .episode_catalog import episode_catalog
from .scene_score_cache import SceneScoreCache
from .staging_asset_cache import archive_stamp
from .video_digests import video_asset_digest_session
from .video_digests import source_video_digest as _source_digest, video_tool_digest as _tool_digest
from . import video as video_module
from .video import ffmpeg_path,video_settings,MIN_PSNR_DB,_read_rgb_frame,_video_process


def _scene_difference(previous, frame):
    if previous is None:
        return np.float32(0)
    if frame.shape != previous.shape:
        return np.float32(np.inf)
    if (frame.dtype == previous.dtype == np.uint8
            and frame.flags.c_contiguous and previous.flags.c_contiguous):
        delta = np.subtract(frame, previous, dtype=np.int16)
        np.abs(delta, out=delta)
        # Convert only the difference to preserve the original FP32 reduction.
        return delta.astype(np.float32).mean()
    return np.abs(frame.astype(np.float32) - previous.astype(np.float32)).mean()


def _is_scene_cut(previous, frame, threshold):
    return _scene_difference(previous, frame) > threshold


def _split_before(cut, segment_length, max_frames):
    return cut or segment_length >= max_frames


def detect_scene_cuts(frames_rgb, *, mad_threshold=32.0, min_segment_frames=16):
    """Keep contiguous scenes of sufficient length; never merge across a hard cut.

    Short scenes/tails are omitted rather than leaking a cut into an IDM triplet.
    """
    if not math.isfinite(mad_threshold) or mad_threshold<0 or type(min_segment_frames) is not int or min_segment_frames<1:
        raise ValueError('invalid scene cut settings')
    segments=[];start=0;previous=None;n=0
    for n,frame in enumerate(frames_rgb,1):
        frame=np.asarray(frame)
        if _is_scene_cut(previous, frame, mad_threshold):
            if n-1-start>=min_segment_frames:segments.append((start,n-1))
            start=n-1
        previous=frame
    if n-start>=min_segment_frames:segments.append((start,n))
    return segments


class _VideoSegment(EpisodeRecorder):
    def __init__(self,root,*,ffmpeg,width,height,fps,profile,provenance,info_updates=None,
                 import_encoding_id=None, prior_import_root=None, prior_import_videos=None,
                 import_verifier_id=None, source_recipe=None):
        from types import SimpleNamespace
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.ffmpeg=ffmpeg;self.video=video_settings();self.episode_id=uuid4().hex
        self.max_frames=1200;self.frames=[];self.outcomes=[];self.raw=[]
        self._closed=False;self._committed=False;self._raw_fp=None;self._rgb_fp=None
        self._import_encoding_id = import_encoding_id
        self._prior_import_root = prior_import_root
        self._prior_import_videos = prior_import_videos
        self._import_verifier_id = import_verifier_id
        self._source_recipe = source_recipe
        self._verified_prior = None
        self._import_video_key = None
        self.import_video_reused = False
        self.import_verification_reused = False
        self._lock=self.root/'.writer.lock';self._lock_fd=open_writer_lease(self._lock)
        self.stage=self.root/'.pending'/self.episode_id
        self.env=SimpleNamespace(goal_text='');self.provenance=provenance;self.width=width;self.height=height;self.fps=fps
        self.meta=EpisodeMeta('video-import',self.episode_id,uuid4().hex,'unlabeled-video',0,'train','video_import',profile=profile)
        self.motion = MotionSpec('GAME_RAW_COUNTS', 'raw_count', (256., 256.), 'raw-counts:identity-v1') if profile == 'game_raw_counts' else MotionSpec()
        action_config = action_label_config(self.motion)
        self.info=dict(format='legamer-video-v1',schema_version='0.5',dataset_id='video-import',profile=profile,
                       action_format=ACTION_WIRE_FORMAT,compiler_config=action_config,compiler_config_id=label_config_id(action_config),
                       fps=fps,label_tick_hz=20,video_codec='h264',labeler_version='video-unlabeled-v1',quality_psnr_min=MIN_PSNR_DB,**self.video)
        if info_updates:self.info.update(info_updates)
        try:
            info=self.root/'meta/info.json'
            if info.exists() and json.loads(info.read_text(encoding='utf8'))!=self.info:raise ValueError('dataset schema/config mismatch')
            self._open_spools(newline=None)
        except BaseException:self.close();raise

    def append(self,image):
        payload = image.tobytes()
        self._rgb_fp.write(payload)
        self._append_frame_hash(hashlib.sha256(payload).hexdigest())

    def _append_frame_hash(self, raw_hash):
        i=len(self.frames);at=round(i*1_000_000_000/self.fps)
        row=asdict(FrameRecord(f'{self.episode_id}:f{i}',self.episode_id,'screen',i,at,at,self.episode_id,
                              width=self.width,height=self.height,profile=self.meta.profile))
        row.update(video_index=i,pts=i,time_base_num=1,time_base_den=self.fps,event_begin=0,event_stop=0,
                   raw_image_sha256=raw_hash,frame_height=self.height,frame_width=self.width,
                   client_width=self.width,client_height=self.height,cursor_u=0.,cursor_v=0.,cursor_visible=False,cursor_valid=False,goal_text='',env_frame_seq=i)
        self.frames.append(row);self.outcomes.append(dict(frame_id=row['frame_id'],task_done=False,state_json=None))

    def _signals(self):
        rows=[];frame=0
        for tick in range(self.frames[-1]['available_ns']//50_000_000+1):
            at=tick*50_000_000
            while frame+1<len(self.frames) and self.frames[frame+1]['available_ns']<=at:frame+=1
            rows.append(dict(episode_id=self.episode_id,tick_index=tick,decision_ns=at,labeler_version='video-unlabeled-v1',
                             frame_id=self.frames[frame]['frame_id'],raw_begin=0,raw_stop=0,held_before=[False]*len(PHYSICAL_CHANNELS),
                             action_format=ACTION_WIRE_FORMAT,input_state_known=False,supported=[False]*len(PHYSICAL_CHANNELS),loss_mask=False,unsupported_reason='video_unlabeled',action_json=None))
        return rows

    def _encode_cfr_video(self, video, frame_w, frame_h):
        if self._verified_prior is not None:
            if not _restore_cfr_video(video, self._verified_prior[:2]):
                raise ValueError('verified prior video changed during import')
            self._import_video_key = _cfr_video_key(
                self, ('video-import-scene-cfr-v1', self.provenance['source_start_frame']),
                self._import_encoding_id, frame_w, frame_h)
            self.import_video_reused = True
            return
        if self._import_encoding_id is not None:
            scope = ('video-import-scene-cfr-v1', self.provenance['source_start_frame'])
            self._import_video_key = _cfr_video_key(self, scope, self._import_encoding_id, frame_w, frame_h)
            candidate = self._prior_import_videos.get(self._import_video_key)
            self.import_video_reused = candidate is not None and _restore_cfr_video(video, candidate[:2])
            if self.import_video_reused:
                return
        super()._encode_cfr_video(video, frame_w, frame_h)

    def _verify_video(self, video, frame_w, frame_h, pts=None):
        if self._verified_prior is not None:
            self.import_verification_reused = True
            return
        if self.import_video_reused and pts is None:
            self.import_verification_reused = _reuse_cfr_verification(
                self, self._prior_import_root, self._prior_import_videos[self._import_video_key],
                self._import_verifier_id, frame_w, frame_h,
            )
            if self.import_verification_reused:
                return
        super()._verify_video(video, frame_w, frame_h, pts)

    def _marker_fields(self):
        fields = dict(source_kind='video_import', video_import_json=json.dumps(self.provenance))
        if self._import_video_key is not None:
            fields['video_import_video_key'] = self._import_video_key
            fields['video_import_verifier_id'] = self._import_verifier_id
        if self._source_recipe is not None:
            fields['video_import_source_recipe'] = self._source_recipe
        return fields


def _decoded_video(path,exe,width,height,fps,*,ranges=None):
    filters = f'fps={fps},scale={width}:{height}'
    if ranges is not None:
        selected = '+'.join(f'between(n,{start},{stop-1})' for start, stop in ranges)
        filters += f",select='{selected}'"
    args = [exe,'-hide_banner','-loglevel','error','-nostdin','-threads','1','-i',str(path),
            '-vf',filters,'-an']
    if ranges is not None:
        args += ['-fps_mode','passthrough']
    args += ['-f','rawvideo','-pix_fmt','rgb24','-threads','1','pipe:1']
    with _video_process(args) as process:
        while (frame := _read_rgb_frame(process.stdout, width, height, truncated='truncated source video frame')) is not None:
            yield frame.copy()
        if process.wait(timeout=30):
            raise RuntimeError('source video decoding failed')


def _file_stamp(path):
    stat = path.stat()
    return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns


def _source_stamp(path):
    return archive_stamp(path) or _file_stamp(path)


def _receipt_checksum(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(',', ':'), allow_nan=False).encode()).hexdigest()


def _cfr_encoding_id(ffmpeg):
    tool = Path(ffmpeg).resolve()
    return _tool_digest(tool), digest(video_module.__file__)


def _cfr_video_key(segment, namespace, encoding_id, width, height):
    # CFR timestamps are determined by frame order and FPS.
    return _receipt_checksum((
        namespace, encoding_id, width, height, segment.fps, segment.video,
        [row['raw_image_sha256'] for row in segment.frames],
    ))


def _previous_cfr_videos(root, key_field, source_kinds, *, verification_field=None,
                         source_recipe=None, source_ranges=None):
    videos = {}
    with episode_catalog(root) as catalog:
        for path in sorted((root/'meta'/'episodes').glob('*.parquet')):
            try:
                if path.resolve() != path:
                    continue
                marker = catalog.read(path)
                key = marker.get(key_field)
                if not key or marker.get('source_kind') not in source_kinds:
                    continue
                relative = f'videos/screen/{path.stem}.mp4'
                assets = json.loads(marker['assets_json'])
                candidate = (_asset_path(root, relative), assets[relative])
                if verification_field is not None:
                    frames = f'frames/screen/{path.stem}.parquet'
                    candidate += (marker.get(verification_field), frames, assets.get(frames))
                videos.setdefault(key, candidate)
                if source_ranges is not None and marker.get('video_import_source_recipe') == source_recipe:
                    start = json.loads(marker['video_import_json'])['source_start_frame']
                    count = marker['frame_count']
                    if type(start) is int and start >= 0 and type(count) is int and count > 0:
                        source_ranges.setdefault((start, start+count), candidate)
            except (OSError, ValueError, KeyError, TypeError):
                continue
    return videos


def _restore_cfr_video(video, candidate):
    if candidate is None:
        return False
    previous, checksum = candidate
    try:
        shutil.copyfile(previous, video)
        if digest(video) == checksum:
            return True
    except OSError:
        pass
    video.unlink(missing_ok=True)
    return False


# Bound the metadata retained while planning source decode ranges.
_PRIOR_FRAME_ROW_BUDGET = 16_384
_VERIFIED_FRAME_FIELDS = ('video_index', 'raw_image_sha256', 'decoded_image_sha256', 'psnr_db', 'mae')


def _verification_id():
    from ..capture import native_vision
    from . import recorder

    # Include the exact native binary when present. The video recipe already
    # includes the FFmpeg binary and video.py, including decode and quality gates.
    dll = native_vision.DLL_PATH
    return _receipt_checksum((
        'lumine2-verified-frames-v1', digest(recorder.__file__), digest(native_vision.__file__),
        digest(dll) if dll.is_file() else None, np.__version__,
        os.environ.get('LEGAMER_NO_NATIVE_VISION'), os.environ.get('LEGAMER_NO_RUST_RT'),
    ))


def _verified_prior_frame_rows(prior_root, candidate, verifier_id, count):
    _, _, prior_verifier, path, checksum = candidate
    if prior_verifier != verifier_id or not checksum:
        return None
    try:
        content = _verified_asset(prior_root, path, checksum)
        table = pq.read_table(pa.BufferReader(content), columns=list(_VERIFIED_FRAME_FIELDS))
        if table.num_rows != count:
            return None
        rows = table.to_pylist()
    except (OSError, ValueError, pa.ArrowException):
        return None
    for index, row in enumerate(rows):
        hashes = row['raw_image_sha256'], row['decoded_image_sha256']
        psnr, mae = row['psnr_db'], row['mae']
        if (row['video_index'] != index
            or any(not isinstance(value, str) or len(value) != 64
                   or any(c not in '0123456789abcdef' for c in value) for value in hashes)
            or type(mae) not in (float, int) or not 0 <= mae <= 255
            or (psnr is None and mae != 0)
            or (psnr is not None and (type(psnr) not in (float, int)
                                     or not math.isfinite(psnr) or psnr < MIN_PSNR_DB))):
            return None
    return rows


def _reuse_cfr_verification(segment, prior_root, candidate, verifier_id, frame_w, frame_h):
    rows = _verified_prior_frame_rows(prior_root, candidate, verifier_id, len(segment.frames))
    if rows is None or any(row['raw_image_sha256'] != frame['raw_image_sha256']
                           for row, frame in zip(rows, segment.frames, strict=True)):
        return False
    frame_bytes = frame_h * frame_w * 3
    with segment.rgb.open('rb') as spool:
        for row in rows:
            payload = spool.read(frame_bytes)
            if len(payload) != frame_bytes or hashlib.sha256(payload).hexdigest() != row['raw_image_sha256']:
                raise ValueError('raw spool checksum mismatch')
        if spool.read(1):
            raise ValueError('raw frame count mismatch')
    for frame, row in zip(segment.frames, rows, strict=True):
        frame.update((field, row[field]) for field in _VERIFIED_FRAME_FIELDS[2:])
    return True


def _completed_import(root, receipt, key):
    try:
        record = json.loads(receipt.read_bytes())
        body = record['body']
        result = body['result']
        markers = body['markers']
        episodes = result['episodes']
        if (record['sha256'] != _receipt_checksum(body) or body.get('key') != key
            or result.get('root') != str(root) or not isinstance(episodes,list) or not episodes
            or not isinstance(markers,dict) or set(episodes) != set(markers) or len(episodes) != len(markers)):
            raise ValueError('invalid receipt')
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError('invalid video import receipt') from None

    try:
        if digest(_asset_path(root,'meta/info.json')) != body['dataset_sha256']:
            raise ValueError('changed dataset profile')
        with video_asset_digest_session() as asset_digest, episode_catalog(root) as catalog:
            for eid in episodes:
                validate_episode_id(eid)
                marker_path = _asset_path(root, f'meta/episodes/{eid}.parquet')
                expected_marker = markers[eid]
                if not isinstance(expected_marker, str):
                    raise ValueError('invalid episode marker digest')
                marker, _ = catalog.read_with_digest(marker_path, expected_digest=expected_marker)
                assets = json.loads(marker['assets_json'])
                if set(assets) != _required_episode_assets(eid):
                    raise ValueError('invalid asset manifest')
                for relative, expected in assets.items():
                    if asset_digest(_asset_path(root, relative)) != expected:
                        raise ValueError('changed episode asset')
    except (OSError, ValueError, KeyError, TypeError):
        raise ValueError('completed video import has missing or changed outputs') from None
    return {'video_reuse_hits': 0, 'video_verification_hits': 0, **result}


def _sampling_fps(fps, frame_stack):
    if frame_stack not in (1,4):raise ValueError('frame_stack must be1 or4')
    fps=(20 if frame_stack==4 else 10) if fps is None else fps
    if frame_stack==4 and fps!=20:raise ValueError('temporal4 video extraction requires20Hz')
    if type(fps) is not int or not 1<=fps<=120:raise ValueError('invalid video sampling rate')
    return fps


def _segment_budget(min_frames, max_frames):
    if type(min_frames) is not int or min_frames < 1 or type(max_frames) is not int or max_frames < min_frames:
        raise ValueError('invalid video segment budget')


def _probe_geometry(source, probe, max_long_side):
    result = subprocess.run([str(probe),'-v','error','-select_streams','v:0','-show_entries','stream=width,height',
                             '-of','json',str(source)],capture_output=True,check=True,timeout=30)
    geometry = json.loads(result.stdout)['streams'][0]
    return aspect_fit_even(int(geometry['width']),int(geometry['height']),max_long_side)


def _scene_scores(source, exe, width, height, fps):
    previous = None
    with closing(_decoded_video(source, exe, width, height, fps)) as frames:
        for frame in frames:
            yield _scene_difference(previous, frame)
            previous = frame


def _preview_scene_ranges(scores, threshold, min_frames, max_frames):
    start = dropped = 0
    segments, cuts = [], []
    for index, score in enumerate(scores):
        length = index - start
        cut = score > threshold
        if cut:
            cuts.append(index)
        if _split_before(cut, length, max_frames):
            if length >= min_frames:
                segments.append([start, index])
            else:
                dropped += length
            start = index
    if len(scores) - start >= min_frames:
        segments.append([start, len(scores)])
    else:
        dropped += len(scores) - start
    return dict(cut_threshold=threshold, scene_cut_frames=cuts, segments=segments, dropped_frames=dropped)


def _scene_score_key(source_hash, max_long_side, fps, tool_hashes):
    try:
        score_recipe = tuple(getsource(function) for function in (
            _sampling_fps, _probe_geometry, aspect_fit_even, _decoded_video,
            _video_process, _read_rgb_frame, _scene_scores, _scene_difference,
        ))
    except (OSError, TypeError):
        return None
    return _receipt_checksum(('video-preview-mad-v2', source_hash, max_long_side, fps,
                              np.__version__, score_recipe, *tool_hashes))


def preview_video_cuts(video_path, *, max_long_side=768, fps=None, frame_stack=1,
                       cut_thresholds=(32.0,), min_segment_frames=16, max_segment_frames=1200,
                       scene_cache=None, ffmpeg=None):
    """Preview half-open frame ranges from one scan, without publishing episodes."""
    fps = _sampling_fps(fps, frame_stack)
    _segment_budget(min_segment_frames, max_segment_frames)
    thresholds = tuple(cut_thresholds)
    if not thresholds or any(not math.isfinite(t) or t < 0 for t in thresholds):
        raise ValueError('invalid cut threshold')
    source = Path(video_path).resolve(strict=True)
    if not source.is_file():
        raise FileNotFoundError(source)
    exe = ffmpeg_path(ffmpeg)
    probe = Path(exe).with_name('ffprobe'+Path(exe).suffix).resolve(strict=True)
    initial = _source_stamp(source)
    cache = SceneScoreCache(scene_cache, source) if scene_cache is not None else None
    key = (_scene_score_key(_source_digest(source), max_long_side, fps,
                            (_tool_digest(Path(exe).resolve()), _tool_digest(probe)))
           if cache is not None else None)
    hit = cache.read(key, max_long_side=max_long_side) if key is not None else None
    if hit is None:
        width, height = _probe_geometry(source, probe, max_long_side)
        scores = np.fromiter(_scene_scores(source, exe, width, height, fps), dtype=np.float32)
    else:
        width, height, scores = hit
    if _source_stamp(source) != initial:
        raise ValueError('source video changed during preview')
    if key is not None and hit is None and len(scores):
        cache.write(key, width, height, scores)
    return dict(width=width, height=height, fps=fps, source_frames=len(scores), cache_hit=hit is not None,
                min_segment_frames=min_segment_frames, max_segment_frames=max_segment_frames,
                previews=[_preview_scene_ranges(scores, t, min_segment_frames, max_segment_frames)
                          for t in thresholds])


def import_video_to_episodes(video_path,output_root,*,game_name,max_long_side=768,fps=None,cut_threshold=32.0,
                             min_segment_frames=16,max_segment_frames=1200,profile='ui_client_px',ffmpeg=None,frame_stack=1,
                             reuse_video_from=None,scene_cache=None):
    """Decode incrementally, spool each scene on disk, publish marker only after verification.

    Source time is retained in provenance; episode-local ns/20Hz decision ticks restart
    at each cut. Tiny scenes/tails are counted and dropped, never joined across a cut.
    """
    fps=_sampling_fps(fps,frame_stack)
    _segment_budget(min_segment_frames,max_segment_frames)
    source=Path(video_path).resolve()
    if not source.is_file():raise FileNotFoundError(source)
    ActionProfile(profile)
    if not math.isfinite(cut_threshold) or cut_threshold<0:raise ValueError('invalid cut threshold')
    exe=ffmpeg_path(ffmpeg);probe=Path(exe).with_name('ffprobe'+Path(exe).suffix)
    if not probe.is_file():raise RuntimeError('ffprobe must be available beside FFmpeg')
    initial = _source_stamp(source)
    source_hash = _source_digest(source)
    if _source_stamp(source) != initial:
        raise ValueError('source video changed during import')
    root=resolve_game_folder(output_root,game_name)
    root=root.resolve()
    prior = None
    if reuse_video_from is not None:
        prior = Path(reuse_video_from).resolve(strict=True)
        if not prior.is_dir() or prior.is_relative_to(root) or root.is_relative_to(prior):
            raise ValueError('previous video import must be a separate game directory')
    receipt_dir = root/'meta'/'video-imports-v1'
    if receipt_dir.resolve() != receipt_dir:
        raise ValueError('video import receipts must stay inside the dataset')
    tools = (Path(exe).resolve(), probe.resolve())
    tool_hashes = [_tool_digest(tool) for tool in tools]
    score_cache = SceneScoreCache(scene_cache, source) if scene_cache is not None else None
    # Bump the recipe when sampling, segmentation or publication semantics change.
    key = _receipt_checksum((
        'video-import-v1', str(source), source_hash, max_long_side, fps, cut_threshold,
        min_segment_frames, max_segment_frames, profile, frame_stack, video_settings(),
        tool_hashes,
    ))
    receipt = receipt_dir/f'{key}.json'
    if receipt.is_symlink():
        raise ValueError('regular video import receipt required')
    if receipt.is_file():
        result = _completed_import(root, receipt, key)
        if _source_stamp(source) != initial:
            raise ValueError('source video changed during import')
        return result

    encoding_id = _cfr_encoding_id(exe)
    verifier_id = _verification_id()
    score_key = _scene_score_key(source_hash, max_long_side, fps, tool_hashes)
    source_recipe = _receipt_checksum((score_key, encoding_id, video_settings())) if score_key else None
    prior_ranges = {}
    prior_videos = (_previous_cfr_videos(prior, 'video_import_video_key', ('video_import',),
                                        verification_field='video_import_verifier_id',
                                        source_recipe=source_recipe,
                                        source_ranges=prior_ranges if source_recipe else None)
                    if prior is not None else {})
    score_hit = (score_cache.read(score_key, max_long_side=max_long_side)
                 if score_cache is not None and score_key is not None else None)
    if score_hit is None:
        w, h = _probe_geometry(source, probe, max_long_side)
        scores = ()
    else:
        w, h, scores = score_hit
    collected = array('f') if score_cache is not None and score_key is not None and score_hit is None else None
    episodes=[];pending=[];segment=None;previous=None;start=0;dropped=0;count=0
    video_reuse_hits = video_verification_hits = 0
    def flush():
        nonlocal segment, pending, dropped, video_reuse_hits, video_verification_hits
        if segment is not None:
            episodes.append(segment.finalize())
            video_reuse_hits += int(segment.import_video_reused)
            video_verification_hits += int(segment.import_verification_reused)
            segment = None
        else:
            dropped += len(pending)
        pending = []
    def create_segment(first):
        return _VideoSegment(root,ffmpeg=exe,width=w,height=h,fps=fps,profile=profile,
                             provenance=dict(source_path=str(source),source_sha256=source_hash,
                                             source_start_frame=first,sampled_fps=fps),
                             info_updates=dict(frame_stack=4,frame_period_ns=50_000_000) if frame_stack==4 else None,
                             import_encoding_id=encoding_id, prior_import_root=prior,
                             prior_import_videos=prior_videos, import_verifier_id=verifier_id,
                             source_recipe=source_recipe)

    planned = reusable = None
    if score_hit is not None and prior_ranges:
        planned = _preview_scene_ranges(scores, cut_threshold, min_segment_frames, max_segment_frames)
        reusable = {}
        row_budget = _PRIOR_FRAME_ROW_BUDGET
        for first, stop in planned['segments']:
            candidate = prior_ranges.get((first, stop))
            if candidate is None:
                continue
            rows = _verified_prior_frame_rows(prior, candidate, verifier_id, stop-first)
            if rows is None:
                continue
            video, checksum = candidate[:2]
            try:
                if digest(video) == checksum:
                    if len(rows) <= row_budget:
                        reusable[first, stop] = candidate, rows
                        row_budget -= len(rows)
                    else:
                        reusable[first, stop] = candidate, None
            except OSError:
                pass
        rows = None
        misses = [period for period in planned['segments'] if tuple(period) not in reusable]
        # Keep the FFmpeg filter comfortably inside the Windows command-line limit.
        if len(misses) > 64:
            reusable = None

    if reusable:
        count, dropped = len(scores), planned['dropped_frames']
        frames = _decoded_video(source, exe, w, h, fps, ranges=misses) if misses else None
        try:
            for first, stop in planned['segments']:
                segment = create_segment(first)
                verified = reusable.pop((first, stop), None)
                if verified is None:
                    for _ in range(first, stop):
                        image = next(frames, None)
                        if image is None:
                            raise ValueError('filtered source frame count mismatch')
                        segment.append(image)
                else:
                    candidate, rows = verified
                    if rows is None:
                        rows = _verified_prior_frame_rows(prior, candidate, verifier_id, stop-first)
                    if rows is None:
                        raise ValueError('verified prior frames changed during import')
                    for row in rows:
                        segment._append_frame_hash(row['raw_image_sha256'])
                        segment.frames[-1].update((field, row[field]) for field in _VERIFIED_FRAME_FIELDS[2:])
                    segment._verified_prior = candidate
                flush()
            if frames is not None and next(frames, None) is not None:
                raise ValueError('filtered source frame count mismatch')
        finally:
            if frames is not None:
                frames.close()
            if segment is not None:
                segment.close()
    else:
        frames = _decoded_video(source,exe,w,h,fps)
        try:
            for index,image in enumerate(frames):
                count=index+1
                if index < len(scores):
                    cut = scores[index] > cut_threshold
                elif collected is not None:
                    score = _scene_difference(previous, image)
                    cut = score > cut_threshold
                    if len(collected) < score_cache.MAX_SCORES:
                        collected.append(score)
                    else:
                        collected = None  # The whole sequence must fit in one entry.
                else:
                    cut = _is_scene_cut(previous, image, cut_threshold)
                if _split_before(cut, index-start, max_segment_frames):
                    flush();start=index
                if segment is None:
                    pending.append(image)
                    if len(pending)>=min_segment_frames:
                        segment = create_segment(start)
                        for frame in pending:segment.append(frame)
                        pending=[]
                else:segment.append(image)
                previous=image
            flush()
        finally:
            try:
                frames.close()
            finally:
                if segment is not None:segment.close()
    if not episodes:raise ValueError('no source scene met min_segment_frames')
    if _source_stamp(source) != initial:
        raise ValueError('source video changed during import')
    if collected:
        score_cache.write(score_key, w, h, np.asarray(collected, dtype=np.float32))
    result = dict(root=str(root),episodes=episodes,source_frames=count,dropped_frames=dropped,width=w,height=h,fps=fps,
                  video_reuse_hits=video_reuse_hits, video_verification_hits=video_verification_hits)
    body = dict(key=key, result=result, dataset_sha256=digest(root/'meta/info.json'), markers={
        eid:digest(root/'meta'/'episodes'/f'{eid}.parquet') for eid in episodes
    })
    try:
        receipt_dir.mkdir(parents=True, exist_ok=True)
        write_json_atomic(receipt, dict(body=body, sha256=_receipt_checksum(body)))
    except OSError:
        pass  # Committed episodes are valid even when the derived receipt cannot be written.
    return result


def download_video_url(url,dest_dir,*,yt_dlp=None,max_height=720):
    """Explicit optional download; no shell, playlist, credential or browser extraction."""
    from urllib.parse import urlsplit
    if urlsplit(url).scheme not in ('https','http'):raise ValueError('HTTP(S) URL required')
    if type(max_height) is not int or max_height<16:raise ValueError('invalid download height')
    exe=yt_dlp or shutil.which('yt-dlp')
    if not exe:raise RuntimeError('optional yt-dlp is not installed')
    folder=Path(dest_dir);folder.mkdir(parents=True,exist_ok=True);stem=uuid4().hex
    result=subprocess.run([str(exe),'--no-playlist','--no-overwrites','--no-progress','-f',f'bestvideo[height<={max_height}]/best[height<={max_height}]',
                           '-o',str(folder/(stem+'.%(ext)s')),'--print','after_move:filepath','--',url],capture_output=True,text=True,check=True)
    paths=[Path(p) for p in result.stdout.splitlines() if Path(p).is_file()]
    if len(paths)!=1 or paths[0].resolve().parent!=folder.resolve():raise RuntimeError('download did not return one local video')
    return paths[0]
