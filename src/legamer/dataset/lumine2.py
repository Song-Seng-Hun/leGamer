"""Bounded offline Lumine2 import; raw device counts never become client pixels."""
from contextlib import contextmanager
from dataclasses import asdict, replace
from pathlib import Path, PurePosixPath
from tempfile import TemporaryDirectory
import hashlib
import json
import math
import os
import shutil
import subprocess
import tarfile

from ..core.codec import CHANNELS, RawEvent, compile_raw_events, ActionStep
from ..core.schema import RawInputEvent
from .mixed import aspect_fit_even, resolve_game_folder, is_active_action
from .recorder import digest
from .replay import _episode_markers
from .video import ffmpeg_path, _read_rgb_frame, _video_process
from .video_import import _VideoSegment

PROFILE = 'game_raw_counts'
LABELER = 'lumine2-raw-v1'
TICK = 50_000_000
# Windows VK identities, independent of the local keyboard layout/Win32 hooks.
VK = {**{ord(c): c for c in 'ABCDEFGHIJKLMNOPQRSTUVWXYZ0123456789'},
      **dict(zip(range(0x70, 0x74), ('F1', 'F2', 'F3', 'F4'))),
      0x25:'Left', 0x27:'Right', 0x26:'Up', 0x28:'Down', 0x20:'Space',
      0x0D:'Enter', 0x09:'Tab', 0x1B:'Esc', 0x08:'Backspace', 0x2E:'Delete',
      0x24:'Home', 0x23:'End', 0x21:'PageUp', 0x22:'PageDown',
      0xA0:'LShift', 0xA1:'RShift', 0xA2:'LCtrl', 0xA3:'RCtrl', 0xA4:'LAlt', 0xA5:'RAlt'}
BUTTONS = {'Left':'LMB', 'Right':'RMB', 'Middle':'MMB'}


def read_events(path):
    """One JSON line at a time. Reject decreasing clocks; preserve equal-time order."""
    previous = -1
    with Path(path).open(encoding='utf-8-sig') as stream:
        for number, line in enumerate(stream, 1):
            if not line.strip():
                continue
            event = json.loads(line)
            if not isinstance(event, dict):
                raise ValueError(f'event {number}: object required')
            time = event.get('time')
            if type(time) not in (int, float) or not math.isfinite(time) or time < 0:
                raise ValueError(f'event {number}: invalid milliseconds')
            if time >= (2**63)/1_000_000:
                raise ValueError(f'event {number}: overflowing clock')
            at = round(time * 1_000_000)
            if not previous <= at < 2**63:
                raise ValueError(f'event {number}: decreasing/overflowing clock')
            previous = at
            kind = event.get('type')
            if type(kind) is not int or kind not in range(7):
                raise ValueError(f'event {number}: invalid type')
            names = ('keyCode',) if kind in (0, 1) else ('mouseX', 'mouseY') if kind in (2, 3) else ('mouseY',) if kind == 6 else ()
            if any(type(event.get(name)) is not int for name in names):
                raise ValueError(f'event {number}: integer payload required')
            if kind in (4, 5) and event.get('mouseButton') not in BUTTONS:
                raise ValueError(f'event {number}: unsupported mouse button')
            yield at, event


def _pairs(source):
    """Index TAR headers only; reject unsafe entries before opening any payload."""
    if source.suffix.lower() == '.tar':
        with tarfile.open(source, 'r:') as archive:
            members = {}
            seen = set()
            for member in archive:
                name = member.name
                path = PurePosixPath(name)
                if (not name or path.is_absolute() or '..' in path.parts or '\\' in name
                        or ':' in name or any(p.endswith((' ', '.')) for p in path.parts)
                        or not (member.isfile() or member.isdir())):
                    raise ValueError('unsafe TAR member: ' + name)
                if name.casefold() in seen:
                    raise ValueError('duplicate TAR member: ' + name)
                seen.add(name.casefold())
                if member.isfile():
                    members[name] = member
            keys = sorted({n[:-4] for n in members if n.endswith('.mp4')} |
                          {n[:-18] for n in members if n.endswith('.macroEvents.jsonl')})
            for key in keys:
                video, events = key + '.mp4', key + '.macroEvents.jsonl'
                if video not in members or events not in members:
                    raise ValueError('missing Lumine2 pair: ' + key)
                yield key, members[video], members[events]
    else:
        videos = {p.relative_to(source).as_posix()[:-4]: p for p in source.rglob('*.mp4')}
        labels = {p.relative_to(source).as_posix()[:-18]: p for p in source.rglob('*.macroEvents.jsonl')}
        for key in sorted(videos.keys() | labels.keys()):
            if key not in videos or key not in labels:
                raise ValueError('missing Lumine2 pair: ' + key)
            if any(not p.resolve().is_relative_to(source) or p.is_symlink() for p in (videos[key], labels[key])):
                raise ValueError('linked source pair')
            yield key, videos[key], labels[key]


@contextmanager
def _local_pair(source, video, events, output):
    if isinstance(video, Path):
        yield video, events
        return
    temporary = output / '.tmp_lumine2'
    if not temporary.resolve().is_relative_to(output.resolve()):
        raise ValueError('temporary directory escaped output')
    temporary.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=temporary, prefix='clip-') as folder, tarfile.open(source, 'r:') as archive:
        paths = []
        for member, name in ((video, 'clip.mp4'), (events, 'events.jsonl')):
            path = Path(folder) / name
            with archive.extractfile(member) as reader, path.open('xb') as writer:
                shutil.copyfileobj(reader, writer, length=1024*1024)
            paths.append(path)
        yield tuple(paths)


class _LumineSegment(_VideoSegment):
    def __init__(self, root, *, ffmpeg, width, height, provenance, labels):
        super().__init__(root, ffmpeg=ffmpeg, width=width, height=height, fps=20,
                         profile=PROFILE, provenance=provenance, info_updates=dict(
                             source_kind='lumine2_import', supervised_input_enabled=True,
                             format='legamer-lumine2-v1', dataset_id='lumine2',
                             labeler_version=LABELER, source_license='CC-BY-4.0',
                             source_url='https://huggingface.co/datasets/LumineResearch/Lumine2-data'))
        self.labels = labels
        self.meta = replace(self.meta, dataset_id='lumine2', task_id='lumine2')

    def _signals(self):
        # Terminal boundary frame is context/coverage only, never a fabricated idle label.
        rows = self.labels + [dict(tick_index=len(self.labels), decision_ns=len(self.labels)*TICK,
                                   held_before=list(self.end_held), input_state_known=True,
                                   supported=[True]*63, loss_mask=False,
                                   unsupported_reason='terminal_boundary', action_json=None,
                                   raw_begin=len(self.raw), raw_stop=len(self.raw))]
        for row in rows:
            row.update(episode_id=self.episode_id, labeler_version=LABELER,
                       frame_id=self.frames[row['tick_index']]['frame_id'])
        return rows

    def _marker_fields(self):
        stats = dict(ticks=len(self.labels), masked=sum(not r['loss_mask'] for r in self.labels),
                     unmapped_vk_count=sum(r.kind=='unsupported' and isinstance(r.value,dict) and
                                           'keyCode' in r.value for r in self.raw))
        return dict(source_kind='lumine2_import', lumine2_json=json.dumps(dict(self.provenance, stats=stats)))


def _decode_causal(path, exe, width, height, frames):
    """Sample source frames at or before 20Hz ticks (no future-looking fps filter)."""
    probe = str(Path(exe).with_name('ffprobe'+Path(exe).suffix))
    probe_args = [probe,'-v','error','-select_streams','v:0','-show_entries',
                  'frame=best_effort_timestamp_time:frame_side_data=',
                  '-of','default=noprint_wrappers=1:nokey=1',str(path)]
    decode_args = [exe,'-hide_banner','-loglevel','error','-nostdin','-threads','1',
                   '-i',str(path),'-map','0:v:0','-vf',f'scale={width}:{height}',
                   '-fps_mode','passthrough','-an','-f','rawvideo','-pix_fmt','rgb24',
                   '-threads','1','pipe:1']
    previous = None; tick = 0; last_ns = -1; origin = None
    with _video_process(probe_args, text=True) as times, _video_process(decode_args) as decoder:
        for line in times.stdout:
            if not line.strip():continue
            timestamp = float(line.strip())
            if not math.isfinite(timestamp):raise ValueError('invalid video PTS')
            if origin is None:origin=timestamp
            at = round((timestamp-origin)*1_000_000_000)
            if at < last_ns:
                raise ValueError('non-monotonic video PTS')
            last_ns = at
            frame = _read_rgb_frame(decoder.stdout, width, height, truncated='truncated decoded source')
            if frame is None:
                raise ValueError('truncated decoded source')
            while tick < frames and tick*TICK < at and previous is not None:
                yield previous
                tick += 1
            if tick >= frames:
                return
            previous = frame.copy()
            if at == tick*TICK:
                yield previous
                tick += 1
        if times.wait(timeout=30) or decoder.wait(timeout=30):raise RuntimeError('video decode failed')
        if previous is not None:
            while tick < frames:
                yield previous
                tick += 1


def _committed_segments(root):
    clips = {}
    for eid, marker in _episode_markers(root):
        provenance = json.loads(marker.get('lumine2_json') or '{}')
        if 'clip_id' in provenance:
            clips.setdefault(provenance['clip_id'], {})[provenance['start_tick']] = eid
    return clips


def _convert_clip(video, event_path, root, exe, provenance, segment_ticks, max_seconds, existing):
    probe = Path(exe).with_name('ffprobe' + Path(exe).suffix)
    result = subprocess.run([str(probe), '-v', 'error', '-select_streams', 'v:0', '-show_entries',
                             'stream=width,height,duration:format=duration', '-of', 'json', str(video)],
                            capture_output=True, check=True, timeout=30)
    data = json.loads(result.stdout); geometry = data['streams'][0]
    duration = float(geometry.get('duration') or data['format']['duration'])
    if not math.isfinite(duration) or duration <= 0:
        raise ValueError('invalid video duration')
    original_w, original_h = int(geometry['width']), int(geometry['height'])
    width, height = aspect_fit_even(original_w, original_h, provenance['max_long_side'])
    seconds = duration if max_seconds is None else min(duration, max_seconds)
    # Only complete 50ms intervals; need a real causal boundary frame at their end.
    ticks = max(0, math.ceil(seconds*20-1e-7)-1)
    if ticks < 1:
        raise ValueError('clip too short for a complete 20Hz interval')
    for _ in read_events(event_path):
        pass  # Preflight the entire event stream before committing any segment.
    provenance = dict(provenance, source_width=original_w, source_height=original_h)
    iterator = iter(read_events(event_path)); upcoming = next(iterator, None)
    held = [False]*63; unknown = set(); cursor = None
    labels = []; segment = None; episodes = []; stats = dict(ticks=0, active=0, idle=0, masked=0, unmapped_vk_count=0)
    def start(index):
        nonlocal segment, labels
        labels = []
        if existing is not None and index in existing:
            segment = None
        else:
            segment = _LumineSegment(root, ffmpeg=exe, width=width, height=height,
                                     provenance=dict(provenance, start_tick=index), labels=labels)
    def finish():
        nonlocal segment
        segment.end_held = tuple(held)
        eid = segment.finalize()
        if existing is not None:
            existing[segment.provenance['start_tick']] = eid
        episodes.append(eid)
        segment = None

    def append(image, cursor_value):
        if segment is not None:
            segment.append(image)
            row = segment.frames[-1]
            row.update(cursor_valid=cursor_value is not None, cursor_visible=cursor_value is not None,
                       cursor_u=cursor_value[0] if cursor_value else 0., cursor_v=cursor_value[1] if cursor_value else 0.)
            begin = segment.frames[-2]['event_stop'] if len(segment.frames)>1 else 0
            row.update(event_begin=begin, event_stop=len(segment.raw))
    start(0)
    frames = _decode_causal(video, exe, width, height, ticks+1)
    try:
        for tick, image in enumerate(frames):
            if tick and tick % segment_ticks == 0:
                append(image, cursor)
                if segment is not None:
                    finish()
                else:
                    episodes.append(existing[tick-segment_ticks])
                if tick == ticks:
                    labels = []
                    break
                start(tick)
            append(image, cursor)
            if tick == ticks:
                break
            before = held.copy(); raw_begin = len(segment.raw) if segment else 0
            reason = 'unmapped_held_key' if unknown else None
            dx = dy = wheel = 0; actions = []
            while upcoming is not None and upcoming[0] < (tick+1)*TICK:
                at, event = upcoming; kind = event['type']; channel = ''; raw_kind = 'unsupported'; value = event
                if kind in (0, 1):
                    channel = VK.get(event['keyCode'], '')
                    if not channel:
                        stats['unmapped_vk_count'] += 1; reason = 'unmapped_vk'
                        if kind == 0: unknown.add(event['keyCode'])
                        else: unknown.discard(event['keyCode'])
                    else:
                        raw_kind = 'down' if kind == 0 else 'up'; value = 0
                elif kind in (4, 5):
                    channel = BUTTONS[event['mouseButton']]; raw_kind = 'down' if kind == 4 else 'up'; value = 0
                elif kind == 3:
                    raw_kind = 'move'; value = (event['mouseX'], event['mouseY']); dx += value[0]; dy += value[1]
                    actions.append(('move', '', value))
                elif kind == 6:
                    raw_kind = 'wheel'; value = event['mouseY']; wheel += value
                    actions.append(('wheel', '', value))
                else:
                    # Absolute cursor metadata is causal only for the NEXT frame.
                    cursor = (event['mouseX']/original_w, event['mouseY']/original_h)
                    if not all(0 <= x <= 1 for x in cursor): cursor = None
                    raw_kind = 'input_state'; value = dict(absolute_cursor=cursor, source_event=event)
                if raw_kind in ('down', 'up'):
                    index = CHANNELS.index(channel); down = raw_kind == 'down'
                    if held[index] != down:
                        actions.append((raw_kind, channel, 0))
                    elif not down:
                        reason = 'up_without_hold'
                    held[index] = down
                if segment is not None:
                    i = len(segment.raw); local_at = at - (tick//segment_ticks)*segment_ticks*TICK
                    record = RawInputEvent(f'{segment.episode_id}:e{i}', segment.episode_id, i, local_at, local_at, raw_kind, channel, value)
                    segment.raw.append(record); segment._raw_fp.write(json.dumps(asdict(record))+'\n')
                upcoming = next(iterator, None)
            # Aggregate adjacent relative moves and wheel; reject orders the codec cannot express.
            compact = []; emitted_move = False; emitted_wheel = False
            move_indices = [i for i,a in enumerate(actions) if a[0]=='move']
            if move_indices and move_indices != list(range(move_indices[0], move_indices[-1]+1)):
                reason = 'interleaved_motion'
            wheel_indices = [i for i,a in enumerate(actions) if a[0]=='wheel']
            if wheel_indices and wheel_indices != list(range(wheel_indices[0], wheel_indices[-1]+1)):
                reason = 'interleaved_wheel'
            if max(abs(dx), abs(dy)) > 256: reason = 'motion_saturated'
            for kind, channel, value in actions:
                if kind == 'move':
                    if emitted_move: continue
                    value = (dx, dy); emitted_move = True
                elif kind == 'wheel':
                    if emitted_wheel: continue
                    value = max(-1,min(1,round(wheel/120))); emitted_wheel = True
                compact.append(RawEvent(0, kind, channel, value))
            compiled = compile_raw_events(compact, initial_held=tuple(before))
            if compiled.unsupported: reason = compiled.unsupported[0][1]
            step = compiled.steps[0] if compiled.steps else ActionStep(str(tick), 0)
            local_tick = tick % segment_ticks
            step = ActionStep(str(local_tick), local_tick*50, step.dx, step.dy, step.commands, step.wheel_y)
            labels.append(dict(tick_index=local_tick, decision_ns=local_tick*TICK, held_before=before,
                               input_state_known=True, supported=[True]*63, loss_mask=reason is None,
                               unsupported_reason=reason, raw_begin=raw_begin, raw_stop=len(segment.raw) if segment else 0,
                               action_json=json.dumps(asdict(step)) if reason is None else None))
            stats['ticks'] += 1
            stats['masked' if reason else 'active' if is_active_action(step) else 'idle'] += 1
        if segment is not None:
            finish()
        elif labels:
            episodes.append(existing[(ticks//segment_ticks)*segment_ticks])
    finally:
        try:
            frames.close()
        finally:
            iterator.close()
            if segment is not None: segment.close()
    return dict(episodes=episodes, width=width, height=height, all_events_consumed=upcoming is None, **stats)


def import_lumine2(source, output_dir, *, game_name=None, max_long_side=768, fps=20,
                   segment_seconds=60, max_clips=None, max_seconds_per_clip=None,
                   delete_source_tar=False, skip_existing=True, ffmpeg=None):
    """Import local pairs. Delete a TAR only after complete, unrestricted success.

    Initial supported keys are assumed released (source has no state snapshot).
    Every segment retains raw events; unsupported ticks are masked, never guessed.
    """
    source = Path(source).resolve(); output = Path(output_dir).resolve()
    if not source.exists(): raise FileNotFoundError(source)
    if fps != 20: raise ValueError('action/window contract requires fps=20')
    if not math.isfinite(segment_seconds) or segment_seconds < .05 or abs(segment_seconds*20-round(segment_seconds*20))>1e-7:
        raise ValueError('segment_seconds must be a positive multiple of 0.05')
    if max_clips is not None and (type(max_clips) is not int or max_clips<1): raise ValueError('invalid max_clips')
    if max_seconds_per_clip is not None and (not math.isfinite(max_seconds_per_clip) or max_seconds_per_clip<.1): raise ValueError('invalid max_seconds')
    aspect_fit_even(1920,1080,max_long_side)
    if output == source or (source.is_dir() and output.is_relative_to(source)):
        raise ValueError('output must be outside source')
    exe = ffmpeg_path(ffmpeg); output.mkdir(parents=True,exist_ok=True)
    shards = sorted(source.rglob('*.tar')) if source.is_dir() else [source]
    if not shards: shards = [source]
    summary = dict(converted_clips=0, skipped_clips=0, committed_segments=0, ticks=0,
                   active=0, idle=0, masked=0, unmapped_vk_count=0, roots=[])
    committed_by_root = {}
    for shard in shards:
        pairs = list(_pairs(shard))  # Headers/paths only, never media contents.
        if not pairs: raise ValueError('no Lumine2 pairs')
        parent = shard.parent if shard.is_file() else shard
        inferred = parent.parent.name if parent.name == 'shards' else parent.name
        root = resolve_game_folder(output, game_name or inferred)
        if str(root) not in summary['roots']: summary['roots'].append(str(root))
        complete = True
        for key, video, events in pairs:
            if max_clips is not None and summary['converted_clips']+summary['skipped_clips'] >= max_clips:
                complete = False; break
            with _local_pair(shard, video, events, output) as (local_video, local_events):
                prov = dict(source_path=str(shard), key=key, license='CC-BY-4.0',
                            video_sha256=digest(local_video), events_sha256=digest(local_events),
                            max_long_side=max_long_side, fps=fps, segment_seconds=segment_seconds,
                            max_seconds=max_seconds_per_clip, labeler=LABELER)
                clip_id = hashlib.sha256(json.dumps(prov,sort_keys=True).encode()).hexdigest()
                prov['clip_id'] = clip_id
                receipt = root/'meta/lumine2'/f'{clip_id}.json'
                if skip_existing and receipt.is_file():
                    saved = json.loads(receipt.read_text(encoding='utf8'))
                    if all((root/'meta/episodes'/f'{eid}.parquet').is_file() for eid in saved['episodes']):
                        if delete_source_tar:
                            from .replay import ReplayEnv
                            for eid in saved['episodes']:ReplayEnv(root,eid,ffmpeg=exe)
                        complete = complete and saved['all_events_consumed']
                        summary['skipped_clips'] += 1; continue
                existing = None
                if skip_existing:
                    if root not in committed_by_root:
                        committed_by_root[root] = _committed_segments(root)
                    existing = committed_by_root[root].setdefault(clip_id, {})
                result = _convert_clip(local_video, local_events, root, exe, prov, round(segment_seconds*20), max_seconds_per_clip, existing)
                complete = complete and result['all_events_consumed']
                receipt.parent.mkdir(parents=True, exist_ok=True)
                temp = receipt.with_suffix('.tmp'); temp.write_text(json.dumps(result),encoding='utf8'); os.replace(temp,receipt)
                summary['converted_clips'] += 1; summary['committed_segments'] += len(result['episodes'])
                for name in ('ticks','active','idle','masked','unmapped_vk_count'): summary[name] += result[name]
        if delete_source_tar and complete and max_clips is None and max_seconds_per_clip is None and shard.is_file():
            shard.unlink()
    summary['active_ratio'] = summary['active']/summary['ticks'] if summary['ticks'] else 0.
    summary['idle_ratio'] = summary['idle']/summary['ticks'] if summary['ticks'] else 0.
    return summary
