"""Deterministic physical-window labels. Raw events + frame coverage are authoritative."""
from bisect import bisect_left
from dataclasses import asdict
import hashlib,json,math
from .codec import ActionStep,CHANNELS,MOTION,RawEvent,compile_raw_events
from .schema import ns
from .frame_stack import iter_label_frames
from .action_registry import CHANNELS_V2,CHANNEL_TABLE_HASH
from .action_v2 import ActionStepV2,MotionSpec,compile_continuous,encode_label,motion_config_dict

def label_config_id(config):
    return hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest()


LABELER_VERSION='window-labeled-v1'
CONFIG=dict(version=LABELER_VERSION,tick_ns=50_000_000,profile='ui_client_px',
            motion='adjacent-delta-sum-nearest-no-saturation',source='demo|user_takeover',text=False)
CONFIG_ID=label_config_id(CONFIG)
SOURCES=('demo','policy','user_takeover')
SHELL_FOCUS_VIDEO_ONLY='shell_focus_video_only'


def input_snapshot(value,*,action_format='action-v1'):
    """Validate untrusted state at the raw-input boundary, once."""
    if not isinstance(value,dict) or value.get('control_source') not in SOURCES:
        raise ValueError('invalid input snapshot source')
    n=112 if action_format=='action-v2' else 63
    if action_format not in ('action-v1','action-v2') or (action_format=='action-v2' and value.get('action_format')!='action-v2'):raise ValueError('input snapshot action format mismatch')
    for name in ('held','supported'):
        values=value.get(name)
        if not isinstance(values,(tuple,list)) or len(values)!=n or any(type(v) is not bool for v in values):
            raise ValueError('input snapshot needs 63 booleans: '+name)
    if type(value.get('epoch')) is not int or value['epoch']<0:raise ValueError('invalid input epoch')
    return value


def compile_window_labels(raw,frames,*,start_ns,input_enabled,action_format='action-v1',motion=None,
                          decisions=None,_encode_v2=encode_label):
    return list(iter_window_labels(raw, frames, start_ns=start_ns, input_enabled=input_enabled,
                                   action_format=action_format, motion=motion,
                                   decisions=decisions, _encode_v2=_encode_v2))


def iter_window_labels(raw, frames, *, start_ns, input_enabled, action_format='action-v1',
                       motion=None, decisions=None, _encode_v2=encode_label):
    """20Hz future-action targets; observed state uses only information known at t.

    A tick is supervised only after its entire interval has been observed. No
    interpolation across a focus/source boundary or unknown state is permitted.
    The last partial interval remains present and explicitly masked.
    For in-memory training, decisions are sorted unique observation-aligned
    times. Those 50ms intervals may overlap and omit the persisted subtick audit.
    """
    if action_format not in ('action-v1','action-v2'):raise ValueError('unknown label action format')
    v2=action_format=='action-v2';channels=CHANNELS_V2 if v2 else CHANNELS;n=len(channels)
    motion=motion or MotionSpec()
    step_type=ActionStepV2 if v2 else ActionStep
    config=v2_label_config(motion) if v2 else CONFIG
    config_id=label_config_id(config)
    motion_json = json.dumps(config['motion']) if v2 else None
    ns(start_ns);raw=tuple(raw);frames=tuple(frames)
    if v2 and motion.motion_profile=='GAME_RAW_COUNTS':
        snapshots=[r for r in raw if r.kind=='input_state']
        video_only=raw and all(r.kind=='boundary' and isinstance(r.value,dict)
                              and r.value.get('reason')==SHELL_FOCUS_VIDEO_ONLY for r in raw)
        if (not snapshots and not video_only) or any(r.value.get('motion_source')!='raw_input' for r in snapshots):
            raise ValueError('raw-count labels require genuine Raw Input snapshots')
    if not frames:return
    eid=frames[0]['episode_id']
    if any(f['episode_id']!=eid for f in frames) or any(r.episode_id!=eid or r.sequence!=i for i,r in enumerate(raw)):
        raise ValueError('cross-episode or unordered raw records')
    if any(b.occurred_ns<a.occurred_ns or b.available_ns<a.available_ns for a,b in zip(raw,raw[1:])):
        raise ValueError('raw clock order')
    for r in raw:
        if v2 and r.kind=='move' and (not isinstance(r.value,(tuple,list)) or len(r.value)!=2 or any(type(v) not in (int,float) or not math.isfinite(v) for v in r.value)):
            raise ValueError('invalid v2 raw motion')
        if r.kind=='input_state':input_snapshot(r.value,action_format=action_format)
        if r.kind=='boundary' and (not isinstance(r.value,dict) or r.value.get('control_source') not in SOURCES or not isinstance(r.value.get('reason'),str)):
            raise ValueError('invalid input boundary')
    if input_enabled:
        for f in frames:
            ns(f['input_observed_until_ns'])
            if f['input_observed_until_ns']>f['available_ns']:raise ValueError('input coverage beyond observed frame')
    coverage=max((f.get('input_observed_until_ns',start_ns) for f in frames),default=start_ns)
    end_reason=frames[-1].get('input_end_reason') or 'partial_tick'
    channel_indices = {name: index for index, name in enumerate(channels)}
    offset=0;past=0;held=[False]*n;supported=[False]*n;known=False;source='demo';epoch=-1

    def apply(r):
        nonlocal known,source,epoch,held,supported
        if r.kind=='input_state':
            value=r.value;held=list(value['held']);supported=list(value['supported']);known=True
            source=value['control_source'];epoch=value['epoch']
        elif r.kind=='boundary':known=False;source=r.value['control_source'];epoch=-1;held=[False]*n;supported=[False]*n
        elif r.kind=='unsupported':known=False;epoch=-1;held=[False]*n;supported=[False]*n
        elif known and r.kind in ('down','up') and isinstance(r.channel, str):
            index = channel_indices.get(r.channel)
            if index is not None:
                held[index] = r.kind == 'down'
    if decisions is None:
        decisions = range(start_ns, frames[-1]['available_ns'] + 1, CONFIG['tick_ns'])
        event_times = None
    else:
        # Distinct observation anchors can yield overlapping 50ms intervals.
        event_times = [event.occurred_ns for event in raw]
    for tick, (lo, frame) in enumerate(iter_label_frames(frames, decisions)):
        pending_state=False
        hi=lo+CONFIG['tick_ns']
        while past<len(raw) and (raw[past].occurred_ns<lo or (raw[past].occurred_ns==lo and raw[past].kind in ('input_state','boundary','unsupported'))):
            r=raw[past]
            if r.available_ns>lo:
                # Availability is monotonic. Retry this event at the next decision.
                pending_state=True
                break
            apply(r)
            past+=1
        state_known=known and not pending_state
        before=list(held) if state_known else [False]*n
        begin=offset if event_times is None else bisect_left(event_times, lo)
        while offset<len(raw) and raw[offset].occurred_ns<hi:offset+=1
        group=raw[begin:offset]
        reason=None;step=step_type(str(tick),tick*50)
        if not input_enabled:reason='capture_unlabeled';state_known=False
        elif pending_state and known:reason='late_input'
        elif not state_known:reason='unknown_initial_state'
        elif source=='policy':reason='policy_source'
        elif hi>coverage:reason=end_reason
        elif frame is None:reason='no_causal_frame'
        elif any(r.kind=='boundary' for r in group):reason='boundary:'+next(r.value['reason'] for r in group if r.kind=='boundary')
        elif any(r.kind=='unsupported' for r in group):reason='unsupported:'+str(next(r.value for r in group if r.kind=='unsupported'))
        elif any(r.available_ns>hi for r in group):reason='late_input'
        elif any(r.kind=='input_state' and r.occurred_ns>lo for r in group):reason='state_reinitialized_mid_tick'
        if input_enabled and reason is None:
            actions=[];physical=list(before)
            moves = []
            first_move = last_move = 0
            unsupported_action = False
            for r in group:
                if r.kind in ('input_state','boundary'):continue
                if r.kind in ('down','up'):
                    index = channel_indices.get(r.channel) if isinstance(r.channel, str) else None
                    if index is None:
                        unsupported_action = True
                    else:
                        if r.kind == 'down' and physical[index]:
                            continue
                        physical[index] = r.kind == 'down'
                        if not supported[index]:
                            unsupported_action = True
                elif r.kind == 'move':
                    last_move = len(actions)
                    if not moves:
                        first_move = last_move
                    moves.append(r.value)
                elif r.kind == 'text':
                    unsupported_action = True
                actions.append(r)
            if unsupported_action:
                reason='unsupported_channel_or_text'
            else:
                dx = sum(value[0] for value in moves)
                dy = sum(value[1] for value in moves)
                if v2:
                    saturated=any(abs(v)>limit for v,limit in zip((dx,dy),motion.axis_range)) or any(any(abs(v)>limit for v,limit in zip(value,motion.axis_range)) for value in moves)
                else:
                    saturated=max(abs(dx),abs(dy))>256 or any(max(abs(v) for v in value)>256 for value in moves)
                if not all(math.isfinite(v) for v in (dx,dy)) or saturated:reason='motion_saturated'
                elif moves and last_move - first_move + 1 != len(moves):reason='interleaved_motion'
                else:
                    compact=[]
                    transition=list(before)
                    for r in actions:
                        if r.kind in ('down','up'):
                            j = channel_indices[r.channel]
                            if r.kind=='up' and not transition[j]:reason='up_without_observed_hold'
                            transition[j]=r.kind=='down'
                    for i,r in enumerate(actions):
                        if r.kind=='move':
                            if i!=first_move:continue
                            value=(dx,dy)
                        else:value=r.value
                        compact.append(RawEvent(0,r.kind,r.channel,value))
                    compiled=compile_continuous(compact,motion=motion,initial_held=tuple(before),observed_label_mask=tuple(supported)) if v2 else compile_raw_events(compact,initial_held=tuple(before))
                    if compiled.unsupported:reason=compiled.unsupported[0][1]
                    elif reason is None and compiled.steps:step=step_type(str(tick),tick*50,**{k:v for k,v in asdict(compiled.steps[0]).items() if k not in ('step_id','offset_ms','action_format')})
        row=dict(episode_id=eid,tick_index=tick,decision_ns=lo,labeler_version=config['version'] if input_enabled else 'window-unlabeled-v1',
            compiler_config_id=config_id if input_enabled else None,frame_id=frame['frame_id'] if frame else None,
            raw_begin=begin,raw_stop=offset,held_before=before,input_state_known=state_known,
            supported=list(supported) if state_known and input_enabled else [False]*n,control_source=source,input_epoch=epoch if state_known else -1,
            loss_mask=reason is None,unsupported_reason=reason,action_json=(_encode_v2(step,motion=motion,observed_label_mask=tuple(supported)) if v2 else json.dumps(asdict(step))) if reason is None else None)
        if v2:row.update(action_format='action-v2',channel_table_hash=CHANNEL_TABLE_HASH,motion_json=motion_json)
        if event_times is None:
            row.update(ordered_subtick_version='physical-events-ns-v1',ordered_subtick_json=json.dumps([
                dict(offset_ns=r.occurred_ns-lo,available_offset_ns=r.available_ns-lo,kind=r.kind,channel=r.channel,value=r.value)
                for r in group if r.kind not in ('input_state','boundary')],separators=(',',':')))
        yield row


def v2_label_config(motion):
    return dict(version='window-labeled-v2',record_format='action-label-v2',tick_ns=50_000_000,action_format='action-v2',channel_table_hash=CHANNEL_TABLE_HASH,motion=motion_config_dict(motion),source='demo|user_takeover',text=False)


def label_coverage(rows):
    from collections import Counter
    reasons=Counter(row['unsupported_reason'] for row in rows if not row['loss_mask'])
    retained=sum(bool(row['loss_mask']) for row in rows)
    return dict(total=len(rows),retained=retained,retained_fraction=retained/len(rows) if rows else 0.,drop_reasons=dict(reasons))
