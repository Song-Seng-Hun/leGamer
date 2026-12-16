"""Focus-gated, bounded selected-window sessions using the Step1 commit pipeline."""
from dataclasses import asdict,dataclass,replace
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol
from uuid import uuid4
import hashlib,json,os,math
import numpy as np
import time
from .recovery import FRAME_JOURNAL
from .backend import CaptureTargetChanged,WindowState
from ..core.writer_lease import close_writer_lease,open_writer_lease
from ..core.recording_profile import RecordingProfile,stage,measure
from ..core.schema import EpisodeMeta,FrameRecord,RawInputEvent,ns
from ..core.frame_stack import iter_label_frames
from ..core.codec import ActionStep,CHANNELS
from ..core.action_registry import CHANNELS_V2
from ..core.action_v2 import MotionSpec
from ..core.window_labels import SHELL_FOCUS_VIDEO_ONLY
from ..dataset.recorder import EpisodeRecorder
from ..dataset.video import ffmpeg_path,video_settings,MIN_PSNR_DB,capture_vfr_pts,VFR_TIME_BASE_DEN


@dataclass(frozen=True)
class ObservedInput:
    hwnd:int
    pid:int
    occurred_ns:int
    available_ns:int
    kind:str
    channel:str=''
    value:object=None
    action_format:str='action-v1'
    def __post_init__(self):
        ns(self.occurred_ns);ns(self.available_ns)
        if self.available_ns<self.occurred_ns:raise ValueError('input available before observation')
        if self.kind not in ('move','down','up','wheel','input_state','boundary','unsupported'):raise ValueError('unsupported observed input')
        if self.action_format not in ('action-v1','action-v2'):raise ValueError('unknown observation action format')
        channels=CHANNELS_V2 if self.action_format=='action-v2' else CHANNELS
        if self.kind in ('down','up') and self.channel not in channels:raise ValueError('unknown input channel')
        if self.kind=='move' and (not isinstance(self.value,(tuple,list)) or len(self.value)!=2 or not all(math.isfinite(x) for x in self.value)):raise ValueError('invalid observed motion')
        if self.action_format=='action-v2' and self.kind=='move' and any(type(v) not in (int,float) for v in self.value):raise ValueError('invalid v2 raw motion')
        if self.kind=='wheel' and not math.isfinite(self.value):raise ValueError('invalid wheel')


class InputObserver(Protocol):
    def poll(self,state,clock)->tuple[ObservedInput,...]: ...
    def reset(self)->None: ...


class NoInputObserver:
    """Default screen-only capture. No keyboard/mouse desktop hook is installed."""
    def poll(self,state,clock):return ()
    def reset(self):pass


@dataclass(frozen=True)
class _QueuedInputEvents:
    path: Path
    count: int
    sha256: bytes
    unsupported: dict[int, RawInputEvent]

    def __len__(self):
        return self.count

    def __iter__(self):
        digest = hashlib.sha256()
        count = 0
        with self.path.open('rb') as stream:
            for index, line in enumerate(stream):
                digest.update(line)
                count += 1
                event = self.unsupported.get(index)
                yield event if event is not None else RawInputEvent(**json.loads(line))
        if count != self.count or digest.digest() != self.sha256:
            raise ValueError('queued input spool checksum/count mismatch')


class WindowSegment(EpisodeRecorder):
    """Shares encoding, quality verification, asset hashes and atomic commit with Step1."""
    def __init__(self,session,start_ns):
        self.owner=session;self.root=session.root;self.ffmpeg=session.ffmpeg;self.video=dict(session.video,timing='capture-vfr-us-v1')
        self.episode_id=f'{session.session_id}-{session.segment_index:05d}'
        self.stage=self.root/'.pending'/self.episode_id;self.stage.mkdir(parents=True,exist_ok=False)
        self.frames=[];self.outcomes=[];self.raw=[];self._closed=False;self._committed=False
        self.env=SimpleNamespace(goal_text=session.goal_text)
        self.meta=EpisodeMeta('window-capture',self.episode_id,session.session_id,
            hashlib.sha256(session.goal_text.encode()).hexdigest()[:24],0,session.split,'window_capture',start_ns=start_ns,end_ns=start_ns)
        self.info=session.info
        self.input_capture_enabled=not isinstance(session.observer,NoInputObserver)
        self._open_spools(raw_binary=True)
        self._raw_hash = hashlib.sha256()
        self._unsupported_events = {}
        self._tracking_json_cache = (None, None)
        self.recovery_journal=self.stage/FRAME_JOURNAL
        try:
            self._recovery_fp=self.recovery_journal.open('x',encoding='utf-8',newline='\n')
        except BaseException:
            self.close()
            raise

    def append(self,image,state,capture_ns,available_ns,events,*,shell_video=False):
        begin=len(self.raw)
        for e in events:
            row=RawInputEvent(f'{self.episode_id}:e{len(self.raw)}',self.episode_id,len(self.raw),
                e.occurred_ns,e.available_ns,e.kind,e.channel,e.value)
            self.raw.append(row)
            try:
                line = json.dumps(vars(row), allow_nan=False)
            except TypeError:
                # A custom observer may include a nested dataclass payload.
                line = json.dumps(asdict(row), allow_nan=False)
            payload = (line + '\n').encode('utf8')
            self._raw_fp.write(payload)
            self._raw_hash.update(payload)
            if row.kind == 'unsupported':
                self._unsupported_events[row.sequence] = row
        self._raw_fp.flush()
        with measure("spool_format"):payload=image.transpose(1,2,0).tobytes()
        with measure("spool_write"):self._rgb_fp.write(payload)
        with measure("frame_hash"):raw_hash=hashlib.sha256(payload).hexdigest()
        index=len(self.frames);row=asdict(FrameRecord(f'{self.episode_id}:f{index}',self.episode_id,'screen',index,
            capture_ns,available_ns,f'{self.owner.hwnd}:{self.owner.pid}:{self.owner.segment_index}'))
        origin_ns = self.frames[0]['capture_ns'] if self.frames else capture_ns
        row.update(video_index=index,pts=capture_vfr_pts(capture_ns,origin_ns),time_base_num=1,time_base_den=VFR_TIME_BASE_DEN,event_begin=begin,event_stop=len(self.raw),
            raw_image_sha256=raw_hash,frame_height=int(image.shape[1]),frame_width=int(image.shape[2]),
            goal_text=self.env.goal_text,env_frame_seq=index,
            **state.cursor_metadata())
        if hasattr(self.owner,'tracking_metadata'):
            tracking = self.owner.tracking_metadata
            if type(tracking) is dict and all(
                type(key) is str and type(value) in (str, int, type(None)) for key, value in tracking.items()
            ):
                items = tuple(tracking.items())
                key, encoded = self._tracking_json_cache
                if key != items:
                    encoded = json.dumps(tracking, ensure_ascii=False)
                    self._tracking_json_cache = items, encoded
                row['window_tracking_json'] = encoded
            else:
                row['window_tracking_json'] = json.dumps(tracking, ensure_ascii=False)
        if self.owner.input_enabled:
            row['input_observed_until_ns']=capture_ns if shell_video else self.owner.observer.observed_until_ns
        geometry = getattr(self.owner.backend, 'geometry_metadata', None)
        if geometry:
            encoded = getattr(self.owner.backend, 'geometry_metadata_json', None)
            row['vision_geometry_json'] = json.dumps(geometry) if encoded is None else encoded
        # The frame index follows its bytes. Flush to the OS for process-crash
        # recovery; the rolling segment commit handles durable publication.
        with measure('spool_write'):
            self._rgb_fp.flush()
            self._recovery_fp.write(json.dumps((capture_ns,row['frame_width'],row['frame_height'],raw_hash))+'\n')
            self._recovery_fp.flush()
        self.frames.append(row);self.outcomes.append(dict(frame_id=row['frame_id'],task_done=False,state_json=None))

    def defer_raw_events(self):
        if self.raw:
            self.raw = _QueuedInputEvents(Path(self._raw_fp.name), len(self.raw),
                                          self._raw_hash.digest(), self._unsupported_events)

    def _signals(self):
        raw = tuple(self.raw) if isinstance(self.raw, _QueuedInputEvents) else self.raw
        if self.owner.input_enabled:
            from ..core.window_labels import compile_window_labels,label_coverage
            rows=compile_window_labels(raw,self.frames,start_ns=self.meta.start_ns,input_enabled=True,action_format=self.owner.action_format,motion=self.owner.motion)
            self.label_coverage=label_coverage(rows)
            return rows
        # Screen-only or optional raw observations are not executed expert labels.
        # Never silently turn absence/discontinuity into supervised KEEP targets.
        decisions = range(self.meta.start_ns, self.frames[-1]['available_ns'] + 1, 50_000_000)
        rows=[];offset=0
        for i, (decision, frame) in enumerate(iter_label_frames(self.frames, decisions)):
            begin=offset
            while offset<len(raw) and raw[offset].occurred_ns<decision+50_000_000:offset+=1
            rows.append(dict(episode_id=self.episode_id,tick_index=i,decision_ns=decision,
                labeler_version='window-unlabeled-v1',frame_id=frame['frame_id'] if frame else None,
                raw_begin=begin,raw_stop=offset,held_before=[False]*63,input_state_known=False,
                loss_mask=False,unsupported_reason='capture_unlabeled',action_json=json.dumps(asdict(ActionStep(str(i),i*50)))))
        return rows

    def _ensure_task_registered(self):
        task = (self.meta.task_id, self.env.goal_text)
        # One segment sealer at a time under the session's dataset writer lock.
        if self.owner._task_registration.task != task:
            super()._ensure_task_registered()
            self.owner._task_registration.task = task

    def _marker_fields(self):
        return dict(source_kind='window_capture',capture_json=json.dumps(dict(session_id=self.owner.session_id,
            segment_index=self.owner.segment_index,previous_segment_id=self.owner.previous_segment_id,
            clock=self.owner.clock.metadata(),hwnd=self.owner.hwnd,pid=self.owner.pid,window_tracking=getattr(self.owner,'tracking_metadata',None),
            drop_count_session=self.owner.drop_count,discontinuity=self.owner.discontinuity,
            input_capture_enabled=self.input_capture_enabled,
            supervised_input_enabled=self.owner.input_enabled,
            labeler_version=self.info['labeler_version'],compiler_config_id=self.info.get('compiler_config_id'),
            deployment_contract=self.owner.deployment_contract.to_dict() if self.owner.deployment_contract else None,goal_source=self.owner.goal_source,
            label_coverage=getattr(self,'label_coverage',None),
            tracks={k:'disabled' for k in self.meta.optional_streams})))

    def close(self):
        if self._closed:return
        for f in (self._raw_fp,self._rgb_fp):
            if not f.closed:f.close()
        recovery=getattr(self,'_recovery_fp',None)
        if recovery is not None:recovery.close()
        if self._committed:
            try:self.recovery_journal.unlink()
            except OSError:pass  # Keep diagnostics if post-commit cleanup cannot run.
        self._closed=True  # Session, not each segment, owns .writer.lock.


@dataclass(frozen=True)
class PendingShellFrame:
    image: np.ndarray
    state: WindowState
    capture_ns: int
    profile_stamp: float | None
    events: tuple[ObservedInput, ...]


class CaptureSession:
    segment_class=WindowSegment   # capture.monitor swaps in MonitorSegment for whole-monitor sessions
    def __init__(self,root,hwnd,*,backend,clock,observer=None,goal_text='',segment_max_frames=120,
                 segment_max_seconds=10.,video_profile='h264_yuv420p',crf=20,ffmpeg=None,split='train',action_format='action-v1',motion=None,deployment_contract=None,goal_source=None,async_seal=False,max_pending_seals=2,wait_audio_on_close=True):
        if type(hwnd) is not int or hwnd<=0:raise ValueError('explicit positive HWND required')
        if type(segment_max_frames) is not int or segment_max_frames<1 or not math.isfinite(segment_max_seconds) or segment_max_seconds<=0:raise ValueError('invalid segment budget')
        if split not in ('train','eval'):raise ValueError('invalid capture split')
        if action_format not in ('action-v1','action-v2'):raise ValueError('unknown capture action format')
        from ..core.deployment import DeploymentContract,format_goal
        self.deployment_contract=DeploymentContract.from_dict(deployment_contract) if deployment_contract is not None else None
        if self.deployment_contract is not None:
            if action_format!=self.deployment_contract.action_format or (motion or MotionSpec())!=self.deployment_contract.motion:raise ValueError('capture deployment format/motion mismatch')
            if video_profile!=self.deployment_contract.recording_encoding or getattr(backend,'max_long_side',None) is not None:raise ValueError('capture spatial/declared recording codec mismatch')
            goal_text,goal_source=format_goal(goal_text,goal_source)
        self.goal_source=goal_source
        self.action_format=action_format;self.motion=motion or MotionSpec()
        if action_format=='action-v2' and self.motion.motion_profile!='UI_PIXEL' and getattr(observer,'motion_source',None)!='raw_input':raise ValueError('raw counts require genuine Raw Input observer')
        startup_stages={} if os.environ.get('LEGAMER_CAPTURE_PROFILE')=='1' else None
        started_at=time.perf_counter()
        try:import av  # VFR is required for live capture, before opening writers/devices.
        except ImportError as error:raise RuntimeError('live capture VFR requires leGamer[video] (PyAV)') from error
        self.split=split;self.observer=observer or NoInputObserver();self.input_enabled=getattr(self.observer,'capture_input',False) is True
        self.input_state_ready=False
        self._shell_video_active=False
        self._pending_shell_frame=None
        self._input_closed=False
        if action_format=='action-v2' and (not self.input_enabled or getattr(self.observer,'action_format',None)!='action-v2'):raise ValueError('v2 capture requires explicit v2 input observer')
        state=backend.status(hwnd)
        if not state.valid or not state.pid:raise ValueError('selected window does not exist')
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True)
        self.video=video_settings(video_profile,crf);self.ffmpeg=ffmpeg_path(ffmpeg)
        if self.deployment_contract is not None and self.video['crf']!=self.deployment_contract.recording_crf:raise ValueError('capture declared CRF mismatch')
        self.info=dict(format='legamer-step3',schema_version='0.3',dataset_id='window-capture',profile='ui_client_px',
            fps=20,video_codec='h264',labeler_version='window-unlabeled-v1',quality_psnr_min=MIN_PSNR_DB,**self.video)
        if self.input_enabled:
            from ..core.window_labels import LABELER_VERSION,CONFIG,CONFIG_ID
            self.info.update(schema_version='0.4',labeler_version=LABELER_VERSION,compiler_config=CONFIG.copy(),compiler_config_id=CONFIG_ID)
        if action_format=='action-v2':
            from ..core.window_labels import label_config_id, v2_label_config
            config=v2_label_config(self.motion)
            self.info.update(schema_version='0.5',profile=self.motion.profile,action_format='action-v2',labeler_version=config['version'],compiler_config=config,compiler_config_id=label_config_id(config))
        if getattr(backend,'spatial_recipe',None):self.info.update(spatial_recipe=backend.spatial_recipe,canvas_hw=[448,768])
        if self.deployment_contract is not None:self.info['deployment_contract']=self.deployment_contract.to_dict()
        info=self.root/'meta'/'info.json'
        if info.exists():
            stored=json.loads(info.read_text(encoding='utf-8'))
            if stored!=self.info:
                fields=','.join(sorted(k for k in stored.keys()|self.info.keys() if stored.get(k)!=self.info.get(k)))
                old_motion=stored.get('compiler_config',{}).get('motion')
                new_motion=self.info.get('compiler_config',{}).get('motion')
                previous=old_motion.get('axis_range') if isinstance(old_motion,dict) else None
                requested=new_motion.get('axis_range') if isinstance(new_motion,dict) else None
                raise ValueError(f"dataset schema/config mismatch: stored {stored.get('action_format','action-v1')} range={previous}; requested {action_format} range={requested}; fields={fields}; use matching --action-format/--motion-range or a separate --output-dir ({self.root})")
        self.hwnd=hwnd;self.pid=state.pid;self.backend=backend;self.clock=clock
        self.goal_text=goal_text;self.max_frames=segment_max_frames;self.max_ns=int(segment_max_seconds*1e9)
        self.session_id=uuid4().hex;self.segment_index=0;self.previous_segment_id=None;self.segment=None
        self.geometry=None;self.discontinuity='session_start';self.drop_count=0;self.closed=False;self.epoch_ns=None;self.last_capture_ns=-1
        self.captured_frames=0;self.long_capture_intervals=0;self.max_capture_interval_ns=0
        if startup_stages is not None:startup_stages['session_preflight']=time.perf_counter()-started_at
        if type(max_pending_seals) is not int or max_pending_seals<1:raise ValueError('positive seal queue bound required')
        self._drop_reason=None
        self._drop_checkpoint_ns=0
        self._pending_drop=None
        self._drop_recovery=None
        lock_start=time.perf_counter()
        self.lock=self.root/'.writer.lock';self.lock_fd=open_writer_lease(self.lock)
        self.journal=None
        try:
            os.write(self.lock_fd,self.session_id.encode());os.fsync(self.lock_fd)
            journal_start=time.perf_counter()
            if startup_stages is not None:startup_stages['session_lock']=journal_start-lock_start
            self.journal_path=self.root/'sessions'/f'{self.session_id}.jsonl';self.journal_path.parent.mkdir(parents=True,exist_ok=True)
            self.journal=self.journal_path.open('x',encoding='utf-8',newline='\n')
            self._log_entries(('start',dict(clock=clock.metadata(),hwnd=hwnd,pid=self.pid)),*self._initial_target_entries(state))
        except BaseException:
            try:
                if self.journal is not None:self.journal.close()
            finally:close_writer_lease(self.lock,self.lock_fd)
            raise
        if startup_stages is not None:startup_stages['session_journal']=time.perf_counter()-journal_start
        self._task_registration = SimpleNamespace(task=None)
        self.pending_seals=[];self.max_pending_seals=max_pending_seals;self.seal_error=None;self.seal_requested=False;self.resume_split=False;self.writer_error=None
        self.performance=RecordingProfile(self.root/"performance"/(self.session_id+".json")) if os.environ.get("LEGAMER_CAPTURE_PROFILE")=="1" else None
        if self.performance is not None and startup_stages is not None:
            for stage,duration in startup_stages.items():self.performance.add(stage,duration)
        from ..runtime.audio_exports import AudioExportQueue
        self.audio_exports=AudioExportQueue();self.owns_audio_exports=True;self.wait_audio_on_close=bool(wait_audio_on_close)
        self.sealer=None;self.audio_commit=None
        if async_seal:
            from concurrent.futures import ThreadPoolExecutor
            self.sealer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='legamer-seal')

    def _initial_target_entries(self,state):
        return ()

    def _log(self,kind,**data):
        self._log_entries((kind,data))

    def _log_entries(self,*entries):
        pending=self._pending_drop
        recovery=self._drop_recovery
        if recovery is not None:entries=(('drop_recovered',recovery),*entries)
        if pending is not None:entries=(('drop',pending),*entries)
        with measure('capture_journal_sync'):
            self.journal.write(''.join(
                json.dumps({'kind':kind,'session_id':self.session_id,'ns':self.clock.now_ns(),**data},allow_nan=False)+'\n'
                for kind,data in entries
            ))
            self.journal.flush();os.fsync(self.journal.fileno())
        self._drop_recovery=None
        if pending is not None:
            self._drop_checkpoint_ns=pending['last_ns']
            self._pending_drop=None

    def _note_drop(self,reason,count=1,*,error=None):
        self._pending_shell_frame=None
        self.drop_count+=count
        self.discontinuity=reason;self.observer.reset();self.epoch_ns=None;self.input_state_ready=False
        now=self.clock.now_ns()
        if reason!=self._drop_reason:
            details={} if error is None else dict(capture_error_type=type(error).__name__,capture_error=str(error)[:240])
            if reason in ('focus_lost','capture_focus_lost','post_capture_focus_lost'):
                snapshot=getattr(self.backend,'foreground_snapshot',None)
                if snapshot is not None:
                    try:foreground=snapshot()
                    except OSError:foreground=None
                    details.update(target_hwnd=self.hwnd,target_pid=self.pid,foreground=foreground)
            self._log('drop',reason=reason,count=count,total=self.drop_count,ns=now,**details)
            self._drop_reason=reason;self._drop_checkpoint_ns=now
            return
        if self._pending_drop is None:
            self._pending_drop=dict(reason=reason,count=0,first_ns=now)
        pending=self._pending_drop
        pending['count']+=count
        pending.update(ns=now,last_ns=now,total=self.drop_count)
        if now-self._drop_checkpoint_ns>=1_000_000_000:self._log_entries()

    def _seal(self, *, drain=True):
        if drain:self.drain_seals()
        segment=self.segment
        if segment is None:return
        if self.sealer is not None and len(self.pending_seals)>=self.max_pending_seals:self.seal_requested=True;return False
        self.seal_requested=False;self.resume_split=False
        self.segment=None
        if self.input_enabled:self.observer.reset();self.input_state_ready=False
        # Bind the segment's metadata and audio route before the next capture starts.
        tracking = getattr(self, 'tracking_metadata', None)
        segment.owner = SimpleNamespace(
            session_id=self.session_id, segment_index=self.segment_index,
            previous_segment_id=self.previous_segment_id, clock=self.clock,
            hwnd=self.hwnd, pid=self.pid, tracking_metadata=None if tracking is None else dict(tracking),
            drop_count=self.drop_count, discontinuity=self.discontinuity,
            input_enabled=self.input_enabled, action_format=self.action_format, motion=self.motion,
            deployment_contract=self.deployment_contract, goal_source=self.goal_source,
            _task_registration=self._task_registration,
            audio_commit=self.audio_commit, audio_exports=self.audio_exports,
            process_audio=getattr(self, 'process_audio', None),
        )
        self.previous_segment_id=segment.episode_id;self.segment_index+=1
        segment.profile_queued_at=time.perf_counter()
        if self.performance is not None:self.performance.queue_max=max(self.performance.queue_max,len(self.pending_seals)+1)
        if self.sealer is None:
            self._finalize_segment(segment);self._on_committed(segment)
        else:
            segment.defer_raw_events()
            self.pending_seals.append((segment,self.sealer.submit(self._finalize_segment,segment)))
        return True

    @stage("seal_worker_total")
    def _finalize_segment(self,segment):
        if self.performance is not None:self.performance.add("seal_queue_wait",time.perf_counter()-segment.profile_queued_at)
        if self.writer_error is not None:raise RuntimeError('prior segment failed; spool retained') from self.writer_error
        try:
            result=segment.finalize()
            # Only a small descriptor crosses lanes; sample waiting and FLAC
            # never occupy the video sealer or the capture owner.
            callback=segment.owner.audio_commit
            if callback is not None:
                try:
                    segment.owner.audio_exports.submit(callback,segment.root,segment.episode_id,segment.meta.start_ns,segment.frames[-1]['available_ns'])
                    segment.audio_commit_done=True
                except Exception as error:segment.audio_commit_error=str(error)
            if self.performance is not None:self.performance.save(drop_count=self.drop_count)
            return result
        except BaseException as error:self.writer_error=error;raise

    def use_audio_export_queue(self,queue):
        """Controller binds a microphone-owned lane across window handovers."""
        if self.audio_exports is queue:return
        if self.audio_exports.pending:raise RuntimeError('cannot replace an active audio lane')
        if self.owns_audio_exports:self.audio_exports.close()
        self.audio_exports=queue;self.owns_audio_exports=False

    def _on_committed(self,segment):
        self._log('segment_committed',episode_id=segment.episode_id,frame_count=len(segment.frames))

    def drain_seals(self,*,wait=False):
        if self.seal_error is not None:raise RuntimeError('segment writer failed; pending data retained') from self.seal_error
        while self.pending_seals and (wait or self.pending_seals[0][1].done()):
            segment,future=self.pending_seals[0]
            try:future.result()
            except BaseException as error:self.seal_error=error;raise
            self.pending_seals.pop(0);self._on_committed(segment)

    def _drop(self,reason,*,count=1,error=None):
        if self.input_enabled and self.segment is not None and self.segment.frames:
            self.segment.frames[-1]['input_end_reason']=reason
        self._note_drop(reason,count,error=error)
        self._seal();self.geometry=None
        return False

    def set_control_source(self,source):
        if not self.input_enabled:raise ValueError('control-source tags require input capture')
        self.observer.set_control_source(source)
        self.input_state_ready=False

    def record_drop(self,reason,count=1):
        if type(count) is not int or count<1:raise ValueError('positive drop count required')
        return self._drop(reason,count=count)

    def stage_shell_gap(self,shell_focus):
        """Read one bound-window frame into RAM pending the next focus decision."""
        if self.geometry is None:
            return self._drop('focus_lost')
        with measure('capture_shell_gap_probe'):
            return self._poll(shell_video=True,shell_focus=shell_focus,stage_shell=True)

    def finish_shell_gap(self,shell_focus,*,max_wait_ns=0):
        pending,self._pending_shell_frame=self._pending_shell_frame,None
        if pending is None:return
        available_ns=self.clock.now_ns()
        if shell_focus is None or available_ns-pending.capture_ns>max_wait_ns or not shell_focus():
            return self._drop('focus_lost')
        state=self.backend.status(self.hwnd)
        if state.rejection(self.pid,shell_focus=shell_focus) or state.geometry!=pending.state.geometry:
            return self._drop('focus_lost')
        # It takes the next poll to authorize this frame. Keep its original
        # capture time and expose it to the loader only from confirmation onward.
        available_ns=self.clock.now_ns()
        events=tuple(replace(event,available_ns=available_ns) for event in pending.events)
        if events:available_ns+=1  # Publish the confirmed input boundary before its frame.
        with measure('capture_shell_gap_confirmed'):
            return self._accept_frame(pending.image,pending.state,pending.capture_ns,available_ns,events,
                                      pending.profile_stamp,False,True)

    @stage("poll_total")
    def poll(self,*,shell_video=False,shell_focus=None):
        return self._poll(shell_video=shell_video,shell_focus=shell_focus)

    def _poll(self,*,shell_video=False,shell_focus=None,stage_shell=False):
        if self.closed:raise RuntimeError('session closed')
        self.drain_seals()
        if not self.resume_split and self.segment is not None and (self.seal_requested or len(self.segment.frames)>=self.max_frames):
            if not self._seal():
                self._note_drop('seal_backpressure')
                return False
        video_focus=shell_focus if shell_video else None
        before=self.backend.status(self.hwnd);reason=before.rejection(self.pid,shell_focus=video_focus)
        if reason:return self._drop(reason)
        if self.resume_split:
            if not self._seal(drain=False):
                self._note_drop('seal_backpressure')
                return False
            if self.sealer is None or self.input_enabled:
                return self._poll(shell_video=shell_video,shell_focus=shell_focus,stage_shell=stage_shell)  # Re-admit after inline encoding or an input observer reset.
        if self.geometry is not None and before.geometry!=self.geometry:return self._drop('geometry_changed')
        capture_ns=self.clock.now_ns();ns(capture_ns)
        profile_stamp=time.perf_counter() if self.performance is not None else None
        if self.segment is not None and capture_ns-self.segment.meta.start_ns>=self.max_ns:
            if not self._seal():
                self._note_drop('seal_backpressure');return False
            return self._poll(shell_video=shell_video,shell_focus=shell_focus,stage_shell=stage_shell)  # Encoding can take time; re-admit before observing anything new.
        if capture_ns<=self.last_capture_ns:raise ValueError('capture clock must increase')
        if self.epoch_ns is None:self.epoch_ns=capture_ns
        # Observer is invoked only inside an admitted target epoch. It must return
        # physical observations bound to this HWND/PID; default collects none.
        if shell_video:
            events=()
            if self.input_enabled and (not self._shell_video_active or self.segment is None):
                self.observer.reset()
                self.input_state_ready=False
                observed=self.segment.frames[-1]['input_observed_until_ns'] if self.segment is not None else capture_ns
                # The last observation marks the end of verified input. The
                # boundary becomes available when we first see shell focus.
                events=(ObservedInput(self.hwnd,self.pid,observed,capture_ns,'boundary',
                    value=dict(control_source=self.observer.control_source,reason=SHELL_FOCUS_VIDEO_ONLY),
                    action_format=self.action_format),)
        else:
            with measure("input_observe"):events=tuple(self.observer.poll(before,self.clock))
        try:
            image=self.backend.capture_client(before,shell_focus=video_focus) if video_focus is not None else self.backend.capture_client(before)
        except OSError as error:
            if (not shell_video and isinstance(error,CaptureTargetChanged) and error.drop_reason=='capture_focus_lost'
                    and shell_focus is not None and shell_focus()):
                # Discard the just-polled events. On retry, insert the same
                # video-only boundary as a shell transition seen before poll.
                self._shell_video_active=False
                with measure('capture_retry_shell_focus'):
                    return self._poll(shell_video=True,shell_focus=shell_focus)
            return self._drop(getattr(error,'drop_reason','capture_failed'),error=error)
        if self.deployment_contract is not None and tuple(image.shape[1:])!=self.deployment_contract.frame_size:raise ValueError('capture spatial recipe frame-size mismatch')
        after=self.backend.status(self.hwnd);reason=after.rejection(self.pid,shell_focus=video_focus)
        if reason:return self._drop('post_capture_'+reason)
        if after.geometry!=before.geometry:return self._drop('geometry_changed_during_capture')
        available_ns=self.clock.now_ns();ns(available_ns)
        if available_ns<capture_ns:raise ValueError('clock went backwards')
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[0]!=3 or image.shape[1]<16 or image.shape[2]<16 or image.shape[1]%2 or image.shape[2]%2:
            raise ValueError('capture must be uint8 CHW with even H,W>=16')
        if self.segment is not None and self.segment.frames:
            expected=(int(self.segment.frames[0]['frame_height']),int(self.segment.frames[0]['frame_width']))
            if image.shape[1:]!=expected:return self._drop('frame_shape_changed')
        input_state_ready=self.input_state_ready
        for event in events:
            gate=self.backend.status(self.hwnd)
            if gate.rejection(self.pid,shell_focus=video_focus) or gate.geometry!=before.geometry:return self._drop('input_focus_changed')
            if not isinstance(event,ObservedInput) or (event.hwnd,event.pid)!=(self.hwnd,self.pid) or not self.epoch_ns<=event.occurred_ns<=event.available_ns<=available_ns:
                return self._drop('input_epoch_mismatch')
            if event.kind in ('input_state','boundary','unsupported'):
                input_state_ready=event.kind=="input_state"
        gate=self.backend.status(self.hwnd)
        if gate.rejection(self.pid,shell_focus=video_focus) or gate.geometry!=before.geometry:return self._drop('pre_storage_focus_changed')
        available_ns=max(self.clock.now_ns(),available_ns,max((e.available_ns+1 for e in events),default=available_ns));ns(available_ns)
        if stage_shell:
            self._pending_shell_frame=PendingShellFrame(image,after,capture_ns,profile_stamp,events)
            return True
        return self._accept_frame(image,after,capture_ns,available_ns,events,profile_stamp,input_state_ready,shell_video)

    def _accept_frame(self,image,state,capture_ns,available_ns,events,profile_stamp,input_state_ready,shell_video):
        if self.segment is None:self.segment=self.segment_class(self,capture_ns)
        if shell_video:state=replace(state,cursor_x=None,cursor_y=None,cursor_visible=False)
        with measure("frame_record_total"):
            if shell_video:self.segment.append(image,state,capture_ns,available_ns,events,shell_video=True)
            else:self.segment.append(image,state,capture_ns,available_ns,events)
        self._shell_video_active=shell_video
        self.input_state_ready=input_state_ready
        if self._drop_reason is not None:
            # Capture the time now; the next existing journal sync persists
            # this boundary without delaying the first resumed frame or its successor.
            self._drop_recovery=dict(reason=self._drop_reason,ns=self.clock.now_ns(),
                                     capture_ns=capture_ns,total=self.drop_count)
            self._drop_reason=None
        if self.performance is not None:self.performance.frame(capture_ns,profile_stamp)
        if self.performance is not None and getattr(self,'record_requested_at',None) is not None:
            self.performance.add('start_to_first_frame',time.perf_counter()-self.record_requested_at);self.record_requested_at=None
        if self.last_capture_ns>=0:
            interval=capture_ns-self.last_capture_ns
            self.max_capture_interval_ns=max(self.max_capture_interval_ns,interval)
            if interval>100_000_000:self.long_capture_intervals+=1
        self.captured_frames+=1
        self.geometry=state.geometry;self.last_capture_ns=capture_ns
        if len(self.segment.frames)>=self.max_frames:self._seal()
        return True

    def close_input(self):
        if self.input_enabled and not self._input_closed:
            self.observer.close()
            self._input_closed=True

    def close(self):
        if self.closed:return
        try:
            self.finish_shell_gap(None)
            self.close_input()
            self.drain_seals(wait=True);self._seal();self.drain_seals(wait=True);self._log('stop',drop_count=self.drop_count,captured_frames=self.captured_frames,long_intervals_over_100ms=self.long_capture_intervals,max_capture_interval_ns=self.max_capture_interval_ns)
        except BaseException:
            if self.segment is not None:self.segment.close()
            raise
        finally:
            try:
                if self.sealer is not None:self.sealer.shutdown(wait=True)
                if self.owns_audio_exports:self.audio_exports.close(wait=self.wait_audio_on_close)
            finally:
                try:self.journal.close()
                finally:
                    close_writer_lease(self.lock,self.lock_fd)
                    self.closed=True
            if self.performance is not None:self.performance.save(drop_count=self.drop_count,complete=True)

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
