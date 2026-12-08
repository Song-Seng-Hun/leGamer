"""Focus-gated, bounded selected-window sessions using the Step1 commit pipeline."""
from dataclasses import asdict,dataclass
from pathlib import Path
from types import SimpleNamespace
from typing import Protocol
from uuid import uuid4
import hashlib,json,os,math
import numpy as np
from ..core.schema import EpisodeMeta,FrameRecord,RawInputEvent,ns
from ..core.codec import ActionStep,CHANNELS
from ..core.action_registry import CHANNELS_V2
from ..core.action_v2 import MotionSpec
from ..dataset.recorder import EpisodeRecorder
from ..dataset.video import ffmpeg_path,video_settings,MIN_PSNR_DB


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


class WindowSegment(EpisodeRecorder):
    """Shares encoding, quality verification, asset hashes and atomic commit with Step1."""
    def __init__(self,session,start_ns):
        self.owner=session;self.root=session.root;self.ffmpeg=session.ffmpeg;self.video=session.video
        self.episode_id=f'{session.session_id}-{session.segment_index:05d}'
        self.stage=self.root/'.pending'/self.episode_id;self.stage.mkdir(parents=True,exist_ok=False)
        self.frames=[];self.outcomes=[];self.raw=[];self._closed=False;self._committed=False
        self.env=SimpleNamespace(goal_text=session.goal_text)
        self.meta=EpisodeMeta('window-capture',self.episode_id,session.session_id,
            hashlib.sha256(session.goal_text.encode()).hexdigest()[:24],0,session.split,'window_capture',start_ns=start_ns,end_ns=start_ns)
        self.info=session.info
        p=self.stage/'raw'/'events'/f'{self.episode_id}.jsonl';p.parent.mkdir(parents=True)
        self._raw_fp=p.open('x',encoding='utf-8',newline='\n')
        self.rgb=self.stage/'frames.rgb';self._rgb_fp=self.rgb.open('xb')

    def append(self,image,state,capture_ns,available_ns,events):
        begin=len(self.raw)
        for e in events:
            row=RawInputEvent(f'{self.episode_id}:e{len(self.raw)}',self.episode_id,len(self.raw),
                e.occurred_ns,e.available_ns,e.kind,e.channel,e.value)
            self.raw.append(row);self._raw_fp.write(json.dumps(asdict(row),allow_nan=False)+'\n')
        self._raw_fp.flush()
        payload=image.transpose(1,2,0).tobytes();self._rgb_fp.write(payload)
        index=len(self.frames);row=asdict(FrameRecord(f'{self.episode_id}:f{index}',self.episode_id,'screen',index,
            capture_ns,available_ns,f'{self.owner.hwnd}:{self.owner.pid}:{self.owner.segment_index}'))
        row.update(video_index=index,pts=index,time_base_num=1,time_base_den=20,event_begin=begin,event_stop=len(self.raw),
            raw_image_sha256=hashlib.sha256(payload).hexdigest(),frame_height=int(image.shape[1]),frame_width=int(image.shape[2]),
            goal_text=self.env.goal_text,env_frame_seq=index,
            **state.cursor_metadata())
        if self.owner.input_enabled:
            row['input_observed_until_ns']=self.owner.observer.observed_until_ns
        if getattr(self.owner.backend,'geometry_metadata',None):row['vision_geometry_json']=json.dumps(self.owner.backend.geometry_metadata)
        self.frames.append(row);self.outcomes.append(dict(frame_id=row['frame_id'],task_done=False,state_json=None))

    def _signals(self):
        if self.owner.input_enabled:
            from ..core.window_labels import compile_window_labels,label_coverage
            rows=compile_window_labels(self.raw,self.frames,start_ns=self.meta.start_ns,input_enabled=True,action_format=self.owner.action_format,motion=self.owner.motion)
            self.label_coverage=label_coverage(rows)
            return rows
        # Screen-only or optional raw observations are not executed expert labels.
        # Never silently turn absence/discontinuity into supervised KEEP targets.
        count=(self.frames[-1]['available_ns']-self.meta.start_ns)//50_000_000+1
        rows=[];offset=0
        for i in range(count):
            decision=self.meta.start_ns+i*50_000_000;begin=offset
            while offset<len(self.raw) and self.raw[offset].occurred_ns<decision+50_000_000:offset+=1
            frame=next((r for r in reversed(self.frames) if r['available_ns']<=decision),None)
            rows.append(dict(episode_id=self.episode_id,tick_index=i,decision_ns=decision,
                labeler_version='window-unlabeled-v1',frame_id=frame['frame_id'] if frame else None,
                raw_begin=begin,raw_stop=offset,held_before=[False]*63,input_state_known=False,
                loss_mask=False,unsupported_reason='capture_unlabeled',action_json=json.dumps(asdict(ActionStep(str(i),i*50)))))
        return rows

    def _marker_fields(self):
        return dict(source_kind='window_capture',capture_json=json.dumps(dict(session_id=self.owner.session_id,
            segment_index=self.owner.segment_index,previous_segment_id=self.owner.previous_segment_id,
            clock=self.owner.clock.metadata(),hwnd=self.owner.hwnd,pid=self.owner.pid,
            drop_count_session=self.owner.drop_count,discontinuity=self.owner.discontinuity,
            input_capture_enabled=not isinstance(self.owner.observer,NoInputObserver),
            supervised_input_enabled=self.owner.input_enabled,
            labeler_version=self.owner.info['labeler_version'],compiler_config_id=self.owner.info.get('compiler_config_id'),
            deployment_contract=self.owner.deployment_contract.to_dict() if self.owner.deployment_contract else None,goal_source=self.owner.goal_source,
            label_coverage=getattr(self,'label_coverage',None),
            tracks={k:'disabled' for k in self.meta.optional_streams})))

    def close(self):
        if self._closed:return
        for f in (self._raw_fp,self._rgb_fp):
            if not f.closed:f.close()
        self._closed=True  # Session, not each segment, owns .writer.lock.


class CaptureSession:
    segment_class=WindowSegment   # capture.monitor swaps in MonitorSegment for whole-monitor sessions
    def __init__(self,root,hwnd,*,backend,clock,observer=None,goal_text='',segment_max_frames=120,
                 segment_max_seconds=10.,video_profile='h264_yuv420p',crf=20,ffmpeg=None,split='train',action_format='action-v1',motion=None,deployment_contract=None,goal_source=None,async_seal=False,max_pending_seals=2):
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
        self.split=split;self.observer=observer or NoInputObserver();self.input_enabled=getattr(self.observer,'capture_input',False) is True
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
            self.info.update(schema_version='0.4',labeler_version=LABELER_VERSION,compiler_config=CONFIG,compiler_config_id=CONFIG_ID)
        if action_format=='action-v2':
            from ..core.window_labels import v2_label_config
            config=v2_label_config(self.motion)
            self.info.update(schema_version='0.5',profile=self.motion.profile,action_format='action-v2',labeler_version=config['version'],compiler_config=config,compiler_config_id=hashlib.sha256(json.dumps(config,sort_keys=True,separators=(',',':')).encode()).hexdigest())
        if getattr(backend,'spatial_recipe',None):self.info.update(spatial_recipe=backend.spatial_recipe,canvas_hw=[448,768])
        if self.deployment_contract is not None:self.info['deployment_contract']=self.deployment_contract.to_dict()
        self.info=json.loads(json.dumps(self.info))  # Compare persisted JSON lists, including MotionSpec axis ranges.
        info=self.root/'meta'/'info.json'
        if info.exists() and json.loads(info.read_text(encoding='utf-8'))!=self.info:raise ValueError('dataset schema/config mismatch')
        self.hwnd=hwnd;self.pid=state.pid;self.backend=backend;self.clock=clock
        self.goal_text=goal_text;self.max_frames=segment_max_frames;self.max_ns=int(segment_max_seconds*1e9)
        self.session_id=uuid4().hex;self.segment_index=0;self.previous_segment_id=None;self.segment=None
        self.geometry=None;self.discontinuity='session_start';self.drop_count=0;self.closed=False;self.epoch_ns=None;self.last_capture_ns=-1
        self.lock=self.root/'.writer.lock';self.lock_fd=os.open(self.lock,os.O_CREAT|os.O_EXCL|os.O_WRONLY)
        os.write(self.lock_fd,self.session_id.encode());os.fsync(self.lock_fd)
        self.journal_path=self.root/'sessions'/f'{self.session_id}.jsonl';self.journal_path.parent.mkdir(parents=True,exist_ok=True)
        self.journal=self.journal_path.open('x',encoding='utf-8',newline='\n')
        self._log('start',clock=clock.metadata(),hwnd=hwnd,pid=self.pid)
        if type(max_pending_seals) is not int or max_pending_seals<1:raise ValueError('positive seal queue bound required')
        self.pending_seals=[];self.max_pending_seals=max_pending_seals;self.seal_error=None;self.seal_requested=False;self.writer_error=None
        self.sealer=None
        if async_seal:
            from concurrent.futures import ThreadPoolExecutor
            self.sealer=ThreadPoolExecutor(max_workers=1,thread_name_prefix='legamer-seal')

    def _log(self,kind,**data):
        self.journal.write(json.dumps(dict(kind=kind,session_id=self.session_id,ns=self.clock.now_ns(),**data),allow_nan=False)+'\n')
        self.journal.flush();os.fsync(self.journal.fileno())

    def _seal(self):
        self.drain_seals()
        segment=self.segment
        if segment is None:return
        if self.sealer is not None and len(self.pending_seals)>=self.max_pending_seals:self.seal_requested=True;return False
        self.seal_requested=False
        self.segment=None
        if self.input_enabled:self.observer.reset()
        # Freeze metadata used by finalize; the next capture spool owns fresh lists/files.
        segment.owner=SimpleNamespace(**self.__dict__)
        self.previous_segment_id=segment.episode_id;self.segment_index+=1
        if self.sealer is None:
            segment.finalize();self._on_committed(segment)
        else:self.pending_seals.append((segment,self.sealer.submit(self._finalize_segment,segment)))
        return True

    def _finalize_segment(self,segment):
        if self.writer_error is not None:raise RuntimeError('prior segment failed; spool retained') from self.writer_error
        try:return segment.finalize()
        except BaseException as error:self.writer_error=error;raise

    def _on_committed(self,segment):
        self._log('segment_committed',episode_id=segment.episode_id,frame_count=len(segment.frames))

    def drain_seals(self,*,wait=False):
        if self.seal_error is not None:raise RuntimeError('segment writer failed; pending data retained') from self.seal_error
        while self.pending_seals and (wait or self.pending_seals[0][1].done()):
            segment,future=self.pending_seals[0]
            try:future.result()
            except BaseException as error:self.seal_error=error;raise
            self.pending_seals.pop(0);self._on_committed(segment)

    def _drop(self,reason,*,count=1):
        if self.input_enabled and self.segment is not None and self.segment.frames:
            self.segment.frames[-1]['input_end_reason']=reason
        self.drop_count+=count;self.discontinuity=reason;self.observer.reset();self.epoch_ns=None
        self._log('drop',reason=reason,count=count,total=self.drop_count)
        self._seal();self.geometry=None
        return False

    def set_control_source(self,source):
        if not self.input_enabled:raise ValueError('control-source tags require input capture')
        self.observer.set_control_source(source)

    def record_drop(self,reason,count=1):
        if type(count) is not int or count<1:raise ValueError('positive drop count required')
        return self._drop(reason,count=count)

    def poll(self):
        if self.closed:raise RuntimeError('session closed')
        self.drain_seals()
        if self.segment is not None and (self.seal_requested or len(self.segment.frames)>=self.max_frames):
            if not self._seal():
                self.drop_count+=1;self.discontinuity='seal_backpressure';self.epoch_ns=None;self.observer.reset()
                self._log('drop',reason='seal_backpressure',count=1,total=self.drop_count)
                return False
        before=self.backend.status(self.hwnd);reason=before.rejection(self.pid)
        if reason:return self._drop(reason)
        if self.geometry is not None and before.geometry!=self.geometry:return self._drop('geometry_changed')
        capture_ns=self.clock.now_ns();ns(capture_ns)
        if self.segment is not None and capture_ns-self.segment.meta.start_ns>=self.max_ns:
            if not self._seal():
                self.drop_count+=1;self.discontinuity='seal_backpressure';self.observer.reset();self.epoch_ns=None
                self._log('drop',reason='seal_backpressure',count=1,total=self.drop_count);return False
            return self.poll()  # Encoding can take time; re-admit before observing anything new.
        if capture_ns<=self.last_capture_ns:raise ValueError('capture clock must increase')
        if self.epoch_ns is None:self.epoch_ns=capture_ns
        # Observer is invoked only inside an admitted target epoch. It must return
        # physical observations bound to this HWND/PID; default collects none.
        events=tuple(self.observer.poll(before,self.clock))
        try:image=self.backend.capture_client(before)
        except OSError as error:return self._drop(getattr(error,'drop_reason','capture_failed'))   # e.g. capture_failed_black
        if self.deployment_contract is not None and tuple(image.shape[1:])!=self.deployment_contract.frame_size:raise ValueError('capture spatial recipe frame-size mismatch')
        after=self.backend.status(self.hwnd);reason=after.rejection(self.pid)
        if reason:return self._drop('post_capture_'+reason)
        if after.geometry!=before.geometry:return self._drop('geometry_changed_during_capture')
        available_ns=self.clock.now_ns();ns(available_ns)
        if available_ns<capture_ns:raise ValueError('clock went backwards')
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[0]!=3 or image.shape[1]<16 or image.shape[2]<16 or image.shape[1]%2 or image.shape[2]%2:
            raise ValueError('capture must be uint8 CHW with even H,W>=16')
        if self.segment is not None and self.segment.frames:
            expected=(int(self.segment.frames[0]['frame_height']),int(self.segment.frames[0]['frame_width']))
            if image.shape[1:]!=expected:return self._drop('frame_shape_changed')
        for event in events:
            gate=self.backend.status(self.hwnd)
            if gate.rejection(self.pid) or gate.geometry!=before.geometry:return self._drop('input_focus_changed')
            if not isinstance(event,ObservedInput) or (event.hwnd,event.pid)!=(self.hwnd,self.pid) or not self.epoch_ns<=event.occurred_ns<=event.available_ns<=available_ns:
                return self._drop('input_epoch_mismatch')
        gate=self.backend.status(self.hwnd)
        if gate.rejection(self.pid) or gate.geometry!=before.geometry:return self._drop('pre_storage_focus_changed')
        available_ns=max(self.clock.now_ns(),available_ns,max((e.available_ns+1 for e in events),default=available_ns));ns(available_ns)
        if self.segment is None:self.segment=self.segment_class(self,capture_ns)
        self.segment.append(image,after,capture_ns,available_ns,events)
        self.geometry=before.geometry;self.last_capture_ns=capture_ns
        if len(self.segment.frames)>=self.max_frames:self._seal()
        return True

    def close(self):
        if self.closed:return
        try:
            if self.input_enabled:self.observer.close()
            self.drain_seals(wait=True);self._seal();self.drain_seals(wait=True);self._log('stop',drop_count=self.drop_count)
        except BaseException:
            if self.segment is not None:self.segment.close()
            raise
        finally:
            if self.sealer is not None:self.sealer.shutdown(wait=True)
            self.journal.close();os.close(self.lock_fd)
            if self.lock.read_text()==self.session_id:self.lock.unlink()
            self.closed=True

    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
