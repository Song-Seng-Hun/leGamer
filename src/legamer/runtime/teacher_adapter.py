"""Torch-free game-specific action maps and virtual PC demonstrations. No OS input."""
from dataclasses import dataclass,field,asdict,replace
from pathlib import Path
from typing import Protocol
from itertools import groupby
from uuid import uuid4
from types import SimpleNamespace
import hashlib,json,math
import numpy as np
from ..core.writer_lease import open_writer_lease
from ..core.codec import RawEvent,Event
from ..core.action_registry import PHYSICAL_CHANNELS as CHANNELS, PHYSICAL_MOUSE_BUTTONS
from ..core.schema import EpisodeMeta,FrameRecord,RawInputEvent
from ..dataset.recorder import EpisodeRecorder
from ..dataset.video import ffmpeg_path,video_settings,MIN_PSNR_DB


@dataclass(frozen=True)
class ActionDef:
    id:int
    name:str
    description:str=''
    def __post_init__(self):
        if type(self.id) is not int or self.id<0 or not isinstance(self.name,str) or not self.name.strip() or not isinstance(self.description,str):raise ValueError('invalid action definition')


@dataclass(frozen=True)
class TeacherActionSpace:
    game:str
    actions:tuple[ActionDef,...]
    metadata:dict=field(default_factory=dict)
    def __post_init__(self):
        if not isinstance(self.game,str) or not self.game.strip() or not isinstance(self.actions,tuple) or not self.actions or not all(isinstance(a,ActionDef) for a in self.actions):raise ValueError('game and immutable action definitions required')
        if [a.id for a in self.actions]!=list(range(len(self.actions))) or len({a.name for a in self.actions})!=len(self.actions):raise ValueError('contiguous IDs and unique names required')
        json.dumps(asdict(self),allow_nan=False)


def _clock(start_ms,step_ms):
    if type(start_ms) is not int or start_ms<0 or type(step_ms) is not int or step_ms<1:raise ValueError('positive integer tick and nonnegative clock required')


def smooth_move_events(start_xy,target_xy,*,start_ms,step_ms=50,max_step_px=32.,jitter_px=0.,rng=None):
    _clock(start_ms,step_ms)
    a=np.asarray(start_xy,dtype=float);b=np.asarray(target_xy,dtype=float)
    if a.shape!=(2,) or b.shape!=(2,) or not np.isfinite(a).all() or not np.isfinite(b).all() or not math.isfinite(max_step_px) or max_step_px<=0 or not math.isfinite(jitter_px) or jitter_px<0:raise ValueError('finite coordinates and positive motion bound required')
    distance=float(np.linalg.norm(b-a))
    if distance==0:return ()
    integer=bool(np.equal(a,np.rint(a)).all() and np.equal(b,np.rint(b)).all() and max_step_px>math.sqrt(2))
    allowance=max_step_px-math.sqrt(2) if integer else max_step_px
    # Bound the derivative of cosine easing plus a smooth, endpoint-zero jitter.
    n=max(1,math.ceil((distance*math.pi/2+3*math.pi*math.sqrt(2)*jitter_px)/allowance))
    generator=rng if rng is not None else np.random.default_rng(0)
    jitter=generator.uniform(-jitter_px,jitter_px,2) if jitter_px else np.zeros(2)
    positions=[]
    for i in range(1,n+1):
        t=i/n;point=a+(b-a)*(.5-.5*math.cos(math.pi*t))+jitter*math.sin(2*math.pi*t)*math.sin(math.pi*t)
        positions.append(np.rint(point) if integer else point)
    positions[-1]=b;events=[];previous=a;total=np.zeros(2)
    for i,point in enumerate(positions):
        delta=point-previous if i<n-1 else (b-a)-total
        values=tuple(int(v) for v in delta) if integer else tuple(float(v) for v in delta)
        if math.hypot(*values)>max_step_px+1e-9:raise RuntimeError('motion bound violated')
        events.append(RawEvent(start_ms+(i+1)*step_ms,'move',value=values));total+=delta;previous=point
    return tuple(events)


def click_at_events(start_xy,target_xy,*,start_ms,button='LMB',step_ms=50,dwell_ms=50,max_step_px=32.,jitter_px=0.,rng=None):
    _clock(start_ms,step_ms)
    if button not in PHYSICAL_MOUSE_BUTTONS or type(dwell_ms) is not int or dwell_ms<1:raise ValueError('mouse button and positive dwell required')
    move=smooth_move_events(start_xy,target_xy,start_ms=start_ms,step_ms=step_ms,max_step_px=max_step_px,jitter_px=jitter_px,rng=rng)
    at=(move[-1].time_ms if move else start_ms)+step_ms
    return move+(RawEvent(at,'down',button),RawEvent(at+dwell_ms,'up',button))


def key_tap_events(key,*,start_ms,hold_ms=50):
    _clock(start_ms,hold_ms)
    if key not in CHANNELS or key in PHYSICAL_MOUSE_BUTTONS:raise ValueError('canonical keyboard channel required')
    return (RawEvent(start_ms,'down',key),RawEvent(start_ms+hold_ms,'up',key))


class TeacherAdapter(Protocol):
    action_space:TeacherActionSpace
    def translate(self,action_id,obs_state,*,start_ms,rng=None)->tuple[RawEvent,...]:...


class SyntheticUITeacherAdapter:
    """Reference game-specific visible-color actions. Never reads widget/target IDs."""
    colors=(('red',(230,56,46)),('blue',(38,115,242)),('yellow',(242,204,31)),('green',(38,204,97)))
    action_space=TeacherActionSpace('synthetic-color-click',tuple(ActionDef(i,'click_'+name,'Click the visible '+name+' region') for i,(name,_) in enumerate(colors))+(ActionDef(4,'wait'),))
    def __init__(self,*,max_step_px=32.,jitter_px=0.):self.max_step_px=max_step_px;self.jitter_px=jitter_px
    def target(self,obs,color):
        image=np.asarray(obs.image);rgb=image.transpose(1,2,0).astype(float)
        reference=np.array(dict(self.colors)[color]);mask=np.max(np.abs(rgb-reference),axis=-1)<20
        y,x=np.nonzero(mask)
        return None if len(x)<8 else (int(round(float(x.mean()))),int(round(float(y.mean()))))
    def translate(self,action_id,obs_state,*,start_ms,rng=None):
        if type(action_id) is not int or not 0<=action_id<len(self.action_space.actions):raise ValueError('action outside teacher space')
        _clock(start_ms,50)
        target=None if action_id==4 else self.target(obs_state,self.colors[action_id][0])
        if target is None:return (RawEvent(start_ms+50,'move',value=(0,0)),)
        if not obs_state.cursor_visible or not obs_state.cursor_position_valid:raise ValueError('observable cursor required for relative translation')
        start=tuple(round(v*(size-1)) for v,size in zip(obs_state.cursor_uv,(obs_state.width,obs_state.height)))
        return click_at_events(start,target,start_ms=start_ms,max_step_px=self.max_step_px,jitter_px=self.jitter_px,rng=rng)


class TeacherGameEnv:
    """Explicit rendered env port: observe(), apply_events(Event tuple), reset(seed).

    Optional reward/task_done effect fields are evaluator signals, never model inputs.
    The same micro-event path is used for RL and recording; no teleport step proxy.
    """
    def __init__(self,env,adapter,*,max_actions=32):
        if type(max_actions) is not int or max_actions<1:raise ValueError('positive action budget required')
        self.env=env;self.adapter=adapter;self.max_actions=max_actions;self.recorder=None;self.closed=False;self.now_ms=0;self.held=set();self.count=0;self.done=False;self.total_return=0.;self.rng=np.random.default_rng(0)
    def reset(self,seed=0):
        if self.held:raise RuntimeError('release owned inputs before resetting')
        self.env.reset(seed=seed);self.now_ms=0;self.count=0;self.done=False;self.total_return=0.;self.closed=False;self.rng=np.random.default_rng(seed)
        return self.env.observe().image.copy()
    def observe(self):return self.env.observe()
    def step(self,action):
        if self.closed or self.done:raise RuntimeError('episode is closed')
        if isinstance(action,bool) or not isinstance(action,(int,np.integer)):raise ValueError('integer action ID required')
        events=tuple(self.adapter.translate(int(action),self.observe(),start_ms=self.now_ms,rng=self.rng))
        if not events:events=(RawEvent(self.now_ms+50,'move',value=(0,0)),)
        if any(not isinstance(e,RawEvent) or e.time_ms<self.now_ms or e.kind not in ('move','down','up','wheel','text') for e in events) or [e.time_ms for e in events]!=sorted(e.time_ms for e in events):raise ValueError('invalid translated event timeline')
        if any(e.kind in ('down','up') and e.channel not in CHANNELS for e in events):raise ValueError('unknown canonical PC channel')
        reward=0.;terminated=False
        for _,group in groupby(events,key=lambda e:e.time_ms):
            raw=tuple(group);batch=tuple(Event(e.time_ms,e.kind,e.channel,e.value,f'teacher-{self.count}') for e in raw)
            effect=self.recorder.record_events(batch) if self.recorder else self.env.apply_events(batch)
            for e in raw:
                if e.kind=='down':self.held.add(e.channel)
                elif e.kind=='up':self.held.discard(e.channel)
            terminated=bool(getattr(effect,'task_done',False))
            reward+=float(getattr(effect,'reward',float(terminated)-.1*getattr(effect,'false_click',0)))
            self.now_ms=batch[-1].time_ms+50
            if terminated:break
        if not math.isfinite(reward):raise ValueError('finite environment reward required')
        self.count+=1;self.total_return+=reward;self.done=terminated or self.count>=self.max_actions
        return self.observe().image.copy(),reward,self.done,dict(terminated=terminated,truncated=self.done and not terminated,pc_time_ms=self.now_ms)
    def close(self):
        if self.closed:return
        try:
            if self.held:
                batch=tuple(Event(self.now_ms,'up',key,0,'teacher-cleanup') for key in sorted(self.held))
                if self.recorder:self.recorder.record_events(batch)
                else:self.env.apply_events(batch)
                self.held.clear();self.now_ms+=50
        finally:
            self.closed=True;close=getattr(self.env,'close',None)
            if close:close()


class SyntheticUIDiscreteEnv(TeacherGameEnv):
    """Fixed-color specialist task. Goal choice is env setup, not actor input.

    Only RGB is passed to the specialist; variable text goals need another visible
    instruction channel in a real game. This tiny reference does not claim that.
    """
    def __init__(self,*,goal_color='red',max_actions=8):
        from ..envs.synthetic_ui import SyntheticUIEnv
        if goal_color not in dict(SyntheticUITeacherAdapter.colors):raise ValueError('unknown task color')
        self.goal_color=goal_color;super().__init__(SyntheticUIEnv(),SyntheticUITeacherAdapter(),max_actions=max_actions)
    def reset(self,seed=0):
        super().reset(seed)
        for attempt in range(128):
            self.env.reset(seed=seed+attempt)
            if self.adapter.target(self.env.observe(),self.goal_color) is not None:break
        else:raise ValueError('no visible task color in bounded reset search')
        # Environment-only reward/goal configuration. Not supplied to act(frame).
        widget=next(w for w in self.env._widgets if w.color_name==self.goal_color)
        self.env._target_id=widget.widget_id;self.env.goal_text=f'Click the {widget.color_name} {widget.shape} button.'
        return self.env.observe().image.copy()


from ..core.action import MotionSpec, TRUE112
from ..core.action_registry import ACTION_WIRE_FORMAT
from ..core.window_labels import action_label_config, label_config_id


class _TeacherRecorder(EpisodeRecorder):
    def __init__(self,root,env,*,dataset_id,adapter,teacher_name,seed,ffmpeg):
        self.root=Path(root).resolve();self.root.mkdir(parents=True,exist_ok=True);self.env=env
        self.ffmpeg=ffmpeg_path(ffmpeg);self.video=video_settings();self.episode_id=uuid4().hex
        self.frames=[];self.outcomes=[];self.raw=[];self.max_frames=10000;self._closed=False;self._committed=False;self._raw_fp=None;self._rgb_fp=None
        self._lock=self.root/'.writer.lock'
        self.stage=self.root/'.pending'/self.episode_id;self._owns_stage=False;self._goal_text=env.goal_text
        profile=adapter.action_space.metadata.get('profile','ui_client_px')
        self.provenance=dict(teacher=teacher_name,action_space=asdict(adapter.action_space),requested_seed=seed)
        self.meta=EpisodeMeta(dataset_id,self.episode_id,uuid4().hex,hashlib.sha256(env.goal_text.encode()).hexdigest()[:24],getattr(env,'seed',seed),getattr(env,'split','train'),'teacher_adapter',profile=profile)
        self.motion = MotionSpec('GAME_RAW_COUNTS','raw_count',(256.,256.),'raw-counts:identity-v1') if profile == 'game_raw_counts' else MotionSpec()
        self.label_mask = TRUE112
        config = action_label_config(self.motion)
        self.info=dict(format='legamer-teacher-v1',schema_version='0.5',action_format=ACTION_WIRE_FORMAT,compiler_config=config,compiler_config_id=label_config_id(config),dataset_id=dataset_id,profile=profile,fps=20,video_codec='h264',labeler_version='teacher-action',quality_psnr_min=MIN_PSNR_DB,**self.video)
        self._lock_fd=open_writer_lease(self._lock)
        try:
            self.stage.mkdir(parents=True,exist_ok=False);self._owns_stage=True
            info=self.root/'meta/info.json'
            if info.exists() and json.loads(info.read_text(encoding='utf8'))!=self.info:raise ValueError('teacher dataset config mismatch')
            self._open_spools(newline=None)
            self._capture(SimpleNamespace(task_done=False),0,0)
        except BaseException:self.discard();raise
    def _capture(self,effect,available_ns,event_begin):
        obs=self.env.observe();image=np.asarray(obs.image)
        if image.dtype!=np.uint8 or image.ndim!=3 or image.shape[0]!=3:raise ValueError('uint8 CHW observation required')
        i=len(self.frames);h,w=image.shape[-2:]
        if min(h,w)<16 or h%2 or w%2:raise ValueError('even H264-compatible frame geometry required')
        if obs.goal_text!=self._goal_text:raise ValueError('goal change requires a new teacher episode')
        if self.frames and (h,w)!=(self.frames[0]['frame_height'],self.frames[0]['frame_width']):raise ValueError('observation geometry changed inside episode')
        payload=image.transpose(1,2,0).tobytes();self._rgb_fp.write(payload)
        row=asdict(FrameRecord(f'{self.episode_id}:f{i}',self.episode_id,'screen',i,available_ns,available_ns,obs.target_version,width=w,height=h,profile=self.meta.profile))
        row.update(video_index=i,pts=i,time_base_num=1,time_base_den=20,event_begin=event_begin,event_stop=len(self.raw),raw_image_sha256=hashlib.sha256(payload).hexdigest(),frame_height=h,frame_width=w,client_width=w,client_height=h,cursor_u=obs.cursor_uv[0],cursor_v=obs.cursor_uv[1],cursor_visible=obs.cursor_visible,cursor_valid=obs.cursor_position_valid,goal_text=obs.goal_text,env_frame_seq=obs.frame_seq)
        self.frames.append(row);self.outcomes.append(dict(frame_id=row['frame_id'],task_done=bool(effect.task_done),state_json=None))
    def _signals(self):
        rows=super()._signals()
        for r in rows:r.update(labeler_version='teacher-action',input_state_known=True)
        return rows
    def finalize(self):
        real=self.env;self.env=SimpleNamespace(goal_text=self._goal_text)
        try:return super().finalize()
        finally:self.env=real
    def _marker_fields(self):return dict(source_kind='teacher_adapter',teacher_json=json.dumps(self.provenance))
    def discard(self):
        """Remove only this writer's uncommitted UUID assets, never an accepted marker."""
        if self._committed:return
        if not self._owns_stage:self.close();return
        for f in (self._raw_fp,self._rgb_fp):
            if f is not None and not f.closed:f.close()
        intended=(self.root/'.pending'/self.episode_id).resolve()
        if self.stage.resolve()!=intended or not intended.is_relative_to((self.root/'.pending').resolve()):raise ValueError('unsafe staging cleanup target')
        if intended.exists():
            for p in intended.rglob('*'):
                if p.is_file():p.unlink()
            for p in sorted((p for p in intended.rglob('*') if p.is_dir()),key=lambda p:len(p.parts),reverse=True):p.rmdir()
            intended.rmdir()
        if not (self.root/'meta/episodes'/f'{self.episode_id}.parquet').exists():
            from ..dataset.replay import _required_episode_assets

            for relative in sorted(_required_episode_assets(self.episode_id)):
                path = self.root/relative
                if path.is_file():
                    path.unlink()
        self.close()
        pending=self.root/'.pending'
        if pending.exists() and not any(pending.iterdir()):pending.rmdir()


def rollout_teacher_to_dataset(env_factory,teacher_fn,adapter,output_root,*,episodes=4,min_return=None,max_actions=32,dataset_id='teacher',teacher_name='specialist',seed=0,ffmpeg=None):
    from ..dataset.replay import ReplayEnv
    if type(episodes) is not int or episodes<1 or type(seed) is not int or type(max_actions) is not int or max_actions<1 or (min_return is not None and not math.isfinite(min_return)):raise ValueError('invalid rollout budget/return gate')
    result=dict(attempted=episodes,committed=0,rejected=0,returns=[],episode_ids=[])
    for i in range(episodes):
        raw=env_factory();game=raw if isinstance(raw,TeacherGameEnv) else TeacherGameEnv(raw,adapter,max_actions=max_actions)
        if game.adapter.action_space!=adapter.action_space:raise ValueError('adapter/action semantics mismatch')
        game.adapter=adapter
        game.max_actions=max_actions;game.reset(seed+i)
        rec=None
        try:
            rec=_TeacherRecorder(output_root,game.env,dataset_id=dataset_id,adapter=adapter,teacher_name=teacher_name,seed=seed+i,ffmpeg=ffmpeg);game.recorder=rec
            while not game.done:
                action=teacher_fn(game.observe(),adapter.action_space);game.step(action)
            game.close();result['returns'].append(game.total_return)
            if min_return is not None and game.total_return<min_return:rec.discard();result['rejected']+=1
            else:
                rec.provenance.update(episode_return=game.total_return,min_return=min_return)
                eid=rec.finalize();ReplayEnv(output_root,eid,ffmpeg=ffmpeg).validate();result['episode_ids'].append(eid);result['committed']+=1
        except BaseException:
            try:game.close()
            finally:
                if rec is not None:rec.discard()
            raise
        finally:
            if rec is not None:rec.close()
    return result
