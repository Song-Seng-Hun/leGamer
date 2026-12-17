"""Torch-free NumPy UI, ported from H-nets synthetic_ui at e8f1eb4.

Only UIObservation goes to a model. UIOracleInfo/demo triangulation belong to
the evaluator and must be excluded from policy inputs and held-out training.
The oracle measures environment/codec integration, not learned model quality.
"""
from __future__ import annotations

import math
import random
from dataclasses import dataclass, replace
from typing import Sequence, Tuple

import numpy as np

from ..core.action import ActionChunk, ActionState, ActionStep, MotionSpec, create_executor
from ..core.action_registry import PHYSICAL_CHANNELS
from ..core.codec import Event, PROFILE


SYNTHETIC_CAPABILITIES = tuple(name == 'LMB' for name in PHYSICAL_CHANNELS)


@dataclass(frozen=True)
class UIObservation:
    image: np.ndarray
    goal_text: str
    obs_id: str
    frame_seq: int
    target_version: str
    cursor_visible: bool
    cursor_position_valid: bool
    cursor_uv: Tuple[float, float]
    width: int = 256
    height: int = 256
    profile: str = PROFILE


@dataclass(frozen=True)
class UIWidget:
    widget_id: str
    kind: str
    color_name: str
    color: Tuple[float, float, float]
    shape: str
    bbox: Tuple[int, int, int, int]
    value: float = 0.

    @property
    def center(self):
        l, t, r, b = self.bbox
        return ((l+r)/2, (t+b)/2)

    @property
    def handle(self):
        l, t, r, b = self.bbox
        return (l+8+self.value*(r-l-16), (t+b)/2)

    def hit(self, x, y):
        l, t, r, b = self.bbox
        if self.kind == 'slider':
            hx, hy = self.handle
            return abs(x-hx) <= 7 and abs(y-hy) <= 13
        if self.shape == 'circle':
            cx, cy = self.center
            return ((x-cx)/((r-l)/2))**2+((y-cy)/((b-t)/2))**2 <= 1
        return l <= x < r and t <= y < b


@dataclass(frozen=True)
class UIOracleInfo:
    widgets: Tuple[UIWidget, ...]
    target_widget_id: str
    expected_effect: str
    describe_before: str
    describe_after: str
    template_id: str


@dataclass(frozen=True)
class UIEffect:
    state_changed: bool
    target_hit: bool
    false_click: int
    task_done: bool
    cursor_dist_px: float
    effect_summary: str


class SyntheticUIEnv:
    """Two disjoint layout families, local seeded RNG, no desktop dependencies.

    train = two-column grid, eval = central vertical stack. This is a template
    holdout, not a claim of generalization to arbitrary natural UI screenshots.
    Apply each executed event exactly once, in nondecreasing timestamp order.
    """
    def __init__(self):
        self.reset()

    def reset(self, seed=0, split='train', task_type='click') -> UIObservation:
        if type(seed) is not int or split not in ('train','eval') or task_type not in ('click','toggle','drag'):
            raise ValueError('invalid seed/split/task')
        rng = random.Random(seed*2+(split == 'eval'))
        self.seed, self.split, self.task_type = seed, split, task_type
        n = rng.randint(2,4)
        colors = [('red',(.9,.22,.18)),('blue',(.15,.45,.95)),
                  ('yellow',(.95,.8,.12)),('green',(.15,.8,.38))]
        rng.shuffle(colors)
        slots = list(range(4)); rng.shuffle(slots)
        target_index = rng.randrange(n)
        widgets = []
        for i in range(n):
            slot=slots[i]
            if split == 'train': x,y = 16+slot%2*132, 32+slot//2*132
            else: x,y = 80,16+slot*56
            x += rng.randint(-3,3); y += rng.randint(-3,3)
            kind = ('slider' if task_type == 'drag' else task_type) if i == target_index else 'click'
            shape = 'circle' if (i+seed)%2 else 'rectangle'
            name, rgb = colors[i]
            widgets.append(UIWidget(f'w{i}',kind,name,rgb,shape,(x,y,x+84,y+36)))
        self._widgets = widgets
        self._target_id = f'w{target_index}'
        target = widgets[target_index]
        noun = 'slider' if task_type == 'drag' else f'{target.shape} '+('toggle' if task_type == 'toggle' else 'button')
        verb = {'click':'Click','toggle':'Turn on','drag':'Drag to the right end of'}[task_type]
        self.goal_text = f'{verb} the {target.color_name} {noun}.'
        self.cursor = (float(rng.randrange(256)),float(rng.randrange(256)))
        self._pressed = None; self._left_down = False; self._done = False
        self._last_time = -1; self.frame_seq = 0
        self.target_version = f'{split}:{seed}:{task_type}'
        self._before = self._describe()
        return self.observe()

    def _target(self):
        return next(w for w in self._widgets if w.widget_id == self._target_id)

    def _describe(self):
        w=self._target()
        state = f'position={w.value:.3f}' if w.kind == 'slider' else ('on' if w.kind == 'toggle' and w.value else 'off' if w.kind == 'toggle' else 'clicked' if w.value else 'unclicked')
        return f'{w.color_name} {w.kind}: {state}'

    def oracle_info(self) -> UIOracleInfo:
        return UIOracleInfo(tuple(self._widgets),self._target_id,
            {'click':'clicked','toggle':'on','drag':'slider at right end'}[self.task_type],
            self._before,self._describe(),f'{self.split}-'+('grid' if self.split == 'train' else 'stack'))

    def _distance(self):
        w=self._target()
        target = (w.bbox[2]-8,w.center[1]) if w.kind == 'slider' else w.center
        return math.dist(self.cursor,target)

    def observe(self) -> UIObservation:
        image = np.empty((3,256,256),dtype=np.float32)
        image[:] = np.array((.055,.07,.10))[:,None,None]
        # Inert decoration is visually distinct from interactive colored widgets.
        image[:,5:8,8:248] = .27
        image[:,246:249,8:248] = .19
        for i,w in enumerate(self._widgets):
            l,t,r,b=w.bbox
            color=np.array(w.color)[:,None,None]
            if w.kind == 'slider':
                image[:,int(w.center[1])-2:int(w.center[1])+3,l:r]=.45
                hx,hy=map(round,w.handle)
                image[:,hy-13:hy+14,hx-7:hx+8]=color
            else:
                yy,xx=np.meshgrid(np.arange(t,b),np.arange(l,r),indexing='ij')
                mask = ((xx-w.center[0])/42)**2+((yy-w.center[1])/18)**2 <= 1 if w.shape == 'circle' else np.ones((b-t,r-l),dtype=bool)
                region=image[:,t:b,l:r]
                region[:,mask]=color[:,0,0,None]
                if w.value: region[:,mask]=(region[:,mask]*.45+.5).clip(0,1)
                # One to four visible white bars serve as deterministic glyphs.
                for mark in range(i+1): image[:,t+13:t+23,l+30+mark*6:l+33+mark*6]=.95
                if w.kind == 'toggle': image[:,t+3:t+8,l+5:l+13]=1. if w.value else .02
        x,y=map(round,self.cursor)
        # Black rim and white cross: visible against every widget color.
        image[:,max(0,y-5):min(256,y+6),max(0,x-2):min(256,x+3)]=0.
        image[:,max(0,y-2):min(256,y+3),max(0,x-5):min(256,x+6)]=0.
        image[:,max(0,y-4):min(256,y+5),x:x+1]=1.
        image[:,y:y+1,max(0,x-4):min(256,x+5)]=1.
        image = np.rint(image.clip(0,1)*255).astype(np.uint8)
        return UIObservation(image,self.goal_text,f'{self.target_version}:f{self.frame_seq}',self.frame_seq,
            self.target_version,True,True,tuple(v/255 for v in self.cursor))

    def apply_events(self, events: Sequence[Event]) -> UIEffect:
        # Validate the batch before any mutation. Unknown keyboard events are
        # accepted but inert; this v0.1 environment implements pointer tasks.
        events=tuple(events); previous=self._last_time
        for e in events:
            if not isinstance(e,Event) or type(e.time_ms) is not int or e.time_ms < previous:
                raise ValueError('events must be ordered executed Event objects')
            if e.kind not in ('move','down','up','wheel','text'): raise ValueError('unknown event kind')
            if e.kind == 'move' and (not isinstance(e.value,(tuple,list)) or len(e.value)!=2 or not all(isinstance(v,(int,float)) and math.isfinite(v) for v in e.value)):
                raise ValueError('finite dx/dy required')
            previous=e.time_ms
        changed=False; hit=False; false_clicks=0; summary=[]
        for e in events:
            self._last_time=e.time_ms
            if e.kind == 'move':
                self.cursor=tuple(min(255.,max(0.,a+float(b))) for a,b in zip(self.cursor,e.value))
                if self._left_down and self._pressed is not None:
                    w=self._widgets[self._pressed]
                    if w.kind == 'slider':
                        val=min(1.,max(0.,(self.cursor[0]-w.bbox[0]-8)/(w.bbox[2]-w.bbox[0]-16)))
                        changed |= val != w.value
                        self._widgets[self._pressed]=replace(w,value=val)
            elif e.channel == 'LMB' and e.kind == 'down' and not self._left_down:
                self._left_down=True
                self._pressed=next((i for i,w in enumerate(self._widgets) if w.hit(*self.cursor)),None)
            elif e.channel == 'LMB' and e.kind == 'up' and self._left_down:
                i=self._pressed; self._left_down=False; self._pressed=None
                w=self._widgets[i] if i is not None else None
                valid=w is not None and w.hit(*self.cursor)
                if valid:
                    if w.kind != 'slider':
                        value=1.-w.value if w.kind == 'toggle' else 1.
                        changed |= value != w.value
                        self._widgets[i]=replace(w,value=value)
                    hit |= w.widget_id == self._target_id
                    if w.widget_id == self._target_id:
                        self._done = bool(self._widgets[i].value >= (.9 if w.kind == 'slider' else 1.))
                    else: false_clicks+=1
                    summary.append(f'{w.widget_id} released: value={self._widgets[i].value:.3f}')
                else:
                    false_clicks+=1; summary.append('release outside original widget')
        if events: self.frame_seq+=1
        return UIEffect(changed,hit,false_clicks,self._done,self._distance(),'; '.join(summary) or 'no widget effect')


class OracleRelativePolicy:
    """Evaluator-only coarse/residual demonstrations, never an observation field."""
    def __init__(self,*,overshoot_recovery=False,horizon=4):
        if not 1<=horizon<=8: raise ValueError('horizon must be 1..8')
        self.overshoot_recovery=overshoot_recovery; self.horizon=horizon; self._overshot=False

    def chunk(self,observation,oracle,state,*,chunk_id,now_ms):
        w=next(w for w in oracle.widgets if w.widget_id==oracle.target_widget_id)
        held=state.held[0]
        target=(w.bbox[2]-8,w.center[1]) if w.kind=='slider' and held else w.handle if w.kind=='slider' else w.center
        x,y=(v*255 for v in observation.cursor_uv)
        if self.overshoot_recovery and not self._overshot:
            self._overshot=True
            steps=(ActionStep('overshoot',0,min(255, max(0, target[0] + (30 if target[0] < 200 else -30))) - x, target[1] - y),)
        elif math.dist((x,y),target)>.6:
            steps=[]
            for i in range(self.horizon):
                dx,dy=target[0]-x,target[1]-y
                steps.append(ActionStep(str(i),i*50,dx,dy))
                x=min(255.,max(0.,x+dx)); y=min(255.,max(0.,y+dy))
                if math.dist((x,y),target)<=.6: break
            steps=tuple(steps)
        else:
            commands=[0]*len(PHYSICAL_CHANNELS); commands[0]=(2 if held else 1) if w.kind=='slider' else 3
            steps=(ActionStep('press-release',0,commands=tuple(commands)),)
        return ActionChunk(chunk_id,steps,len(steps),obs_id=observation.obs_id,start_ms=now_ms,
                           available_at_ms=now_ms,lease_until_ms=100_000,capabilities=SYNTHETIC_CAPABILITIES)

    def run(self,env,*,on_events=None,max_chunks=20):
        self._overshot=False
        ex=create_executor(motion=MotionSpec(), allowed=SYNTHETIC_CAPABILITIES, lease_until_ms=100_000)
        history=0; false_clicks=0; success=False
        def apply_history():
            nonlocal history,false_clicks,success
            from itertools import groupby
            events=tuple(ex.history[history:]); history=len(ex.history)
            # Observe each executed timestamp, not only the end of a trajectory.
            # Otherwise intermediate tick labels see stale pre-movement cursors.
            for _,group in groupby(events,key=lambda e:e.time_ms):
                batch=tuple(group)
                effect=on_events(batch) if on_events is not None else env.apply_events(batch)
                false_clicks+=effect.false_click
                success=success or effect.task_done
        try:
            for i in range(max_chunks):
                obs=env.observe(); ex.obs_id=obs.obs_id
                state=ex.snapshot(cursor_uv=obs.cursor_uv)
                chunk=self.chunk(obs,env.oracle_info(),state,chunk_id=f'oracle-{i}',now_ms=ex.now_ms)
                ex.submit(chunk)
                for step in chunk.steps[:chunk.commit_prefix]:
                    ex.advance(chunk.start_ms+step.offset_ms); apply_history()
                ex.advance(chunk.start_ms+chunk.steps[-1].offset_ms+50); apply_history()
                if success: break
        finally:
            ex.hard_cancel(); apply_history()
        return dict(success=success,false_clicks=false_clicks,stuck_holds=sum(ex.held),chunks_used=i+1)
