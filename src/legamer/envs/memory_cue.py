"""Torch-free memory task: cue -> occluded delay -> first-click choice.

Pre-choice actions cannot store the answer in cursor/held state. Observation goal,
choice pixels and distractors are independent of cue identity for a fixed seed.
Oracle target access belongs to training/evaluation only.
"""
import random
from dataclasses import replace
import numpy as np
from .synthetic_ui import SYNTHETIC_CAPABILITIES, SyntheticUIEnv, UIWidget
from ..core.action import ActionChunk, ActionState, ActionStep, MotionSpec, create_executor


class MemoryCueEnv:
    COLORS=(('red',(.9,.22,.18)),('blue',(.15,.45,.95)),('yellow',(.95,.8,.12)),('green',(.15,.8,.38)))
    def reset(self,seed=0,*,delay_ticks=8,cue_ticks=2,cue_index=None):
        if type(seed) is not int or type(delay_ticks) is not int or delay_ticks<4 or cue_ticks<1:raise ValueError('invalid memory episode')
        rng=random.Random(seed);colors=list(self.COLORS);rng.shuffle(colors);slots=list(range(4));rng.shuffle(slots)
        self.ui=SyntheticUIEnv();self.ui.reset(seed,'train','click')
        widgets=[]
        for i,((name,rgb),slot) in enumerate(zip(colors,slots)):
            x=24+(slot%2)*128+rng.randint(-4,4);y=32+(slot//2)*128+rng.randint(-4,4)
            widgets.append(UIWidget('m'+str(i),'click',name,rgb,'rectangle',(x,y,x+80,y+40)))
        self.ui._widgets=widgets
        chosen=rng.randrange(4) if cue_index is None else cue_index
        if type(chosen) is not int or not 0<=chosen<4:raise ValueError('invalid cue index')
        self.ui._target_id=widgets[chosen].widget_id;self.ui.cursor=(128.,224.);self.ui.goal_text='Click the button matching the earlier cue.'
        self.ui.target_version=f'memory:{seed}';self.ui._done=False;self.ui._left_down=False;self.ui._pressed=None
        self.seed=seed;self.delay_ticks=delay_ticks;self.cue_ticks=cue_ticks;self.tick=0
        self.done=False;self.success=False;self.false_clicks=0;self.clicks=0;self.choice_actions=0;self.history=0
        self.ex=create_executor(motion=MotionSpec(), allowed=SYNTHETIC_CAPABILITIES, lease_until_ms=100_000)
        return self.observe()
    @property
    def phase(self):return 'cue' if self.tick<self.cue_ticks else 'delay' if self.tick<self.cue_ticks+self.delay_ticks else 'choice'
    def observe(self):
        obs=self.ui.observe()
        if self.phase=='choice':return replace(obs,frame_seq=self.tick,obs_id=f'{self.ui.target_version}:{self.tick}')
        image=np.full((3,256,256),24,np.uint8)
        if self.phase=='cue':
            image[:,64:160,80:176]=np.rint(np.array(self.ui._target().color)*255).astype(np.uint8)[:,None,None]
        else:
            # Deterministic grayscale distractors, independent of hidden answer.
            x=(self.tick*37+self.seed*11)%220;y=(self.tick*19)%220
            image[:,y:y+24,x:x+24]=120
        return replace(obs,image=image,frame_seq=self.tick,obs_id=f'{self.ui.target_version}:{self.tick}')
    def action_state(self):
        if self.phase!='choice':return ActionState(cursor_uv=(128/255,224/255),supported=SYNTHETIC_CAPABILITIES)
        return replace(self.ex.snapshot(cursor_uv=self.ui.observe().cursor_uv),supported=SYNTHETIC_CAPABILITIES)
    def step(self,action):
        if self.done:raise RuntimeError('episode ended')
        if self.phase!='choice':
            # A hidden-state benchmark must not allow early motion/holds to encode
            # the answer in the subsequent visual/proprioception input.
            attempts=int(action.commands[0] in (1,3));self.clicks+=attempts;self.false_clicks+=attempts
        else:
            start=self.tick*50
            if self.ex.now_ms<start:self.ex.advance(start)
            self.ex.obs_id=self.ui.observe().obs_id
            a=replace(action,step_id=str(self.tick),offset_ms=0)
            chunk=ActionChunk(str(self.tick),(a,),1,obs_id=self.ex.obs_id,start_ms=start,available_at_ms=start,lease_until_ms=100_000,capabilities=SYNTHETIC_CAPABILITIES)
            self.ex.submit(chunk);self.ex.advance(start+50)
            events=tuple(self.ex.history[self.history:]);self.history=len(self.ex.history)
            effect=self.ui.apply_events(events);attempts=sum(e.kind=='up' and e.channel=='LMB' for e in events)
            self.clicks+=attempts;self.false_clicks+=effect.false_click;self.success=effect.task_done;self.choice_actions+=1
            self.done=bool(attempts or self.choice_actions>=6 or self.success)
        self.tick+=1
        return self.observe(),dict(done=self.done,success=self.success,false_clicks=self.false_clicks,clicks=self.clicks)
    def close(self):
        self.ex.hard_cancel()
        self.ui._left_down=False;self.ui._pressed=None


class MemoryCueOracle:
    """Exact scripted demonstrator, never called by the policy input assembler."""
    def act(self,env):
        if env.phase!='choice':return ActionStep('wait',0)
        x,y=env.ui.cursor;tx,ty=env.ui._target().center;commands=[0]*len(SYNTHETIC_CAPABILITIES)
        if abs(tx-x)<=2 and abs(ty-y)<=2:commands[0]=3;dx=dy=0.
        else:dx=tx-x;dy=ty-y
        return ActionStep('oracle',0,dx,dy,tuple(commands))


def balanced_memory_cases(count,*,seed_base):
    """Cross each visual layout with all4 answers; seed/distractors cannot label it."""
    if type(count) is not int or count<4 or count%4:raise ValueError('memory cases require complete groups of4')
    return tuple((seed_base+i//4,i%4) for i in range(count))
