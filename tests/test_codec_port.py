"""Pure codec regressions ported from H-nets; no neural tests/imports."""
import unittest
from legamer.core.codec import KEYBOARD, MODIFIERS, ActionConflict, VirtualExecutor, RawEvent, compile_raw_events, encode_chunk, decode_chunk
from legamer.core.action import ActionState, ActionStep, ActionChunk, MotionSpec
from legamer.core.action_registry import PHYSICAL_CHANNELS as CHANNELS


def _fixture_action_chunk(*args, **kwargs):
    from legamer.core.action import ActionChunk as Chunk
    kwargs.setdefault('capabilities', (True,) * 112)
    return Chunk(*args, **kwargs)


def commands(**values):
    c = [0]*112
    for key, value in values.items():
        c[CHANNELS.index(key)] = value
    return tuple(c)


def step(sid='s0', offset=0, **kw):
    return ActionStep(sid, offset, **kw)


def chunk(steps, cid='c0', k=None, **kw):
    return _fixture_action_chunk(cid, tuple(steps), len(steps) if k is None else k, **kw)


class CodecTests(unittest.TestCase):
    def test_fractional_motion_and_serialization(self):
        self.assertEqual(len(CHANNELS), 112)
        self.assertEqual(len(set(CHANNELS)), 112)
        a = chunk([step(dx=-.5, dy=.25), step('s1', 50, text='한글🙂')])
        self.assertEqual(decode_chunk(encode_chunk(a)), a)
        with self.assertRaises(ValueError):
            step(dx=float('nan'))
        with self.assertRaises(ValueError):
            chunk([step(dx=257)])
        with self.assertRaises(ValueError):
            decode_chunk('{"unexpected": 1}')

    def test_state_table_and_pending(self):
        for held in (False,True):
            for cmd in range(4):
                state=ActionState(held=(held,)+(False,)*111,owned=(held,)+(False,)*111)
                ex=VirtualExecutor(state=state)
                ex.submit(chunk([step(commands=commands(LMB=cmd))]))
                if held and cmd==3:
                    with self.assertRaises(ActionConflict): ex.advance(0)
                    self.assertTrue(ex.held[0]); continue
                ex.advance(0)
                expected=held if cmd==0 else cmd in (1,3)
                self.assertEqual(ex.held[0],expected)
                ex.advance(40)
                self.assertEqual(ex.held[0],False if cmd==3 else expected)
        ex=VirtualExecutor()
        ex.submit(chunk([step(commands=commands(LMB=3))])); ex.advance(0)
        ex.submit(chunk([step('s1',commands=commands(LMB=3))],cid='new'))
        with self.assertRaises(ActionConflict): ex.advance(0)
        ex.advance(40)
        self.assertFalse(ex.held[0])
        for cmd in (0,1,2):
            ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LMB=3))])); ex.advance(0)
            ex.submit(chunk([step('pending',commands=commands(LMB=cmd))],cid='pending'))
            if cmd==1:
                with self.assertRaises(ActionConflict): ex.advance(0)
            else: ex.advance(0)
            ex.advance(40)
            self.assertFalse(ex.held[0])

    def test_golden_joint_order(self):
        cases=[(dict(dx=(8),commands=commands(LMB=3)),['move','down','up']),
               (dict(dx=(8),commands=commands(LMB=1)),['down','move']),
               (dict(commands=commands(LCtrl=1,C=3)),['down','down','up'])]
        for fields,kinds in cases:
            ex=VirtualExecutor(); ex.submit(chunk([step(**fields)])); ex.advance(40)
            self.assertEqual([e.kind for e in ex.history],kinds)
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0)
        ex.submit(chunk([step('end',dx=(8),commands=commands(LMB=2))],cid='end'))
        ex.advance(0)
        self.assertEqual([e.kind for e in ex.history][-2:],['move','up'])
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LCtrl=1,C=3,LMB=3,W=1))]))
        ex.advance(40)
        self.assertEqual(ex.history[0].channel,'LCtrl')
        self.assertTrue(ex.held[CHANNELS.index('W')])

    def test_replan_cancel_timeout_and_tie(self):
        ex=VirtualExecutor(pulse_ms=50)
        ex.submit(chunk([step(commands=commands(LMB=3))])); ex.advance(0)
        ex.submit(chunk([step('again',50,commands=commands(LMB=1))],cid='next'))
        ex.advance(50)
        self.assertEqual([e.kind for e in ex.history],['down','up','down'])
        self.assertTrue(ex.held[0]); ex.advance(90); self.assertTrue(ex.held[0])
        ex.hard_cancel(); self.assertFalse(any(ex.held))
        held=list((False,)*112); held[CHANNELS.index('W')]=True
        ex=VirtualExecutor(state=ActionState(held=tuple(held)))
        ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0); ex.hard_cancel()
        self.assertTrue(ex.held[CHANNELS.index('W')]); self.assertFalse(ex.held[0])
        self.assertEqual([e.channel for e in ex.history if e.kind=='up'],['LMB'])
        ex=VirtualExecutor(lease_until_ms=20)
        ex.submit(chunk([step(commands=commands(LMB=3))],lease_until_ms=20)); ex.advance(60)
        self.assertEqual([(e.kind,e.time_ms) for e in ex.history],[('down',0),('up',20)])
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LCtrl=1,C=3)),step('release',50,commands=commands(LCtrl=2))]))
        ex.advance(50)
        self.assertEqual([(e.kind,e.channel) for e in ex.history][-2:],[('up','C'),('up','LCtrl')])

    def test_prefix_replacement_and_history(self):
        for h in (4,8):
            ex=VirtualExecutor()
            ex.submit(chunk([step(str(i),i*50,dx=(1)) for i in range(h)],k=2))
            ex.advance(50)
            ex.submit(chunk([step('replacement',50,dy=(2))],cid='new',start_ms=50))
            ex.advance(500)
            self.assertEqual(len(ex.history),3)
            self.assertEqual([e.value for e in ex.history],[(1,0),(1,0),(0,2)])

    def test_raw_fidelity(self):
        raw=tuple(RawEvent(t,k,'LMB',0) for t,k in [(0,'down'),(10,'up'),(20,'down'),(30,'up')])
        result=compile_raw_events(raw)
        self.assertEqual(result.raw,raw); self.assertTrue(result.unsupported)
        raw=(RawEvent(0,'wheel','',1),RawEvent(10,'wheel','',-1))
        self.assertTrue(compile_raw_events(raw).unsupported)
        raw=(RawEvent(0,'down','A',0),RawEvent(10,'up','A',0))
        result=compile_raw_events(raw)
        self.assertFalse(result.unsupported)
        self.assertEqual(result.steps[0].commands[CHANNELS.index('A')],3)
        raw = (RawEvent(0,'down','A'), RawEvent(5,'down','B'),
               RawEvent(10,'up','A'), RawEvent(15,'up','B'),
               RawEvent(50,'down','A'))
        result = compile_raw_events(raw)
        self.assertEqual(result.raw, raw)
        self.assertFalse(result.unsupported)
        self.assertEqual(result.steps[0].commands[CHANNELS.index('A')], 3)
        self.assertEqual(result.steps[0].commands[CHANNELS.index('B')], 3)
        self.assertEqual(result.steps[1].commands[CHANNELS.index('A')], 1)
        raw=(RawEvent(0,'move','',(8,0)),RawEvent(10,'down','LMB'),RawEvent(30,'up','LMB'))
        self.assertFalse(compile_raw_events(raw).unsupported)
        raw=(RawEvent(0,'down','A'),RawEvent(60,'down','A'))
        self.assertTrue(compile_raw_events(raw).unsupported)

    def test_execution_boundary_and_dedup(self):
        raw_counts = MotionSpec('GAME_RAW_COUNTS', 'raw_count', coordinate_transform_id='raw-counts:test')
        for kw in [dict(source='wrong'), dict(target='wrong'), dict(obs_id='old'),
                   dict(profile='game_raw_counts', motion=raw_counts)]:
            proposal = chunk([step()], **kw)
            with self.assertRaises(ActionConflict):
                VirtualExecutor().submit(proposal)
        ex=VirtualExecutor(); a=chunk([step(dx=(1))])
        ex.submit(a); ex.advance(0); ex.submit(a); ex.advance(0)
        self.assertEqual(len(ex.history),1)
        allowed=(False,)+(True,)*111
        ex=VirtualExecutor(allowed=allowed)
        ex.submit(chunk([step(commands=commands(LMB=1))]))
        with self.assertRaises(ActionConflict): ex.advance(0)
        self.assertFalse(any(ex.held))
        ex=VirtualExecutor(); ex.submit(a); ex.obs_id='changed'
        with self.assertRaises(ActionConflict): ex.advance(0)

    def test_unicode_and_kind_boundaries(self):
        for text in ('한글🙂',''):
            a=chunk([step(text=text)])
            self.assertEqual(decode_chunk(encode_chunk(a)),a)
            ex=VirtualExecutor(text_focus=True); ex.submit(a); ex.advance(0)
            self.assertEqual(ex.history[0].value,text)
        with self.assertRaises(ValueError): step(text='가'*1000)
        ex=VirtualExecutor(text_focus=True)
        ex.submit(chunk([step(commands=commands(LCtrl=1))])); ex.advance(0)
        ex.submit(chunk([step('text',text='한글')],cid='text'))
        with self.assertRaises(ActionConflict): ex.advance(0)
        with self.assertRaises(ValueError): step(text='a',dx=(1))
        ex=VirtualExecutor()
        for kind in ('IDLE','PAD','NO_UPDATE','SOURCE_MISSING'):
            ex.submit(chunk([step(kind,kind=kind)],cid=kind)); ex.advance(0)
        self.assertFalse(ex.history)



