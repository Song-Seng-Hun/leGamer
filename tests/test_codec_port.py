"""Pure codec regressions ported from H-nets; no neural tests/imports."""
import unittest
from legamer.core.codec import (
    CHANNELS,KEYBOARD,MODIFIERS,MOTION,ZERO,ActionState,ActionStep,ActionChunk,
    ActionConflict,VirtualExecutor,RawEvent,compile_raw_events,encode_chunk,decode_chunk,
)


def commands(**values):
    c = [0] * 63
    for key, value in values.items():
        c[CHANNELS.index(key)] = value
    return tuple(c)


def step(sid='s0', offset=0, **kw):
    return ActionStep(sid, offset, **kw)


def chunk(steps, cid='c0', k=None, **kw):
    return ActionChunk(cid, tuple(steps), len(steps) if k is None else k, **kw)


class CodecTests(unittest.TestCase):
    def test_codebook_and_serialization(self):
        self.assertEqual((len(CHANNELS), len(KEYBOARD), len(MOTION.values)), (63,60,33))
        self.assertEqual(len(set(CHANNELS)),63)
        self.assertEqual(MOTION.values,tuple(sorted(set(MOTION.values))))
        for i, value in enumerate(MOTION.values):
            self.assertEqual(MOTION.quantize(value),i)
            self.assertEqual(MOTION.quantize(-value),32-i)
            lo,hi=MOTION.cell_bounds(i)
            for x in (lo,hi,(lo+hi)/2):
                self.assertLessEqual(abs(x-value),MOTION.error_bound(i)+1e-9)
        self.assertEqual(MOTION.quantize(999),32)
        self.assertEqual(MOTION.quantize(-999),0)
        self.assertEqual(MOTION.quantize(.5),ZERO)
        self.assertEqual(MOTION.quantize(-.5),ZERO)
        with self.assertRaises(ValueError): MOTION.quantize(float('nan'))
        a=chunk([step(),step('s1',50,text='한글🙂')])
        self.assertEqual(decode_chunk(encode_chunk(a)),a)
        with self.assertRaises(ValueError): decode_chunk('{"unexpected": 1}')

    def test_state_table_and_pending(self):
        for held in (False,True):
            for cmd in range(4):
                state=ActionState(held=(held,)+(False,)*62,owned=(held,)+(False,)*62)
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
        cases=[(dict(dx=MOTION.quantize(8),commands=commands(LMB=3)),['move','down','up']),
               (dict(dx=MOTION.quantize(8),commands=commands(LMB=1)),['down','move']),
               (dict(commands=commands(LCtrl=1,C=3)),['down','down','up'])]
        for fields,kinds in cases:
            ex=VirtualExecutor(); ex.submit(chunk([step(**fields)])); ex.advance(40)
            self.assertEqual([e.kind for e in ex.history],kinds)
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0)
        ex.submit(chunk([step('end',dx=MOTION.quantize(8),commands=commands(LMB=2))],cid='end'))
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
        held=list((False,)*63); held[CHANNELS.index('W')]=True
        ex=VirtualExecutor(state=ActionState(held=tuple(held)))
        ex.submit(chunk([step(commands=commands(LMB=1))])); ex.advance(0); ex.hard_cancel()
        self.assertTrue(ex.held[CHANNELS.index('W')]); self.assertFalse(ex.held[0])
        self.assertEqual([e.channel for e in ex.history if e.kind=='up'],['LMB'])
        ex=VirtualExecutor(lease_until_ms=20)
        ex.submit(chunk([step(commands=commands(LMB=3))],lease_until_ms=20)); ex.advance(60)
        self.assertEqual([(e.kind,e.time_ms) for e in ex.history],[('down',0),('up',20)])
        ex=VirtualExecutor(); ex.submit(chunk([step(commands=commands(LCtrl=1,C=3)),step('release',10,commands=commands(LCtrl=2))]))
        ex.advance(40)
        self.assertEqual([(e.kind,e.channel) for e in ex.history][-2:],[('up','C'),('up','LCtrl')])

    def test_prefix_replacement_and_history(self):
        for h in (4,8):
            ex=VirtualExecutor()
            ex.submit(chunk([step(str(i),i*50,dx=MOTION.quantize(1)) for i in range(h)],k=2))
            ex.advance(50)
            ex.submit(chunk([step('replacement',50,dy=MOTION.quantize(2))],cid='new',start_ms=50))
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
        for kw in [dict(source='wrong'),dict(target='wrong'),dict(obs_id='old'),dict(profile='game_raw_counts')]:
            with self.assertRaises(ActionConflict): VirtualExecutor().submit(chunk([step()],**kw))
        ex=VirtualExecutor(); a=chunk([step(dx=MOTION.quantize(1))])
        ex.submit(a); ex.advance(0); ex.submit(a); ex.advance(0)
        self.assertEqual(len(ex.history),1)
        allowed=(False,)+(True,)*62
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
        with self.assertRaises(ValueError): step(text='a',dx=MOTION.quantize(1))
        ex=VirtualExecutor()
        for kind in ('IDLE','PAD','NO_UPDATE','SOURCE_MISSING'):
            ex.submit(chunk([step(kind,kind=kind)],cid=kind)); ex.advance(0)
        self.assertFalse(ex.history)



