"""Cardless top-right score line for a local scoring mod (LoopbackFeedbackBridge, mod_bridge packets only).
Same outlined cinema-subtitle type as SubtitleOverlay. Display only: it never reads the socket or writes feedback."""
import time
from PySide6.QtCore import Qt,QPointF
from PySide6.QtGui import QPainter,QColor,QPen,QFont,QPainterPath,QFontMetricsF
from .hud import ProtectedOverlay,subtitle_stroke
from .icons import ACCENT,UI_FONT
from .state import display_tag

DEEP_BLUE='#2f80ff'
NEGATIVE='#ff6b6b'
NEUTRAL='#e8ecf3'
MUTED='#c9d1dc'
SLATE='#6b7486'
LIVE_NS=5_000_000_000          # a packet within this window keeps the dot blue
STALE_OPACITY=.7
MARGIN=24                      # px from the screen's top and right edges
PAD=8                          # room for the outline and glow inside the window
OUTCOMES={'win':('WIN',ACCENT),'loss':('LOSS',NEGATIVE),'neutral':('DRAW',MUTED)}

def format_score(score):
    """1250 -> '1,250'; 125.5 -> '125.5'; 125.0 -> '125'; huge values -> 3 significant digits."""
    if abs(score)>=1e15:return f'{score:.3g}'
    if float(score).is_integer():return f'{int(score):,}'
    return f'{score:,.2f}'.rstrip('0').rstrip('.')

def format_reward(reward):
    """Sign and zero follow the shown 1-decimal value: 0.04 and -0.04 both read '0.0'."""
    shown=round(reward,1);return '0.0' if shown==0 else f'{shown:+.1f}'

def reward_color(reward):shown=round(reward,1);return ACCENT if shown>0 else NEGATIVE if shown<0 else NEUTRAL

class ScoreOverlay(ProtectedOverlay):
    """`reading` is the controller's score_hud dict (score, reward, event_tag, outcome, last_event_ns, event_count).
    Freshness is judged on this overlay's own clock when event_count changes: last_event_ns is on the capture clock."""
    def __init__(self,protection=None,clock=time.monotonic_ns):
        super().__init__(protection);self.clock=clock;self._reading={};self.seen_count=0;self.seen_ns=None
        self.setFixedSize(440,80)
        self.font=QFont(UI_FONT);self.font.setPixelSize(26);self.font.setWeight(QFont.DemiBold)
        self.small=QFont(UI_FONT);self.small.setPixelSize(15);self.small.setWeight(QFont.DemiBold)
    @property
    def reading(self):return self._reading
    @reading.setter
    def reading(self,value):
        self._reading=dict(value or {});count=self._reading.get('event_count',0)
        if count<=0:self.seen_count=0;self.seen_ns=None
        elif count!=self.seen_count:self.seen_count=count;self.seen_ns=self.clock()
        self.update()
    def has_signal(self):return self._reading.get('event_count',0)>0
    def live(self):return self.seen_ns is not None and self.clock()-self.seen_ns<LIVE_NS
    def anchor(self,screen=None):
        rect=self.screen_rect(screen)
        if rect:self.move(rect.right()-self.width()-MARGIN+1,rect.top()+MARGIN)
    def primary_runs(self):
        reward=float(self._reading.get('reward') or 0.);score=self._reading.get('score')
        runs=[] if score is None else [(format_score(score),QColor('#ffffff'))]
        return runs+[(format_reward(reward),QColor(reward_color(reward)))]
    def detail_runs(self):
        """Tag is elided on the right by measured width so the whole line fits inside the window's padding."""
        tag=display_tag(self._reading.get('event_tag'));outcome=OUTCOMES.get(self._reading.get('outcome'))
        tail=[]
        if tag and outcome:tail.append(('  ·  ',QColor(MUTED)))
        if outcome:tail.append((outcome[0],QColor(outcome[1])))
        if not tag:return tail
        metrics=QFontMetricsF(self.small);room=self.width()-2*PAD-sum(metrics.horizontalAdvance(t) for t,_ in tail)
        return [(metrics.elidedText(tag,Qt.ElideRight,room),QColor(MUTED))]+tail
    def paintEvent(self,event):
        if not self.has_signal():return
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);live=self.live()
        if not live:p.setOpacity(STALE_OPACITY)
        metrics=QFontMetricsF(self.font);baseline=PAD+metrics.ascent()
        left=self.paint_runs(p,self.primary_runs(),self.font,baseline,gap=12)
        self.paint_dot(p,QPointF(left-12,baseline-metrics.capHeight()/2),live)
        detail=self.detail_runs()
        if detail:self.paint_runs(p,detail,self.small,baseline+metrics.descent()+6+QFontMetricsF(self.small).ascent(),gap=0,width=3.)
    def paint_runs(self,p,runs,font,baseline,*,gap,width=4.5):
        """Right-aligned runs on one baseline; returns the left x of the first run."""
        metrics=QFontMetricsF(font);x=self.width()-PAD
        for text,color in reversed(runs):
            x-=metrics.horizontalAdvance(text);path=QPainterPath();path.addText(x,baseline,font,text)
            subtitle_stroke(p,path,color,width=width);x-=gap
        return x+gap
    def paint_dot(self,p,center,live):
        if live:
            for radius,alpha in ((10,40),(7.5,80)):
                glow=QColor(DEEP_BLUE);glow.setAlpha(alpha);p.setPen(Qt.NoPen);p.setBrush(glow);p.drawEllipse(center,radius,radius)
        p.setPen(QPen(QColor(6,8,12,200),2.5));p.setBrush(QColor(ACCENT if live else SLATE));p.drawEllipse(center,5,5)
