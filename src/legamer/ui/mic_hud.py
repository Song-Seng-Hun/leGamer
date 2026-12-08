"""Cardless mic meter: a small mic glyph over a thin stack of segments that light bottom-to-top.
Recorder-only display; no STT, device polling or audio capture here. Same visual language as InputOverlay."""
import time
from PySide6.QtCore import Qt,QRectF,QPointF
from PySide6.QtGui import QPainter,QColor,QPen,QPainterPath
from .hud import ProtectedOverlay
from .icons import ACCENT,COLORS
from .input_hud import SHADOW,outline

DEEP_BLUE='#2f80ff'
QUIET=COLORS['paused_focus']    # amber
ERROR=COLORS['error']           # red
WIDTH,HEIGHT=18,80
SEGMENTS=7
SEG_H,SEG_GAP=6,2
FLOOR_DB=-60.                   # level 0; 0 dBFS is level 1
SPEAKING_DB=-45.                # same threshold the capture sidecar uses for "loud"
PEAK_HOLD_NS=700_000_000
IDLE_OPACITY=.55
EDGE=4                          # px from the screen's right edge: the meter sits in InputOverlay's 24 px gutter

def level_of(rms_db):return max(0.,min(1.,(rms_db-FLOOR_DB)/-FLOOR_DB))

class MicOverlay(ProtectedOverlay):
    """`reading` keeps the sidecar meter dict (rms_db, too_quiet, device, error); setting it refreshes peak-hold and tooltip."""
    def __init__(self,protection=None,clock=time.monotonic_ns):
        super().__init__(protection);self.clock=clock;self.peak=0.;self.peak_ns=0;self._reading={}
        self.setFixedSize(WIDTH,HEIGHT);self.reading={}
    @property
    def reading(self):return self._reading
    @reading.setter
    def reading(self,value):
        self._reading=value or {};now=self.clock();level=self.level()
        if level>=self.peak or now-self.peak_ns>PEAK_HOLD_NS:self.peak=level;self.peak_ns=now
        self.setToolTip(self.tooltip())
    def level(self):return 0. if self._reading.get('error') else level_of(self._reading.get('rms_db',-120.))
    def state(self):
        if self._reading.get('error'):return 'error'
        if self._reading.get('too_quiet'):return 'quiet'
        return 'speaking' if self._reading.get('rms_db',-120.)>SPEAKING_DB else 'idle'
    def tooltip(self):
        device=self._reading.get('device') or '마이크';error=self._reading.get('error')
        if error:return f'마이크 오류 · {device}\n{error}'
        status='입력이 너무 작아요' if self._reading.get('too_quiet') else '녹음 중'
        return f'{device}\n{status} · {self._reading.get("rms_db",-120.):.0f} dB'
    def anchor(self,screen=None):
        rect=self.screen_rect(screen)
        if rect:self.move(rect.right()-EDGE-self.width()+1,rect.bottom()-self.height()-24)   # bottom-aligned with InputOverlay
    def segment_rect(self,index):
        """index 0 is the bottom segment."""
        bottom=HEIGHT-3-index*(SEG_H+SEG_GAP);return QRectF(5,bottom-SEG_H,WIDTH-10,SEG_H)
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);state=self.state()
        p.setOpacity(1. if state in ('speaking','error') else IDLE_OPACITY)
        self.paint_glyph(p,state);self.paint_segments(p,state)
    def paint_glyph(self,p,state):
        color=QColor({'error':ERROR,'quiet':QUIET,'speaking':ACCENT}.get(state,'#e8ecf3'));cx=WIDTH/2
        body=QPainterPath();body.addRoundedRect(QRectF(cx-3,3,6,10),3,3)
        stand=QPainterPath();stand.moveTo(cx-5.5,9);stand.cubicTo(cx-5.5,16.5,cx+5.5,16.5,cx+5.5,9)
        stand.moveTo(cx,15);stand.lineTo(cx,18.5);stand.moveTo(cx-3,18.5);stand.lineTo(cx+3,18.5)
        if state=='speaking':
            for width,alpha in ((7,30),(4,60)):
                glow=QColor(ACCENT);glow.setAlpha(alpha);p.setPen(QPen(glow,width,Qt.SolidLine,Qt.RoundCap));p.setBrush(Qt.NoBrush);p.drawPath(body)
        shadow=QColor(SHADOW);shadow.setAlphaF(.6);p.setBrush(Qt.NoBrush)
        for path in (body,stand):p.setPen(QPen(shadow,3.2,Qt.SolidLine,Qt.RoundCap));p.drawPath(path.translated(0,1))
        p.setBrush(color if state!='idle' else Qt.NoBrush);p.setPen(QPen(color,1.4,Qt.SolidLine,Qt.RoundCap));p.drawPath(body)
        p.setBrush(Qt.NoBrush);p.drawPath(stand)
        if state=='error':
            for pen in (QPen(shadow,3.4,Qt.SolidLine,Qt.RoundCap),QPen(QColor(ERROR),1.8,Qt.SolidLine,Qt.RoundCap)):
                p.setPen(pen);p.drawLine(QPointF(2.5,2.5),QPointF(WIDTH-2.5,19.5))
        if state=='quiet':
            p.setPen(QPen(QColor(SHADOW),1.2));p.setBrush(QColor(QUIET));p.drawEllipse(QPointF(WIDTH-3,4),2.6,2.6)
    def paint_segments(self,p,state):
        lit=round(self.level()*SEGMENTS);held=round(self.peak*SEGMENTS)-1
        for index in range(SEGMENTS):
            rect=self.segment_rect(index);path=QPainterPath();path.addRoundedRect(rect,1.5,1.5)
            if state=='error':
                edge=QColor(ERROR);edge.setAlpha(150);p.setPen(QPen(edge,1));p.setBrush(Qt.NoBrush);p.drawPath(path);continue
            if index<lit:
                if state=='speaking':
                    glow=QColor(ACCENT);glow.setAlpha(55);p.setPen(QPen(glow,4));p.setBrush(Qt.NoBrush);p.drawPath(path)
                p.setPen(QPen(QColor(255,255,255,110),.8));p.setBrush(QColor(DEEP_BLUE if index<SEGMENTS//2 else ACCENT));p.drawPath(path);continue
            if index==held:
                p.setPen(Qt.NoPen);p.setBrush(QColor(ACCENT));p.drawRoundedRect(QRectF(rect.left(),rect.top(),rect.width(),2),1,1);continue
            outline(p,path,.32)
