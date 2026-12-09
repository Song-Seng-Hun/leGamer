"""Click-through game overlays: the shared protected window and the bottom-center subtitle strip.
Native protection (capture exclusion + click-through) is verified before an overlay is displayed.
The input overlay lives in input_hud.py."""
import os
from PySide6.QtCore import Qt,QEvent,Signal,QTimer,QRectF,QPointF
from PySide6.QtGui import QPainter,QColor,QPen,QFont,QPainterPath,QFontMetricsF
from PySide6.QtWidgets import QWidget,QApplication
from .state import SubtitleState
from .icons import UI_FONT
from .native import OverlayProtection,native_allowed

class ProtectedOverlay(QWidget):
    """Frameless, click-through, never-focused window shown only after protection readback succeeds."""
    protection_failed=Signal(str)
    def __init__(self,protection=None):
        super().__init__(None,Qt.FramelessWindowHint|Qt.WindowStaysOnTopHint|Qt.Tool|Qt.WindowTransparentForInput|Qt.WindowDoesNotAcceptFocus)
        self.setAttribute(Qt.WA_TranslucentBackground);self.setAttribute(Qt.WA_ShowWithoutActivating)
        self.protection=protection;self.capture_excluded=False;self.protection_error='';self.ready=True
        self.timer=QTimer(self);self.timer.timeout.connect(self.update);self.timer.start(30)
    def anchor(self,screen=None):raise NotImplementedError
    def show_protected(self):
        offscreen=os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal')
        if offscreen:
            self.capture_excluded=False;self.anchor();self.show();return True
        if not native_allowed():self.hide();self.protection_error='native HUD disabled';return False
        try:
            protector=self.protection or OverlayProtection();result=protector.apply(int(self.winId()))
            self.capture_excluded=result.ok;self.protection_error=result.reason
        except (OSError,RuntimeError) as error:self.capture_excluded=False;self.protection_error=str(error)
        if not self.capture_excluded:self.hide();self.protection_failed.emit(self.protection_error);return False
        self.anchor();self.show();return True
    def event(self,event):
        result=super().event(event)
        if event.type()==QEvent.WinIdChange and getattr(self,'ready',False) and self.isVisible():
            self.hide();self.capture_excluded=False;QTimer.singleShot(0,self.show_protected)
        return result
    def screen_rect(self,screen=None):
        screen=screen or self.screen() or QApplication.primaryScreen()
        return screen.availableGeometry() if screen else None

DODGE_MARGIN=30     # px around an overlay rect that counts as "cursor near"
DODGE_OPACITY=.12   # faint trace left while dodging
DODGE_STEP=.1       # opacity change per 20 ms tick: ~180 ms for a full fade

def dodge_toward(current,rect,cursor,enabled):
    """One easing tick toward the hover-dodge opacity: faint while the cursor is near `rect` (global QRect/QRectF), else fully shown.
    Disabled (AI executing, idle) or no rect eases back to 1."""
    near=enabled and rect is not None and QRectF(rect).adjusted(-DODGE_MARGIN,-DODGE_MARGIN,DODGE_MARGIN,DODGE_MARGIN).contains(QPointF(cursor))
    target=DODGE_OPACITY if near else 1.
    return max(target,current-DODGE_STEP) if current>target else min(target,current+DODGE_STEP)

def wrap_lines(metrics,text,width,limit=2):
    """Greedy wrap on spaces (falls back to characters for long CJK runs); keeps the newest `limit` lines."""
    lines=[];current=''
    for word in text.split(' '):
        candidate=word if not current else current+' '+word
        if metrics.horizontalAdvance(candidate)<=width:current=candidate;continue
        if current:lines.append(current)
        current=''
        for char in word:
            if metrics.horizontalAdvance(current+char)>width and current:lines.append(current);current=''
            current+=char
    if current:lines.append(current)
    if len(lines)>limit:lines=lines[-limit:];lines[0]='…'+lines[0]
    return lines

def subtitle_stroke(p,path,fill,*,shadow=110,edge=225,width=4.5):
    """Cinema-subtitle text: soft drop shadow, dark round outline, then the fill. No card."""
    p.setPen(Qt.NoPen);p.setBrush(QColor(0,0,0,shadow));p.drawPath(path.translated(0,2.5))
    p.setPen(QPen(QColor(6,8,12,edge),width,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin));p.setBrush(Qt.NoBrush);p.drawPath(path)
    p.setPen(Qt.NoPen);p.setBrush(fill);p.drawPath(path)

class SubtitleOverlay(ProtectedOverlay):
    """Cinema subtitle: outlined white text, no card. Paints nothing when there is no live text."""
    def __init__(self,subtitle=None,protection=None):
        super().__init__(protection);self.subtitle=subtitle or SubtitleState();self.setFixedSize(1040,104)
        self.font=QFont(UI_FONT);self.font.setPixelSize(26);self.font.setWeight(QFont.DemiBold)
    def anchor(self,screen=None):
        rect=self.screen_rect(screen)
        if rect:self.move(rect.center().x()-self.width()//2,rect.bottom()-self.height()-48)
    def paintEvent(self,event):
        if not self.subtitle.visible or not self.subtitle.text:return
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing)
        metrics=QFontMetricsF(self.font);lines=wrap_lines(metrics,self.subtitle.text,self.width()-60)
        partial=self.subtitle.status=='partial';step=metrics.height()+4;baseline=self.height()-14-metrics.descent()
        for index,line in enumerate(reversed(lines)):
            path=QPainterPath();x=(self.width()-metrics.horizontalAdvance(line))/2;path.addText(x,baseline-index*step,self.font,line)
            subtitle_stroke(p,path,QColor(255,255,255,185) if partial else QColor('#ffffff'),shadow=70 if partial else 110,edge=150 if partial else 225)
