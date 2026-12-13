"""Protected blue capture-area frame: always on during active recording/inference, with hover/menu preview while idle. Black-frame warnings turn it red.
A small top-left badge names the target ('모니터 전체', '<game> · 창', '활성 창 대기 중') whenever the frame shows."""
from PySide6.QtCore import Qt,QRect,QRectF,QPointF
from PySide6.QtGui import QPainter,QPen,QColor,QFont,QFontMetricsF
from .hud import ProtectedOverlay
from .icons import ACCENT,UI_FONT

BORDER_COLOR='#2f80ff'
WARNING_COLOR='#ff2525'
BORDER_PX=3
HOLD_NS=500_000_000   # stays this long after the hover or the menu ends
BADGE_X,BADGE_Y=BORDER_PX+8,BORDER_PX+6
BADGE_H=22
BADGE_MAX_W=260
BADGE_PAD=9           # px left of the dot and right of the text
BADGE_DOT=6
BADGE_BG=QColor(0x15,0x1a,0x22,224)   # #151a22 at ~88%
BADGE_TEXT='#e8ecf3'

def capture_area(state,window_backend,monitor_backend):
    """Current target rect in physical pixels; unbound active-window intent has no area."""
    if state.get('recording_monitor_area') is not None:return state['recording_monitor_area']
    if state.get('target_kind')=='active_window' and not state.get('target'):return None
    if state.get('target_kind') in ('window','active_window') and state.get('target'):
        window=window_backend.status(state['target'])
        return (window.origin_x,window.origin_y,window.width,window.height) if window.valid and window.width>0 and window.height>0 else None
    from ..capture.monitor import leftmost_monitor
    monitor=leftmost_monitor(monitor_backend.monitors());return (monitor.left,monitor.top,monitor.width,monitor.height)

def border_label(state,titles=None):
    """Badge text: the controller's tracked_target_label, else a demo/menu fallback."""
    if state.get('tracked_target_label'):return state['tracked_target_label']
    if state.get('target_kind')=='window' and state.get('target'):
        title=(titles or {}).get(state['target']);return f'{title} · 창' if title else '선택한 창'
    return '활성 창 대기 중' if state.get('target_kind')=='active_window' else '모니터 전체'

class HoverHold:
    """Shows on icon hover or open menu; an empty/invalid icon rect (icon in the ^ overflow flyout) never counts as hover."""
    def __init__(self):self.until=0
    def wanted(self,now_ns,icon_rect,cursor,menu_open):
        hover=icon_rect is not None and icon_rect.isValid() and not icon_rect.isEmpty() and icon_rect.contains(cursor)
        if hover or menu_open:self.until=now_ns+HOLD_NS;return True
        return now_ns<self.until

class CaptureBorder(ProtectedOverlay):
    """Frame only, no fill, plus the target badge; click-through and excluded from capture like the other overlays.
    badge_opacity fades only the badge (recording hover-dodge); the frame always stays solid."""
    def __init__(self,protection=None):
        super().__init__(protection);self.timer.stop();self.area=None;self.warning=False;self.label='';self.detail='';self.badge_opacity=1.;self.badge_cache=(None,None)   # static paint: no animation timer
        self.font=QFont(UI_FONT);self.font.setPixelSize(12);self.font.setWeight(QFont.DemiBold)
    def set_area(self,area):
        self.area=area
        if self.isVisible():self.anchor()
    def set_label(self,text,detail=''):
        text=' '.join(str(text or '').split())
        detail=' '.join(str(detail or '').split())
        if (text,detail)!=(self.label,self.detail):
            self.label,self.detail=text,detail
            self.update()
    def set_badge_opacity(self,value):
        if value!=self.badge_opacity:self.badge_opacity=value;self.update()
    def anchor(self,screen=None):
        rect=QRect(*self.area) if self.area is not None else self.screen_rect(screen)
        if rect is not None:self.setGeometry(rect)
    def badge_text(self):
        """(elided text, badge rect) in widget coordinates; None when there is no label or no room.
        Cached per (label, width): paint and the dodge tick both ask every 20 ms."""
        key=(self.label,self.detail,self.width())
        if self.badge_cache[0]!=key:self.badge_cache=(key,self.layout_badge())
        return self.badge_cache[1]
    def layout_badge(self):
        if not self.label:return None
        room=min(440 if self.detail else BADGE_MAX_W,self.width()-2*BADGE_X)-2*BADGE_PAD-BADGE_DOT-6
        if room<=0:return None
        metrics=QFontMetricsF(self.font)
        if self.detail:
            lines=[metrics.elidedText(line,Qt.ElideRight,room) for line in (self.label,self.detail)]
            width=2*BADGE_PAD+BADGE_DOT+6+max(map(metrics.horizontalAdvance,lines))
            return '\n'.join(lines),QRectF(BADGE_X,BADGE_Y,width,2*metrics.height()+10)
        head,sep,tail=self.label.rpartition(' · ')
        keep=sep+tail if head and metrics.horizontalAdvance(sep+tail)<room/2 else ''   # a long title keeps its ' · 창' kind suffix
        text=metrics.elidedText(self.label[:len(self.label)-len(keep)],Qt.ElideRight,room-metrics.horizontalAdvance(keep))+keep
        width=2*BADGE_PAD+BADGE_DOT+6+metrics.horizontalAdvance(text)
        return text,QRectF(BADGE_X,BADGE_Y,width,BADGE_H)
    def badge_rect(self):
        badge=self.badge_text();return badge[1] if badge else None
    def paintEvent(self,event):
        p=QPainter(self);half=BORDER_PX/2;accent=WARNING_COLOR if self.warning else BORDER_COLOR
        p.setPen(QPen(QColor(accent),BORDER_PX));p.setBrush(Qt.NoBrush);p.drawRect(QRectF(half,half,self.width()-BORDER_PX,self.height()-BORDER_PX))
        badge=self.badge_text()
        if badge is None or self.badge_opacity<=0:return
        text,rect=badge;p.setRenderHint(QPainter.Antialiasing);p.setOpacity(self.badge_opacity)
        edge=QColor(accent);edge.setAlpha(170);p.setPen(QPen(edge,1));p.setBrush(BADGE_BG);p.drawRoundedRect(rect,BADGE_H/2,BADGE_H/2)
        p.setPen(Qt.NoPen);p.setBrush(QColor(WARNING_COLOR if self.warning else ACCENT))
        p.drawEllipse(QPointF(rect.left()+BADGE_PAD+BADGE_DOT/2,rect.center().y()),BADGE_DOT/2,BADGE_DOT/2)
        p.setFont(self.font);p.setPen(QColor(BADGE_TEXT))
        p.drawText(rect.adjusted(BADGE_PAD+BADGE_DOT+6,0,-BADGE_PAD+1,0),Qt.AlignVCenter|Qt.AlignLeft,text)
