"""Protected blue capture-area frame: always on during active recording/inference, with hover/menu preview while idle. Black-frame warnings turn it red."""
from PySide6.QtCore import Qt,QRect,QRectF
from PySide6.QtGui import QPainter,QPen,QColor
from .hud import ProtectedOverlay

BORDER_COLOR='#2f80ff'
BORDER_PX=3
HOLD_NS=500_000_000   # stays this long after the hover or the menu ends

def capture_area(state,window_backend,monitor_backend):
    """Current target rect in physical pixels; unbound active-window intent has no area."""
    if state.get('target_kind')=='active_window' and not state.get('target'):return None
    if state.get('target_kind') in ('window','active_window') and state.get('target'):
        window=window_backend.status(state['target'])
        return (window.origin_x,window.origin_y,window.width,window.height) if window.valid and window.width>0 and window.height>0 else None
    from ..capture.monitor import leftmost_monitor
    monitor=leftmost_monitor(monitor_backend.monitors());return (monitor.left,monitor.top,monitor.width,monitor.height)

class HoverHold:
    """Shows on icon hover or open menu; an empty/invalid icon rect (icon in the ^ overflow flyout) never counts as hover."""
    def __init__(self):self.until=0
    def wanted(self,now_ns,icon_rect,cursor,menu_open):
        hover=icon_rect is not None and icon_rect.isValid() and not icon_rect.isEmpty() and icon_rect.contains(cursor)
        if hover or menu_open:self.until=now_ns+HOLD_NS;return True
        return now_ns<self.until

class CaptureBorder(ProtectedOverlay):
    """Frame only, no fill; click-through and excluded from capture like the other overlays."""
    def __init__(self,protection=None):
        super().__init__(protection);self.timer.stop();self.area=None;self.warning=False   # static paint: no animation timer
    def set_area(self,area):
        self.area=area
        if self.isVisible():self.anchor()
    def anchor(self,screen=None):
        rect=QRect(*self.area) if self.area is not None else self.screen_rect(screen)
        if rect is not None:self.setGeometry(rect)
    def paintEvent(self,event):
        p=QPainter(self);half=BORDER_PX/2
        p.setPen(QPen(QColor('#ff2525' if self.warning else BORDER_COLOR),BORDER_PX));p.setBrush(Qt.NoBrush);p.drawRect(QRectF(half,half,self.width()-BORDER_PX,self.height()-BORDER_PX))
