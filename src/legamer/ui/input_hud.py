"""Cardless input overlay: a left-hand key block and a mouse glyph float over the game with no background.
Idle keys are faint outlines; held keys glow in ACCENT. Other keys appear briefly as small text."""
import math,time
from dataclasses import dataclass
from PySide6.QtCore import Qt,QRectF,QPointF
from PySide6.QtGui import QPainter,QColor,QPen,QFont,QPolygonF,QPainterPath,QFontMetricsF
from .hud import ProtectedOverlay
from .state import InputHudState,TrayStatus
from .icons import COLORS,ACCENT,UI_FONT

@dataclass(frozen=True)
class Variant:
    key:float   # key unit in px
    gap:float   # px between keys
    idle:float  # opacity of an idle (unpressed) key

VARIANTS={'A':Variant(24,3,.42),'B':Variant(30,4,.36),'C':Variant(38,5,.24)}
DEFAULT_VARIANT='A'
IDLE_AFTER_NS=2_000_000_000  # no input this long -> the whole overlay fades
FADE_NS=600_000_000
FADED=.35                    # overlay opacity once faded
EXTRA_NS=1_200_000_000       # how long a released extra key stays visible
WHEEL_NS=350_000_000
MAX_EXTRAS=4

# (label, width in key units, backend channel names that light the key)
ROWS=(
    (('Esc',1,('Esc',)),)+tuple((c,1,(c,)) for c in '12345'),
    (('Tab',1.5,('Tab',)),)+tuple((c,1,(c,)) for c in 'QWERT'),
    (('Caps',1.75,('CapsLock',)),)+tuple((c,1,(c,)) for c in 'ASDFG'),
    (('Shift',2.25,('LShift','RShift')),)+tuple((c,1,(c,)) for c in 'ZXCV'),
    (('Ctrl',1.25,('LCtrl','RCtrl')),('Alt',1.25,('LAlt','RAlt')),('Space',4.25,('Space',))))
MOUSE_KEYS=('LMB','RMB','MMB','X1','X2')
CLUSTER=frozenset(name for row in ROWS for _,_,names in row for name in names)|frozenset(MOUSE_KEYS)
EXTRA_LABELS={'Left':'←','Right':'→','Up':'↑','Down':'↓','Backspace':'Bksp','Delete':'Del','PageUp':'PgUp','PageDown':'PgDn'}
SHADOW=QColor(4,6,10)

def outlined_text(p,rect,label,font,fill,strength=1.):
    """Text with a dark outline and drop shadow so it reads on any background."""
    metrics=QFontMetricsF(font);path=QPainterPath()
    path.addText(rect.center().x()-metrics.horizontalAdvance(label)/2,rect.center().y()+(metrics.ascent()-metrics.descent())/2,font,label)
    shadow=QColor(SHADOW);shadow.setAlphaF(.45*strength);p.setPen(Qt.NoPen);p.setBrush(shadow);p.drawPath(path.translated(0,1.5))
    edge=QColor(SHADOW);edge.setAlphaF(.8*strength)
    p.setPen(QPen(edge,3,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin));p.setBrush(Qt.NoBrush);p.drawPath(path)
    color=QColor(fill);color.setAlphaF(color.alphaF()*strength);p.setPen(Qt.NoPen);p.setBrush(color);p.drawPath(path)

def outline(p,path,idle):
    """Faint idle outline: soft dark shadow under a thin white stroke."""
    shadow=QColor(SHADOW);shadow.setAlphaF(.5*idle);p.setBrush(Qt.NoBrush)
    p.setPen(QPen(shadow,3));p.drawPath(path.translated(0,1))
    p.setPen(QPen(QColor(255,255,255,int(255*idle)),1.2));p.drawPath(path)

def glow_fill(p,path):
    for width,alpha in ((10,22),(6,45),(3,80)):
        glow=QColor(ACCENT);glow.setAlpha(alpha);p.setPen(QPen(glow,width,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin));p.setBrush(Qt.NoBrush);p.drawPath(path)
    p.setPen(QPen(QColor(255,255,255,150),1));p.setBrush(QColor(ACCENT));p.drawPath(path)

def keycap(p,rect,label,lit,font,idle):
    path=QPainterPath();path.addRoundedRect(rect,5,5)
    if lit:
        glow_fill(p,path);p.setFont(font);p.setPen(QColor('#071017'));p.drawText(rect,Qt.AlignCenter,label);return
    outline(p,path,idle);outlined_text(p,rect,label,font,QColor(255,255,255),idle)

def chevron(p,center,size,up,strength):
    if strength<=0:return
    s=-1 if up else 1;color=QColor(ACCENT);color.setAlphaF(strength)
    points=[center+QPointF(-size,-s*size*.5),center+QPointF(0,s*size*.5),center+QPointF(size,-s*size*.5)]
    p.setPen(QPen(color,2.2,Qt.SolidLine,Qt.RoundCap,Qt.RoundJoin));p.setBrush(Qt.NoBrush);p.drawPolyline(QPolygonF(points))

class InputOverlay(ProtectedOverlay):
    """Left-hand gaming block (Esc..5 / Tab..T / Caps..G / Shift..V / Ctrl Alt Space), mouse, motion arrow, status dot."""
    def __init__(self,input_state=None,protection=None,variant=DEFAULT_VARIANT):
        super().__init__(protection);self.inputs=input_state or InputHudState();self.variant=VARIANTS[variant]
        k=self.variant.key;self.pad=10;self.status_h=round(k*.8)
        self.key_font=QFont(UI_FONT);self.key_font.setPixelSize(max(9,round(k*.4)));self.key_font.setBold(True)
        self.small_font=QFont(UI_FONT);self.small_font.setPixelSize(max(8,round(k*.33)));self.small_font.setBold(True)
        self.keys=self.layout_keys();right=max(rect.right() for rect,_,_ in self.keys)
        top=self.pad+self.status_h;self.mouse=QRectF(right+k*.95,top,k*1.6,k*2.7)
        self.arrow=QPointF(self.mouse.center().x(),(self.mouse.bottom()+self.keys[-1][0].bottom())/2+k*.35)
        self.setFixedSize(math.ceil(self.mouse.right()+k*.75+self.pad),math.ceil(self.keys[-1][0].bottom()+self.pad+4))
        self.setToolTip('입력 미리보기 · 읽기 전용 폴링, 훈련 레이블 아님')
    def layout_keys(self):
        k,g=self.variant.key,self.variant.gap;keys=[];y=self.pad+self.status_h
        for row in ROWS:
            x=self.pad
            for label,units,names in row:width=units*k+(units-1)*g;keys.append((QRectF(x,y,width,k),label,names));x+=width+g
            y+=k+g
        return keys
    def anchor(self,screen=None):
        rect=self.screen_rect(screen)
        if rect:self.move(rect.right()-self.width()-24,rect.bottom()-self.height()-24)
    def presence(self,now_ns):
        """1.0 while there is input; fades to FADED after IDLE_AFTER_NS without any."""
        idle=self.inputs.idle_ns(now_ns)
        if idle<=IDLE_AFTER_NS:return 1.
        return 1-(1-FADED)*min(1.,(idle-IDLE_AFTER_NS)/FADE_NS)
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);now=time.monotonic_ns();pressed=self.inputs.pressed
        self.paint_status(p)
        p.setOpacity(self.presence(now));idle=self.variant.idle
        for rect,label,names in self.keys:keycap(p,rect,label,any(n in pressed for n in names),self.key_font if len(label)==1 else self.small_font,idle)
        self.paint_mouse(p,pressed,now);self.paint_arrow(p,now);self.paint_extras(p,now)
    def paint_status(self,p):
        status=self.inputs.status;color=QColor(COLORS[status.value]);y=self.pad+self.status_h/2-2
        if status==TrayStatus.RECORDING:color.setAlphaF(.55+.45*(.5+.5*math.sin(time.monotonic()*4)))
        p.setPen(QPen(QColor(SHADOW.red(),SHADOW.green(),SHADOW.blue(),150),2));p.setBrush(color);p.drawEllipse(QPointF(self.pad+5,y),4,4)
        label={'recording':'REC','paused_focus':'PAUSED','executing':'EXEC','error':'ERROR'}.get(status.value,'IDLE')
        width=QFontMetricsF(self.small_font).horizontalAdvance(label)
        outlined_text(p,QRectF(self.pad+14,y-8,width,16),label,self.small_font,QColor(232,236,243,215))
    def paint_mouse(self,p,pressed,now):
        r=self.mouse;split=r.top()+r.height()*.42;mid=r.center().x();idle=self.variant.idle;k=self.variant.key
        body=QPainterPath();body.addRoundedRect(r,r.width()/2,r.width()/2)
        for name,half in (('LMB',QRectF(r.left(),r.top(),r.width()/2,split-r.top())),('RMB',QRectF(mid,r.top(),r.width()/2,split-r.top()))):
            if name in pressed:clip=QPainterPath();clip.addRect(half.adjusted(.75,.75,-.75,-.75));glow_fill(p,body.intersected(clip))
        outline(p,body,idle);seams=QPainterPath();seams.moveTo(r.left()+1,split);seams.lineTo(r.right()-1,split)
        seams.moveTo(mid,r.top()+1);seams.lineTo(mid,split);outline(p,seams,idle)
        wheel=QPainterPath();wheel.addRoundedRect(QRectF(mid-k*.11,r.top()+k*.3,k*.22,k*.5),k*.11,k*.11)
        if 'MMB' in pressed:glow_fill(p,wheel)
        else:p.setPen(Qt.NoPen);p.setBrush(QColor(SHADOW.red(),SHADOW.green(),SHADOW.blue(),int(200*idle)));p.drawPath(wheel);outline(p,wheel,idle)
        for name,offset in (('X2',.47),('X1',.47+.24)):
            side=QPainterPath();side.addRoundedRect(QRectF(r.left()-k*.3,r.top()+r.height()*offset,k*.18,k*.5),k*.09,k*.09)
            if name in pressed:glow_fill(p,side)
            else:outline(p,side,idle)
        x=r.right()+k*.38;wheel_y=r.top()+k*.55
        chevron(p,QPointF(x,wheel_y-k*.22),k*.16,True,self.inputs.wheel_flash('up',now,WHEEL_NS))
        chevron(p,QPointF(x,wheel_y+k*.22),k*.16,False,self.inputs.wheel_flash('down',now,WHEEL_NS))
    def paint_arrow(self,p,now):
        center=self.arrow;radius=self.variant.key*.55;tick=QColor(255,255,255,int(150*self.variant.idle))
        for angle in range(0,360,90):
            u=QPointF(math.cos(math.radians(angle)),math.sin(math.radians(angle)));p.setPen(QPen(tick,1.4));p.drawLine(center+u*(radius-4),center+u*(radius-1))
        vx,vy=self.inputs.current_vector(now);length=math.hypot(vx,vy)
        if length<=.05:return
        ux,uy=vx/length,vy/length;strength=min(1.,length/10);color=QColor(ACCENT);color.setAlphaF(.35+.65*strength)
        tip=center+QPointF(ux,uy)*(radius*.35+radius*.5*strength);tail=center-QPointF(ux,uy)*4
        shadow=QColor(SHADOW);shadow.setAlphaF(.5*strength);p.setPen(QPen(shadow,5,Qt.SolidLine,Qt.RoundCap));p.drawLine(tail+QPointF(0,1),tip+QPointF(0,1))
        p.setPen(QPen(color,2.4,Qt.SolidLine,Qt.RoundCap));p.drawLine(tail,tip);p.setPen(Qt.NoPen);p.setBrush(color)
        p.drawPolygon(QPolygonF([tip+QPointF(ux,uy)*3,tip-QPointF(ux*5-uy*4.5,uy*5+ux*4.5),tip-QPointF(ux*5+uy*4.5,uy*5-ux*4.5)]))
    def paint_extras(self,p,now):
        """Keys outside the block (F-keys, arrows, Enter, ...) as small transient text on the status line, newest rightmost."""
        metrics=QFontMetricsF(self.key_font);x=self.mouse.right()+self.variant.key*.75;y=self.pad+self.status_h/2-2
        for name,strength in self.inputs.recent(now,EXTRA_NS,CLUSTER)[:MAX_EXTRAS]:
            label=EXTRA_LABELS.get(name,name);width=metrics.horizontalAdvance(label);x-=width
            outlined_text(p,QRectF(x,y-9,width,18),label,self.key_font,QColor(ACCENT),strength);x-=self.variant.key*.4
