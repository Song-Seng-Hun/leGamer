"""Offscreen verification composite: a painted mock game scene with the real overlay widgets on top."""
import math,random
from PySide6.QtCore import Qt,QRectF,QPointF
from PySide6.QtGui import QPainter,QColor,QPen,QLinearGradient,QRadialGradient,QPainterPath,QImage,QFont,QPolygonF
from PySide6.QtWidgets import QWidget
from .icons import tray_icon,UI_FONT

TASKBAR=40

def widget_image(widget):
    """Render a translucent widget (and children) without any window background."""
    image=QImage(widget.size(),QImage.Format_ARGB32_Premultiplied);image.fill(Qt.transparent)
    widget.render(image,renderFlags=QWidget.DrawChildren);return image

def ridge(p,w,base,amp,seed,color):
    path=QPainterPath();path.moveTo(0,base)
    for x in range(0,w+20,20):path.lineTo(x,base-amp*(.55+.45*math.sin(x*.011+seed)*math.cos(x*.004+seed*2)))
    path.lineTo(w,base+400);path.lineTo(0,base+400);path.closeSubpath();p.setPen(Qt.NoPen);p.setBrush(color);p.drawPath(path)

def paint_clutter(p,w,h):
    """Bright, busy ground on the right so overlay readability is judged on a hard background."""
    pool=QRadialGradient(QPointF(w*.86,h*.84),w*.2);pool.setColorAt(0,QColor(255,214,140,230));pool.setColorAt(.5,QColor(255,120,90,120));pool.setColorAt(1,QColor(255,120,90,0))
    p.setPen(Qt.NoPen);p.setBrush(pool);p.drawEllipse(QPointF(w*.86,h*.84),w*.2,w*.2)
    rng=random.Random(5)  # fixed seed: identical preview every run
    for _ in range(45):
        color=QColor(rng.choice(('#ffffff','#ffd166','#5ee6ff','#ff5d8f','#2a1f4f','#0b0a18')));color.setAlpha(rng.randint(60,200))
        p.setBrush(color);p.drawEllipse(QPointF(rng.uniform(w*.55,w),rng.uniform(h*.6,h)),*(rng.uniform(2,9),)*2)
    for _ in range(700):
        p.setBrush(QColor(rng.randint(0,255),rng.randint(0,255),rng.randint(120,255),rng.randint(60,180)))
        p.drawRect(QRectF(rng.uniform(w*.5,w),rng.uniform(h*.55,h),2,2))

def paint_game_scene(p,w,h):
    sky=QLinearGradient(0,0,0,h*.62)
    for stop,color in ((0,'#141b4a'),(.45,'#5a2b7a'),(.78,'#d4547a'),(1,'#ffb36b')):sky.setColorAt(stop,QColor(color))
    p.fillRect(0,0,w,h,sky)
    sun=QRadialGradient(QPointF(w*.68,h*.5),180);sun.setColorAt(0,QColor(255,230,170,255));sun.setColorAt(.25,QColor(255,190,120,200));sun.setColorAt(1,QColor(255,140,120,0))
    p.setPen(Qt.NoPen);p.setBrush(sun);p.drawEllipse(QPointF(w*.68,h*.5),180,180)
    for i in range(60):
        x=(i*197)%w;y=(i*89)%int(h*.3);p.setBrush(QColor(255,255,255,40+(i*37)%120));p.drawEllipse(QPointF(x,y),1.1,1.1)
    ridge(p,w,h*.50,90,1.3,QColor('#7a3d86'));ridge(p,w,h*.56,70,2.7,QColor('#4b2a6e'));ridge(p,w,h*.62,50,4.1,QColor('#2a1f4f'))
    ground=QLinearGradient(0,h*.6,0,h);ground.setColorAt(0,QColor('#1b1840'));ground.setColorAt(1,QColor('#0b2a36'))
    p.setBrush(ground);p.drawRect(QRectF(0,h*.62,w,h*.38))
    horizon=h*.62;vanish=QPointF(w*.5,horizon)
    for i in range(-14,15):
        glow=QColor(64,224,208,70 if i%2 else 110);p.setPen(QPen(glow,1));p.drawLine(vanish,QPointF(w*.5+i*120,h))
    for k in range(1,12):
        y=horizon+(h-horizon)*(k/12)**2;p.setPen(QPen(QColor(64,224,208,30+k*8),1));p.drawLine(QPointF(0,y),QPointF(w,y))
    paint_clutter(p,w,h)
    for x,height,color in ((140,210,'#ff5d8f'),(250,150,'#ffd166'),(1040,240,'#5ee6ff'),(1150,170,'#c77dff')):
        tower=QRectF(x,horizon-height,26,height);p.setPen(Qt.NoPen);p.setBrush(QColor(12,10,30));p.drawRect(tower)
        light=QColor(color);p.setBrush(light)
        for j in range(4,height-10,22):p.drawRect(QRectF(x+9,horizon-height+j,8,6))
    # player character silhouette with rim light
    body=QPainterPath();cx,cy=w*.46,h*.80
    body.addEllipse(QPointF(cx,cy-92),15,17);body.addRoundedRect(QRectF(cx-22,cy-74,44,62),12,12)
    body.addRoundedRect(QRectF(cx-20,cy-16,16,54),6,6);body.addRoundedRect(QRectF(cx+4,cy-16,16,54),6,6)
    p.setPen(QPen(QColor(255,170,140,200),2));p.setBrush(QColor('#0d0b1c'));p.drawPath(body)
    p.setPen(QPen(QColor(90,240,255,220),3,Qt.SolidLine,Qt.RoundCap));p.drawLine(QPointF(cx+22,cy-50),QPointF(cx+70,cy-96))
    # in-game HUD (belongs to the "game", not to leGamer)
    p.setPen(Qt.NoPen);p.setBrush(QColor(0,0,0,110));p.drawRoundedRect(QRectF(24,22,236,46),8,8)
    p.setBrush(QColor('#ff5d8f'));p.drawRoundedRect(QRectF(36,34,150,8),4,4);p.setBrush(QColor(255,255,255,40));p.drawRoundedRect(QRectF(186,34,62,8),4,4)
    p.setBrush(QColor('#5ee6ff'));p.drawRoundedRect(QRectF(36,50,104,6),3,3)
    p.setBrush(QColor(0,0,0,110));p.drawEllipse(QPointF(w-80,82),56,56)
    p.setPen(QPen(QColor(255,255,255,70),1));p.setBrush(Qt.NoBrush);p.drawEllipse(QPointF(w-80,82),56,56)
    p.setPen(Qt.NoPen);p.setBrush(QColor('#ffd166'));p.drawPolygon(QPolygonF([QPointF(w-80,72),QPointF(w-74,90),QPointF(w-86,90)]))
    font=QFont(UI_FONT);font.setPixelSize(13);font.setBold(True);p.setFont(font);p.setPen(QColor(255,255,255,210))
    p.drawText(QRectF(24,76,300,20),Qt.AlignLeft,'CHAPTER 3 · 네온 하구')
    # Windows taskbar with the tray icon
    p.setPen(Qt.NoPen);p.setBrush(QColor(20,22,28,245));p.drawRect(QRectF(0,h-TASKBAR,w,TASKBAR))
    p.setPen(QPen(QColor(255,255,255,24),1));p.drawLine(QPointF(0,h-TASKBAR+.5),QPointF(w,h-TASKBAR+.5))

def compose(menu,subtitle_hud,input_hud,status='recording',size=(1280,720)):
    """`menu` (or None) is drawn opened above the tray icon, as Windows places a tray menu."""
    w,h=size;image=QImage(w,h,QImage.Format_ARGB32_Premultiplied);p=QPainter(image);p.setRenderHint(QPainter.Antialiasing)
    paint_game_scene(p,w,h);avail_bottom=h-TASKBAR
    p.drawPixmap(w-140,h-TASKBAR+8,tray_icon(status,24).pixmap(24,24))
    p.setPen(QColor(232,236,243,190));font=QFont(UI_FONT);font.setPixelSize(12);p.setFont(font)
    p.drawText(QRectF(w-104,h-TASKBAR,90,TASKBAR),Qt.AlignCenter,'오후 7:12\n2026-12-02')
    p.drawImage(int(w/2-subtitle_hud.width()/2),avail_bottom-subtitle_hud.height()-48,widget_image(subtitle_hud))
    input_top=avail_bottom-input_hud.height()-24
    p.drawImage(w-input_hud.width()-24,input_top,widget_image(input_hud))
    if menu is not None:
        menu.adjustSize();p.drawImage(min(w-140-menu.width()//2,w-menu.width()-8),avail_bottom-menu.height()-4,menu.grab().toImage())  # opaque, as the system draws it
    p.end();return image
