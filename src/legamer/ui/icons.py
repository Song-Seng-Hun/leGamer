"""Overlay palette and the hand-drawn tray/app icons; no font glyph icons or external assets."""
import struct
from PySide6.QtCore import Qt,QRectF,QPointF,QByteArray,QBuffer,QIODevice
from PySide6.QtGui import QPainter,QPen,QColor,QPixmap,QIcon,QImage,QLinearGradient,QRadialGradient

COLORS={'idle':'#8a93a3','recording':'#ff4a4a','paused_focus':'#ffb238','executing':'#4fd6ff','error':'#ff6b6b'}
ACCENT='#4fd6ff'          # the one accent: pressed keys and buttons
UI_FONT='Malgun Gothic'

TRAY_RED='#ff3b3b'; TRAY_BLUE='#3b82ff'; TRAY_PAUSED='#bc8cff'; TRAY_ERROR='#ffb238'

def tray_icon_image(status='idle',size=32):
    """Dark rounded tile: red filled circle while recording; filled square otherwise (blue at idle, purple on pause, amber on error)."""
    image=QImage(size,size,QImage.Format_ARGB32_Premultiplied);image.fill(Qt.transparent)
    p=QPainter(image);p.setRenderHint(QPainter.Antialiasing);p.scale(size/24,size/24)
    p.setPen(QPen(QColor(255,255,255,60),1));p.setBrush(QColor('#151a22'));p.drawRoundedRect(QRectF(1.5,1.5,21,21),6,6)
    p.setPen(Qt.NoPen)
    if status=='recording':p.setBrush(QColor(TRAY_RED));p.drawEllipse(QRectF(5.5,5.5,13,13))
    else:
        color={'paused_focus':TRAY_PAUSED,'error':TRAY_ERROR}.get(status,TRAY_BLUE)
        p.setBrush(QColor(color));p.drawRoundedRect(QRectF(6.5,6.5,11,11),1.5,1.5)
    p.end();return image

def tray_icon(status='idle',size=32):return QIcon(QPixmap.fromImage(tray_icon_image(status,size)))

ICON_SIZES=(16,24,32,48,64,256)

def app_icon_image(size):
    """App/shortcut icon: the tray tile with a recording dot, tuned per size.
    16 px keeps only tile + big dot; 24+ adds a ring; 48+ adds gradients for depth."""
    image=QImage(size,size,QImage.Format_ARGB32_Premultiplied);image.fill(Qt.transparent)
    p=QPainter(image);p.setRenderHint(QPainter.Antialiasing);s=size/24;small=size<24;rich=size>=48
    tile=QRectF(.5,.5,23,23) if small else QRectF(1,1,22,22)
    fill=QLinearGradient(0,0,0,24);fill.setColorAt(0,QColor('#232b38'));fill.setColorAt(1,QColor('#0f1319'))
    p.scale(s,s);p.setPen(QPen(QColor(255,255,255,70 if small else 55),max(1/s,.35)));p.setBrush(fill if rich else QColor('#151a22'))
    p.drawRoundedRect(tile,5 if small else 5.5,5 if small else 5.5)
    red=QColor(COLORS['recording']);center=QPointF(12,12)
    if not small:
        p.setPen(QPen(QColor(red.red(),red.green(),red.blue(),120),1.3 if rich else 1.5));p.setBrush(Qt.NoBrush);p.drawEllipse(center,7.4,7.4)
    radius=6 if small else 4.6
    dot=QRadialGradient(QPointF(10.6,10.4),radius*1.6) if rich else None
    if dot:dot.setColorAt(0,QColor('#ff8a7a'));dot.setColorAt(.55,red);dot.setColorAt(1,QColor('#c92a2a'))
    p.setPen(Qt.NoPen);p.setBrush(dot if dot else red);p.drawEllipse(center,radius,radius)
    p.end();return image

def app_icon():
    icon=QIcon()
    for size in ICON_SIZES:icon.addPixmap(QPixmap.fromImage(app_icon_image(size)))
    return icon

def ico_bytes(images):
    """Multi-size .ico with PNG-compressed entries (Vista+ format); `images` are square QImages ≤256 px."""
    header=struct.pack('<HHH',0,1,len(images));entries=b'';blobs=b'';offset=6+16*len(images)
    for image in images:
        data=QByteArray();buffer=QBuffer(data);buffer.open(QIODevice.WriteOnly)
        if not image.save(buffer,'PNG'):raise OSError('PNG encode failed')
        blob=bytes(data);side=image.width()%256   # 0 encodes 256
        entries+=struct.pack('<BBBBHHII',side,side,0,0,1,32,len(blob),offset);blobs+=blob;offset+=len(blob)
    return header+entries+blobs
