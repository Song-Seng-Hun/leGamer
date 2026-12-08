"""Small recorder-only mic meter; no STT, polling devices or audio capture here."""
from PySide6.QtCore import Qt,QRectF
from PySide6.QtGui import QPainter,QColor,QFont
from .hud import ProtectedOverlay

class MicOverlay(ProtectedOverlay):
    def __init__(self,protection=None):
        super().__init__(protection);self.reading={};self.setFixedSize(340,58)
    def anchor(self,screen=None):
        rect=self.screen_rect(screen)
        if rect:self.move(rect.center().x()-self.width()//2,rect.bottom()-self.height()-170)
    def paintEvent(self,event):
        p=QPainter(self);p.setRenderHint(QPainter.Antialiasing);p.setPen(Qt.NoPen);p.setBrush(QColor('#fff6e3'));p.drawRoundedRect(self.rect(),8,8)
        quiet=self.reading.get('too_quiet',False);p.setPen(QColor('#a53125') if quiet else QColor('#493e30'));p.setFont(QFont('Malgun Gothic',9))
        name=self.reading.get('device','마이크');text=('마이크 오류 · '+self.reading['error']) if self.reading.get('error') else ('입력이 너무 작아요 · '+name if quiet else name)
        p.drawText(10,21,text[:42]);p.setPen(Qt.NoPen);p.setBrush(QColor('#ded3bd'));p.drawRoundedRect(QRectF(10,34,320,12),3,3)
        level=max(0.,min(1.,(self.reading.get('rms_db',-60)+60)/60));p.setBrush(QColor('#df752b'));p.drawRoundedRect(QRectF(10,34,320*level,12),3,3)
