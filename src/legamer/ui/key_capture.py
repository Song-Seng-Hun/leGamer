"""Plain capture prompt for the record key. A normal focused window reads the next key press; no hook."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog,QLabel,QVBoxLayout
from .prefs import RECORD_KEY_TITLE,RECORD_KEY_PROMPT,record_key_problem

class KeyCaptureDialog(QDialog):
    def __init__(self):
        super().__init__();self.setWindowTitle(RECORD_KEY_TITLE);self.setWindowFlag(Qt.WindowStaysOnTopHint);self.vk=None
        self.prompt=QLabel(RECORD_KEY_PROMPT);self.refusal=QLabel('')
        layout=QVBoxLayout(self);layout.addWidget(self.prompt);layout.addWidget(self.refusal)
    def take(self,vk):
        """One key press. Esc cancels, a key that cannot work alone is explained, anything else is chosen."""
        if vk==0x1B:self.reject();return
        problem=record_key_problem(vk)
        if problem:self.refusal.setText(problem);return
        self.vk=vk;self.accept()
    def keyPressEvent(self,event):
        if not event.isAutoRepeat():self.take(event.nativeVirtualKey())
