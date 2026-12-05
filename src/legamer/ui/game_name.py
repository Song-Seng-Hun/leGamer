"""Small native dialog; executable aliases require a fresh explicit unchecked opt-in."""
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialog,QVBoxLayout,QLabel,QLineEdit,QCheckBox,QDialogButtonBox
from ..dataset.mixed import sanitize_game_name


class GameNameDialog(QDialog):
    def __init__(self,name=None,*,exe_key=None,parent=None):
        super().__init__(parent);self.exe_key=exe_key;self.setWindowTitle('저장 폴더 이름');self.setWindowModality(Qt.ApplicationModal)
        layout=QVBoxLayout(self);layout.addWidget(QLabel('게임 이름 · 한글/영문 허용, 비우면 자동'))
        self.name_edit=QLineEdit(name or '');self.name_edit.setPlaceholderText('예: 포켓몬 에메랄드');layout.addWidget(self.name_edit)
        self.preview=QLabel();self.preview.setTextInteractionFlags(Qt.TextSelectableByMouse);layout.addWidget(self.preview)
        self.remember_exe=QCheckBox('이 exe에 항상 기억 (에뮬레이터/ROM은 끄기 권장)');self.remember_exe.setChecked(False);layout.addWidget(self.remember_exe)
        layout.addWidget(QLabel(f'대상 exe: {exe_key}' if exe_key else 'exe 미확인 · 창을 선택하거나 녹화한 뒤 별명을 저장할 수 있습니다.'))
        buttons=QDialogButtonBox(QDialogButtonBox.Ok|QDialogButtonBox.Cancel);buttons.button(QDialogButtonBox.Ok).setText('적용');buttons.button(QDialogButtonBox.Cancel).setText('취소');buttons.accepted.connect(self.accept);buttons.rejected.connect(self.reject);layout.addWidget(buttons)
        self.name_edit.textChanged.connect(self.refresh);self.refresh();self.name_edit.setFocus()
    def refresh(self):
        text=self.name_edit.text();name=sanitize_game_name(text) if text.strip() else None
        self.preview.setText('저장 폴더: '+(name or '자동 (exe 이름)'))
        enabled=bool(self.exe_key and name);self.remember_exe.setEnabled(enabled)
        if not enabled:self.remember_exe.setChecked(False)
