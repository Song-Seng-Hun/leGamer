"""Live inference presentation, never a capture or executor owner."""
import time
from types import SimpleNamespace
from PySide6.QtCore import QTimer,Qt
from PySide6.QtGui import QPainter,QColor,QFont
from PySide6.QtWidgets import QApplication
from .hud import ProtectedOverlay,SubtitleOverlay
from .input_hud import InputOverlay
from .state import InputHudState,TrayStatus
from ..core.deployment import format_goal
from ..core.codec import CHANNELS
from ..core.action_registry import CHANNELS_V2

class GoalOverlay(ProtectedOverlay):
    def __init__(self,protection=None):
        super().__init__(protection);self.text='';self.setFixedSize(1040,44)
    def anchor(self,screen=None):
        rect=self.screen_rect(screen)
        if rect:self.move(rect.center().x()-self.width()//2,rect.bottom()-190)
    def paintEvent(self,event):
        if not self.text:return
        painter=QPainter(self);painter.setPen(QColor('white'));painter.setFont(QFont('Malgun Gothic',12));painter.drawText(self.rect(),Qt.AlignCenter,self.text)

class InferenceHUD:
    """GUI-thread event sink. One protected goal, existing subtitle and input overlays.

    Protection failure hides every window and refuses inference HUD startup.
    Offscreen tests assert state only; they never prove desktop exclusion.
    """
    def __init__(self,*,protection=None,show_actions=True):
        self.subtitle=SimpleNamespace(text='',status='final',visible=False)
        self.inputs=InputHudState(status=TrayStatus.EXECUTING,focused=True)
        self.goal=GoalOverlay(protection);self.text=SubtitleOverlay(self.subtitle,protection)
        self.actions=InputOverlay(self.inputs,protection);self.show_actions=show_actions
        self.overlays=(self.goal,self.text,self.actions);self.version=-1;self.text_ns=-1
    def show(self):
        for overlay in self.overlays:
            if overlay is self.actions and not self.show_actions:continue
            if not overlay.show_protected():
                self.close();raise RuntimeError('inference HUD capture protection failed: '+overlay.protection_error)
    def feed(self,event):
        kind=event['kind'];now=event.get('at_ns',time.monotonic_ns())
        if kind in ('instruction','instruction_cleared') and event['instruction_version']>=self.version:
            self.goal.text=format_goal(event['goal_text'],event.get('goal_source'))[0];self.version=event['instruction_version']
        elif kind=='talk' and now>=self.text_ns:
            self.text_ns=now;self.subtitle.text=event.get('text','')[-512:];self.subtitle.visible=bool(self.subtitle.text)
        elif kind=='snapshot' and self.show_actions:
            names=CHANNELS_V2 if event['action_format']=='action-v2' else CHANNELS
            if len(names)!=len(event['held']):raise ValueError('HUD channel registry mismatch')
            self.inputs.set_pressed({k for k,v in zip(names,event['held']) if v},event['sampled_ns'])
            self.inputs.motion(*event['motion'],event['sampled_ns'])
        elif kind in ('error','stopped','deadman','stale_observation','expired_action_edge','expired_horizon','missed_phase'):self.close()
        for overlay in self.overlays:overlay.update()
    def close(self):
        self.inputs.clear();self.subtitle.text='';self.subtitle.visible=False;self.goal.text=''
        for overlay in self.overlays:overlay.hide()

def run_inference_hud(runtime,seconds):
    app=QApplication.instance() or QApplication([]);hud=InferenceHUD();hud.show();prior=runtime.event_listener
    def receive(event):
        hud.feed(event)
        if prior is not None:prior(event)
    runtime.event_listener=receive;deadline=time.monotonic()+seconds;timer=QTimer();timer.setInterval(30)
    def tick():
        runtime._drain()
        if runtime.stop_event.is_set() or time.monotonic()>=deadline or any(p.exitcode is not None for p in runtime.processes.values()):app.quit()
    timer.timeout.connect(tick);timer.start()
    try:app.exec()
    finally:timer.stop();hud.close();runtime.event_listener=prior
    return runtime.stop()
