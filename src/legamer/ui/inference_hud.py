"""Live inference presentation, never a capture or executor owner."""
from legamer.core.action_registry import ACTION_WIRE_FORMAT
import os,time
from types import SimpleNamespace
from PySide6.QtCore import QTimer,Qt
from PySide6.QtGui import QPainter,QColor,QFont
from PySide6.QtWidgets import QApplication
from .hud import ProtectedOverlay,SubtitleOverlay
from .input_hud import InputOverlay
from .border import CaptureBorder
from .state import InputHudState,TrayStatus
from ..core.deployment import format_goal
from ..core.codec import CHANNELS
from ..core.action_registry import PHYSICAL_CHANNELS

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
    """GUI-thread event sink: protected goal, subtitle, input and blue target frame.

    Protection failure hides every window and refuses inference HUD startup.
    Offscreen tests assert state only; they never prove desktop exclusion.
    """
    def __init__(self,*,protection=None,show_actions=True,show_border=True,area=None,label=''):
        if area is not None:
            if not isinstance(area,(tuple,list)) or len(area)!=4 or any(type(v) is not int for v in area) or area[2]<=0 or area[3]<=0:
                raise ValueError('area must contain integer x,y and positive width,height')
            area=tuple(area)
        self.subtitle=SimpleNamespace(text='',status='final',visible=False)
        self.inputs=InputHudState(status=TrayStatus.EXECUTING,focused=True)
        self.goal=GoalOverlay(protection);self.text=SubtitleOverlay(self.subtitle,protection)
        self.actions=InputOverlay(self.inputs,protection);self.show_actions=show_actions
        self.border=CaptureBorder(protection);self.border.set_label(label)   # no hover-dodge here: AI output stays fully visible
        if area is not None:self.border.set_area(area)
        self.overlays=(self.goal,self.text,self.actions)+((self.border,) if show_border else ());self.version=-1;self.text_ns=-1
        self._pending_snapshot=None;self._snapshot_ns=-1;self._closed=False
    def show(self):
        for overlay in self.overlays:
            if overlay is self.actions and not self.show_actions:continue
            if not overlay.show_protected():
                self.close();raise RuntimeError('inference HUD capture protection failed: '+overlay.protection_error)
        self._closed=False;self._snapshot_ns=-1

    def queue_snapshot(self,event):
        if self._closed or not self.show_actions:return
        pending=self._pending_snapshot
        if pending is None or event['sampled_ns']>=pending['sampled_ns']:
            self._pending_snapshot=event

    def flush_snapshot(self):
        event=self._pending_snapshot
        self._pending_snapshot=None
        if event is not None:self.feed(event)

    def feed(self,event):
        kind=event['kind'];now=event.get('at_ns',time.monotonic_ns())
        if kind in ('instruction','instruction_cleared') and event['instruction_version']>=self.version:
            self.goal.text=format_goal(event['goal_text'],event.get('goal_source'))[0];self.version=event['instruction_version'];self.goal.update()
        elif kind=='talk' and now>=self.text_ns:
            self.text_ns=now;self.subtitle.text=event.get('text','')[-512:];self.subtitle.visible=bool(self.subtitle.text);self.text.update()
        elif kind=='snapshot' and self.show_actions and not self._closed and event['sampled_ns']>=self._snapshot_ns:
            names=PHYSICAL_CHANNELS
            if len(names)!=len(event['held']):raise ValueError('HUD channel registry mismatch')
            self.inputs.set_pressed({k for k,v in zip(names,event['held']) if v},event['sampled_ns'])
            self.inputs.motion(*event['motion'],event['sampled_ns'])
            self._snapshot_ns=event['sampled_ns'];self.actions.update()
        elif kind in ('error','stopped','deadman','stale_observation','expired_action_edge','expired_horizon','missed_phase'):self.close()
    def close(self):
        self._closed=True;self._pending_snapshot=None
        self.inputs.clear();self.subtitle.text='';self.subtitle.visible=False;self.goal.text=''
        for overlay in self.overlays:overlay.hide()
        self.border.hide()

def inference_area(runtime):
    """Read target x,y,w,h; actuator binding geometry is w,h,x,y.

    Missing/closed native targets use the overlay screen availableGeometry fallback. This reads
    metadata only, never captures pixels or injects input.
    """
    specs=getattr(runtime,'specs',{})
    capture=getattr(specs.get('capture'),'kwargs',{})
    binding=getattr(specs.get('actuator'),'kwargs',{}).get('binding') or {}
    if binding.get('geometry') is not None:
        width,height,x,y=binding['geometry'];return (x,y,width,height)
    hwnd=capture.get('hwnd',binding.get('hwnd'));pid=capture.get('pid',binding.get('pid'))
    if os.name=='nt' and type(hwnd) is int and hwnd>0:
        from ..capture.backend import Win32Backend
        try:state=Win32Backend(max_long_side=None).status(hwnd)
        except (OSError,ValueError):return None
        if state.valid and state.width>0 and state.height>0 and (pid is None or state.pid==pid):
            return (state.origin_x,state.origin_y,state.width,state.height)
    return None

def inference_label(runtime,area):
    """Border badge text: '<window title> · 추론' for a resolved game window, else the screen fallback's '모니터 전체 · 추론'."""
    if area is None:return '모니터 전체 · 추론'
    specs=getattr(runtime,'specs',{})
    capture=getattr(specs.get('capture'),'kwargs',{})
    binding=getattr(specs.get('actuator'),'kwargs',{}).get('binding') or {}
    hwnd=capture.get('hwnd',binding.get('hwnd'));title=''
    if os.name=='nt' and type(hwnd) is int and hwnd>0:
        from ..capture.backend import Win32Backend
        try:title=next((row['title'] for row in Win32Backend(max_long_side=None).list_windows() if row['hwnd']==hwnd),'')
        except OSError:title=''
    return f'{title} · 추론' if title else '게임 창 · 추론'

def run_inference_hud(runtime,seconds):
    app=QApplication.instance() or QApplication([]);area=inference_area(runtime)
    hud=InferenceHUD(area=area,label=inference_label(runtime,area));hud.show();prior=runtime.event_listener
    def receive(event):
        if event['kind']=='snapshot':hud.queue_snapshot(event)
        else:hud.feed(event)
        if prior is not None:prior(event)
    runtime.event_listener=receive;deadline=time.monotonic()+seconds;timer=QTimer();timer.setInterval(30)
    def tick():
        runtime._drain()
        if runtime.stop_event.is_set() or time.monotonic()>=deadline or any(p.exitcode is not None for p in runtime.processes.values()):app.quit()
        else:hud.flush_snapshot()
    timer.timeout.connect(tick);timer.start()
    try:app.exec()
    finally:timer.stop();hud.close();runtime.event_listener=prior
    return runtime.stop()
