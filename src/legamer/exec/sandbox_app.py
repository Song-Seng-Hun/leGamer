"""Own-window, user-armed demonstration only. Default CLI uses no native driver."""
import json,os
from ..core.action import ActionChunk, ActionStep, ActionState
from ..core.action_registry import PHYSICAL_CHANNELS
from ..capture.backend import WindowState,QPCClock,Win32Backend
from .driver import DryRunDriver,Win32SendInputDriver
from .controller import SafeExecutionController,IntentBinding
from .ledger import ReceiptLedger
from .monitor import Win32TakeoverMonitor


def dry_demo(path):
    class Clock:
        def now_ns(self):return 0
    class Backend:
        def status(self,hwnd):return WindowState(hwnd,1,width=320,height=240,cursor_x=80,cursor_y=80)
    driver=DryRunDriver();ledger=ReceiptLedger(path)
    binding=IntentBinding(123,1,(320,240,0,0),'sandbox-0',1000)
    with SafeExecutionController(binding,backend=Backend(),clock=Clock(),driver=driver,ledger=ledger) as controller:
        accepted=controller.submit(ActionChunk('dry-demo',(ActionStep('move',0,dx=10.),),1,obs_id=binding.obs_id))
    return dict(mode='dry_run',accepted=accepted,driver_calls=len(driver.calls),receipts=len(ledger.rows),ledger_errors=ledger.errors)


def live_demo(path):
    import tkinter as tk
    root=tk.Tk();root.title('leGamer opt-in local sandbox');root.geometry('420x260')
    value=tk.BooleanVar(value=False);controller=None;monitor=None
    tk.Label(root,text='Own sandbox only. Ctrl+Alt+Pause / Ctrl+C / close = STOP.\nMove the mouse or press a key to take over.').pack(pady=12)
    target=tk.Checkbutton(root,text='Target toggle',variable=value);target.pack(pady=20)
    status=tk.StringVar(value='Not armed. Put this window in foreground, then click Arm.')
    tk.Label(root,textvariable=status,wraplength=390).pack()
    backend=Win32Backend();clock=QPCClock()
    def stop(reason='stopped'):
        if controller is not None:controller.request_stop(reason);status.set('Stopped. Cleanup pending: '+str(controller.pending_cleanup))
    def arm():
        nonlocal controller,monitor
        if controller is not None:return
        root.update_idletasks();hwnd=int(backend.u.GetAncestor(root.winfo_id(),2));state=backend.status(hwnd)
        if state.pid!=os.getpid() or state.rejection(os.getpid()):status.set('Own window must be foreground.');return
        allowed=tuple(c=='LMB' for c in PHYSICAL_CHANNELS)
        driver=Win32SendInputDriver(hwnd=hwnd,pid=state.pid,geometry=state.geometry,backend=backend,armed=True,supported=allowed)
        lease=clock.now_ns()//1_000_000+3000
        binding=IntentBinding(hwnd,state.pid,state.geometry,'sandbox-0',lease)
        ledger=ReceiptLedger(path)
        initial=ActionState(cursor_uv=((state.cursor_x-state.origin_x)/(state.width-1),(state.cursor_y-state.origin_y)/(state.height-1)))
        controller=SafeExecutionController(binding,backend=backend,clock=clock,driver=driver,allow_os_input=True,
            state=initial,allowed=allowed,ledger=ledger,autostart=False)
        monitor=Win32TakeoverMonitor(controller,armed=True);monitor.start();controller.start()
        # The host demo knows its own widget geometry. No external model or window.
        tx=(target.winfo_x()+target.winfo_width()/2)*state.width/root.winfo_width()
        ty=(target.winfo_y()+target.winfo_height()/2)*state.height/root.winfo_height()
        x,y=controller.cursor;steps=[]
        for i in range(6):
            if abs(tx-x)<=1 and abs(ty-y)<=1:break
            dx=max(-256.,min(256.,tx-x));dy=max(-256.,min(256.,ty-y))
            steps.append(ActionStep('move-'+str(i),i*50,dx,dy));x+=dx;y+=dy
        commands=[0]*len(PHYSICAL_CHANNELS);commands[0]=3
        steps.append(ActionStep('tap',len(steps)*50,commands=tuple(commands)))
        start=clock.now_ns()//1_000_000+30
        chunk=ActionChunk('sandbox-demo',tuple(steps),len(steps),obs_id='sandbox-0',start_ms=start,available_at_ms=clock.now_ns()//1_000_000,
            lease_until_ms=lease,capabilities=allowed)
        accepted=controller.submit(chunk);status.set('Accepted: '+str(accepted)+'. Ctrl+Alt+Pause to STOP.');button.config(state='disabled')
    button=tk.Button(root,text='Arm one 3-second own-window lease',command=arm);button.pack(pady=10)
    root.bind('<Control-Alt-Pause>',lambda event:stop())
    def close():
        try:
            if controller is not None:controller.close()
            if monitor is not None:monitor.close()
        finally:root.destroy()
    def watch_stop():
        if controller is not None and controller.stopped.is_set():
            if monitor is not None:monitor.close()
            status.set('Stopped: '+str(controller.reason)+'; pending cleanup: '+str(controller.pending_cleanup))
            return
        root.after(20,watch_stop)
    root.after(20,watch_stop)
    root.protocol('WM_DELETE_WINDOW',close)
    try:root.mainloop()
    except KeyboardInterrupt:close()
    return dict(mode='live_opt_in',pending_cleanup=[] if controller is None else controller.pending_cleanup,
        reason=None if controller is None else controller.reason,monitor_error=None if monitor is None else monitor.error,
        ledger_errors=[] if controller is None else controller.ledger.errors)
