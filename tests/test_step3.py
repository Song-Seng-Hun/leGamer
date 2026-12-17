"""Step3 privacy, causal storage, real crash containment and native HWND smoke."""
import os,sys,json,time,subprocess,importlib.util
from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest
from legamer.capture.backend import WindowState,QPCClock,Win32Backend
from legamer.capture.session import CaptureSession,ObservedInput
from legamer.dataset import ReplayEnv,list_episodes
from legamer.dataset.window import LeGamerWindowDataset

class FakeClock:
    def __init__(self):self.t=1_000_000_000
    def now_ns(self):return self.t
    def metadata(self):return dict(kind='test-qpc',frequency=10_000_000,origin_ticks=5)

class FakeBackend:
    def __init__(self,clock):
        self.clock=clock;self.state=WindowState(123,42,width=320,height=240,origin_x=10,origin_y=20,
            cursor_x=40,cursor_y=50,cursor_visible=True);self.captures=0;self.change_during_capture=None
    def status(self,hwnd):assert hwnd==123;return self.state
    def capture_client(self,state):
        self.captures+=1;self.clock.t+=1000
        image=np.full((3,256,256),80,np.uint8);image[:,64:192,64:192]=160
        if self.change_during_capture:self.state=self.change_during_capture
        return image

class FakeObserver:
    def __init__(self):self.calls=0;self.resets=0;self.foreign=False;self.lag_ns=0
    def reset(self):self.resets+=1
    def poll(self,state,clock):
        self.calls+=1
        return (ObservedInput(999 if self.foreign else state.hwnd,state.pid,clock.now_ns()-self.lag_ns,clock.now_ns(),'down','LMB'),)


def test_privacy_gate_and_post_capture_race(tmp_path):
    c=FakeClock();b=FakeBackend(c);observer=FakeObserver()
    focus=dict(hwnd=456,pid=84,process_name='example.exe',title='Example',class_name='ExampleWindow')
    focus_samples=[]
    def foreground_snapshot():
        focus_samples.append(focus)
        return focus
    b.foreground_snapshot=foreground_snapshot
    with CaptureSession(tmp_path,123,backend=b,clock=c,observer=observer,segment_max_frames=20) as s:
        assert s.poll();c.t+=50_000_000
        for change in (dict(foreground=False),dict(minimized=True),dict(valid=False)):
            b.state=replace(b.state,**change);assert not s.poll();c.t+=50_000_000
            if 'foreground' in change:assert not s.poll();c.t+=50_000_000
            b.state=WindowState(123,42,width=320,height=240,cursor_x=1,cursor_y=1,cursor_visible=True)
        assert observer.calls==1 and b.captures==1
        b.change_during_capture=replace(b.state,foreground=False)
        assert not s.poll()
    ids=list_episodes(tmp_path);assert len(ids)==1
    replay=ReplayEnv(tmp_path,ids[0]);assert replay.marker['frame_count']==1 and len(replay.raw)==1
    assert replay.raw[0].channel=='LMB'
    rows=[json.loads(x) for x in s.journal_path.read_text().splitlines()]
    reasons={row.get('reason') for row in rows}
    assert {'focus_lost','minimized','window_closed_or_replaced','post_capture_focus_lost'}<=reasons
    diagnostics=[row for row in rows if 'foreground' in row]
    assert len(focus_samples)==len(diagnostics)==2
    assert all(row['foreground']==focus and row['target_hwnd']==123 and row['target_pid']==42 for row in diagnostics)
    assert observer.resets>=4


def test_v2_screen_only_records_without_supervising_actions(tmp_path):
    clock = FakeClock()
    backend = FakeBackend(clock)
    with CaptureSession(tmp_path, 123, backend=backend, clock=clock, action_format='action-v2') as capture:
        for _ in range(3):
            assert capture.poll()
            clock.t += 50_000_000
    info = json.loads((tmp_path / 'meta' / 'info.json').read_text(encoding='utf-8'))
    assert info['action_format'] == 'action-v2'
    replay = ReplayEnv(tmp_path, list_episodes(tmp_path)[0])
    assert not replay.raw and replay.validate()['frame_count'] == 3
    dataset = LeGamerWindowDataset(tmp_path, split='train', action_format='action-v2')
    for sample in dataset:
        assert len(sample['state'].held) == 112
        assert not any(sample['state'].supported)
        assert not sample['action_loss_mask'].any()


def test_clock_geometry_drop_and_dataset_bridge(tmp_path):
    c=FakeClock();b=FakeBackend(c)
    with CaptureSession(tmp_path,123,backend=b,clock=c,segment_max_frames=2) as s:
        assert s.poll();c.t+=50_000_000
        b.state=replace(b.state,cursor_x=-1);assert s.poll();c.t+=50_000_000
        b.state=replace(b.state,width=400);assert not s.poll();c.t+=50_000_000
        assert s.poll();c.t+=50_000_000;assert s.poll()
        s.record_drop('schedule_lag',3)
    ids=list_episodes(tmp_path);assert len(ids)==2
    for eid in ids:
        replay=ReplayEnv(tmp_path,eid);assert replay.validate()['frame_count']==2
        frames=replay.frames;assert all(0<=r['capture_ns']<=r['available_ns']<2**63 for r in frames)
        assert frames[0]['capture_ns']<frames[1]['capture_ns']
        assert all(not v.capture_enabled and not v.retain_media and not v.use_in_policy for v in replay.meta.optional_streams.values())
        info=json.loads(replay.marker['capture_json']);assert info['clock']['frequency']==10_000_000
    first=min((ReplayEnv(tmp_path,eid) for eid in ids),key=lambda r:r.meta.start_ns)
    assert first.frames[-1]['cursor_valid'] is False and first.frames[-1]['cursor_u'] is None
    dataset=LeGamerWindowDataset(tmp_path,split='train')
    samples=[dataset[i] for i in range(len(dataset))]
    assert all(not x['action_loss_mask'].any() for x in samples)
    assert all(x['decision_ns']>=1_000_000_000 for x in samples)
    assert any(x['frame_ids'][-1] is not None for x in samples)
    assert all(not any(x['state'].supported) and x['state'].kind=='SOURCE_MISSING' for x in samples)
    assert not any((tmp_path/'raw').glob('audio*'))
    assert s.drop_count==4


def test_foreign_observer_and_duration_rollover(tmp_path):
    c=FakeClock();b=FakeBackend(c);o=FakeObserver();o.foreign=True
    with CaptureSession(tmp_path,123,backend=b,clock=c,observer=o,segment_max_seconds=.1) as s:
        assert not s.poll();assert not list_episodes(tmp_path)
        o.foreign=False;o.lag_ns=1;c.t+=50_000_000;assert not s.poll()
        o.lag_ns=0;c.t+=50_000_000;assert s.poll()
        c.t+=200_000_000;assert s.poll()
    ids=list_episodes(tmp_path);assert len(ids)==2
    assert all(len(ReplayEnv(tmp_path,eid).raw)==1 for eid in ids)
    assert all('input_epoch_mismatch' in s.journal_path.read_text() for _ in [0])


def test_process_kill_preserves_only_committed_segments(tmp_path):
    ready=tmp_path/'ready';root=tmp_path/'recording'
    code="""
import sys,time
from pathlib import Path
sys.path[:0]=sys.argv[1:3]
from test_step3 import FakeClock,FakeBackend
from legamer.capture.session import CaptureSession
c=FakeClock();b=FakeBackend(c)
s=CaptureSession(Path(sys.argv[3]),123,backend=b,clock=c,segment_max_frames=2)
s.poll();c.t+=50_000_000;s.poll();c.t+=50_000_000;s.poll();c.t+=70_000_000;s.max_frames=3;s.poll()
Path(sys.argv[4]).write_text(s.session_id)
time.sleep(30)
"""
    repo=Path(__file__).resolve().parents[1]
    p=subprocess.Popen([sys.executable,'-I','-B','-c',code,str(repo/'tests'),str(repo/'src'),str(root),str(ready)],stdout=subprocess.PIPE,stderr=subprocess.PIPE)
    try:
        deadline=time.monotonic()+15
        while not ready.exists() and p.poll() is None and time.monotonic()<deadline:time.sleep(.05)
        assert ready.exists(),p.communicate(timeout=2)
        clock=FakeClock();backend=FakeBackend(clock)
        with pytest.raises(FileExistsError):
            CaptureSession(root,123,backend=backend,clock=clock)
        p.kill();p.wait(timeout=5)
        ids=list_episodes(root);assert len(ids)==1
        assert ReplayEnv(root,ids[0]).validate()['frame_count']==2
        pending=list((root/'.pending').iterdir());assert len(pending)==1
        journal=pending[0]/'capture_frames.jsonl'
        rgb=pending[0]/'frames.rgb'
        assert len(journal.read_bytes().splitlines())==2
        with journal.open('ab') as fp:fp.write(b'[123,')  # torn tail
        source={f:f.read_bytes() for f in pending[0].rglob('*') if f.is_file()}
        assert (root/'.writer.lock').exists() == (os.name != 'nt')
        with CaptureSession(root,123,backend=backend,clock=clock) as restarted:
            assert restarted.poll()
        assert len(list_episodes(root))==2
        from legamer.capture.recovery import recover_pending_video
        from legamer.dataset.video import decode_vfr_range
        recovered=tmp_path/'recovered.mp4'
        assert recover_pending_video(root,pending[0].name,recovered)==2
        expected=np.frombuffer(source[rgb],np.uint8).reshape(2,256,256,3).transpose(0,3,1,2)
        actual=np.stack(list(decode_vfr_range(recovered,[0,70_001],width=256,height=256)))
        assert np.array_equal(actual,expected)
        assert all(f.read_bytes()==data for f,data in source.items())
        with pytest.raises(FileExistsError):recover_pending_video(root,pending[0].name,recovered)
        assert list((root/'.pending').iterdir())==pending
        bad=tmp_path/'corrupt.mp4'
        with rgb.open('r+b') as fp:fp.write(bytes([source[rgb][0]^1]))
        with pytest.raises(ValueError,match='checksum mismatch'):
            recover_pending_video(root,pending[0].name,bad)
        assert not bad.exists() and (root/'.writer.lock').exists() == (os.name != 'nt')
    finally:
        if p.poll() is None:p.kill();p.wait(timeout=5)
        p.stdout.close();p.stderr.close()


def test_recovery_ignores_incomplete_final_pixels_and_rejects_late_corruption(tmp_path):
    import hashlib
    from legamer.capture.recovery import FRAME_JOURNAL, recover_pending_video
    from legamer.dataset.video import decode_vfr_range

    root = tmp_path / 'recording'
    segment = root / '.pending/episode-1'
    segment.mkdir(parents=True)
    frames = [bytes([i]) * (16 * 16 * 3) for i in (5, 6, 7)]
    timestamps = [10_000, 50_010_000, 120_010_000]
    pixels = segment / 'frames.rgb'
    journal = segment / FRAME_JOURNAL
    journal.write_text(''.join(json.dumps([t, 16, 16, hashlib.sha256(rgb).hexdigest()]) + '\n'
                               for t, rgb in zip(timestamps, frames, strict=True)), encoding='utf8')
    available = frames[0] + frames[1] + frames[2][:20]
    pixels.write_bytes(available)
    exported = tmp_path / 'recovered.mp4'
    assert recover_pending_video(root, 'episode-1', exported) == 2
    decoded = list(decode_vfr_range(exported, [0, 50_000], width=16, height=16))
    assert [image.transpose(1, 2, 0).tobytes() for image in decoded] == frames[:2]
    assert pixels.read_bytes() == available

    pixels.write_bytes(frames[0] + bytes([99]) + available[len(frames[0]) + 1:])
    output = tmp_path / 'corrupt.mp4'
    with pytest.raises(ValueError, match='recovery frame checksum mismatch'):
        recover_pending_video(root, 'episode-1', output)
    assert not output.exists() and not list(tmp_path.glob('.legamer-recover-*'))


def test_native_owned_window_smoke(tmp_path):
    import tkinter as tk
    root=tk.Tk();root.title('leGamer isolated capture smoke');root.geometry('320x240+30+30')
    canvas=tk.Canvas(root,bg='#505050',highlightthickness=0);canvas.pack(fill='both',expand=True)
    canvas.create_rectangle(70,60,240,180,fill='#a0a0a0',outline='')
    try:
        root.update_idletasks();root.update();backend=Win32Backend();hwnd=int(backend.u.GetAncestor(root.winfo_id(),2))
        # The recorder Windows UI excludes its own process. Check both the
        # exclusion and positive enumeration from a separate recorder process.
        assert all(window['hwnd'] != hwnd for window in backend.list_windows())
        src = Path(__file__).resolve().parents[1] / 'src'
        enumerate_windows = (
            "import json,sys;sys.path.insert(0,sys.argv[1]);"
            "from legamer.capture.backend import Win32Backend;"
            "print(json.dumps([w for w in Win32Backend().list_windows() if w['hwnd']==int(sys.argv[2])]))"
        )
        listed = subprocess.run(
            [sys.executable, '-I', '-B', '-X', 'utf8', '-c', enumerate_windows, str(src), str(hwnd)],
            capture_output=True, text=True, encoding='utf8', timeout=15,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        assert listed.returncode == 0, listed.stderr
        matches = json.loads(listed.stdout)
        assert len(matches)==1 and matches[0]['pid']==os.getpid()
        clock=QPCClock()
        for _ in range(10):
            root.update();state=backend.status(hwnd);a=clock.now_ns();image=backend.capture_client(state) if state.foreground else backend._render_client(state);z=clock.now_ns()
            if float(image[:,80:160,80:160].mean())>float(image[:,:25,:25].mean())+20:break
            time.sleep(.05)
        assert z>=a>=0 and clock.frequency>0 and image.shape==(3,256,256) and image.dtype==np.uint8
        assert float(image[:,80:160,80:160].mean())>float(image[:,:25,:25].mean())+20
        print('NATIVE_SMOKE',json.dumps(dict(hwnd=hwnd,pid=state.pid,foreground=state.foreground,geometry=state.geometry,qpc=clock.metadata(),capture_ns=a,available_ns=z,image_mean=float(image.mean()))))
        repo=Path(__file__).resolve().parents[1];output=tmp_path/'native-cli'
        child=subprocess.Popen([sys.executable,'-I','-B',str(repo/'scripts'/'record_window.py'),'--hwnd',str(hwnd),
            '--output-dir',str(output),'--duration','.25','--segment-frames','2'],stdout=subprocess.PIPE,stderr=subprocess.PIPE,
            creationflags=subprocess.CREATE_NO_WINDOW)
        contested=not state.foreground
        try:
            deadline=time.monotonic()+15
            while child.poll() is None and time.monotonic()<deadline:
                root.update();contested |= not backend.status(hwnd).foreground;time.sleep(.01)
            assert child.poll() is not None,'native CLI did not terminate'
            stdout,stderr=child.communicate(timeout=2);assert child.returncode==0,stderr
            ids=list_episodes(output)
            if not contested:assert ids,'focused own window must commit a native CLI segment'
            for eid in ids:assert ReplayEnv(output,eid).validate()['frames_valid']
            print('NATIVE_CLI',json.dumps(dict(result=stdout.decode('utf-8').strip(),segments=len(ids),focus_contested=contested)))
        finally:
            if child.poll() is None:child.kill();child.wait(timeout=5)
            child.stdout.close();child.stderr.close()

    finally:root.destroy()


def test_capture_is_torch_free_no_injection_and_cli_selection():
    repo=Path(__file__).resolve().parents[1];source=repo/'src'
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.capture.backend,legamer.capture.session;assert 'torch' not in sys.modules"
    r=subprocess.run([sys.executable,'-I','-B','-c',code,str(source)],capture_output=True,text=True,timeout=15)
    assert r.returncode==0,r.stderr
    for p in (source/'legamer'/'capture').glob('*.py'):
        text=p.read_text(encoding='utf-8')
        for forbidden in ('SendInput','mouse_event','keybd_event','pynput.Controller'):
            assert forbidden not in text,f'{forbidden} found in {p.name}'
        if p.name!='monitor.py':
            assert 'BitBlt' not in text,f'BitBlt found in {p.name}'
    spec=importlib.util.spec_from_file_location('record_window',repo/'scripts'/'record_window.py');cli=importlib.util.module_from_spec(spec);spec.loader.exec_module(cli)
    with pytest.raises(ValueError,match='matched 2'):cli.select_window([dict(hwnd=1,title='sandbox'),dict(hwnd=2,title='sandbox2')],'sandbox')
    assert cli.select_window([dict(hwnd=1,title='sandbox')],'sandbox')==1


def test_pre_storage_focus_recheck_discards_pixels(tmp_path):
    class StorageRace(FakeBackend):
        calls=0
        def status(self,hwnd):
            self.calls+=1
            return replace(self.state,foreground=self.calls<4)
    c=FakeClock();b=StorageRace(c)
    with CaptureSession(tmp_path,123,backend=b,clock=c) as s:
        assert not s.poll()
    assert not list_episodes(tmp_path) and not list((tmp_path/'.pending').glob('*'))
    assert 'pre_storage_focus_changed' in s.journal_path.read_text()


def test_focus_lost_while_encoding_rollover_rechecks_before_capture(tmp_path,monkeypatch):
    from legamer.capture.session import WindowSegment
    c=FakeClock();b=FakeBackend(c)
    finalize=WindowSegment.finalize
    def lose_focus(segment):
        result=finalize(segment)
        b.state=replace(b.state,foreground=False)
        return result
    monkeypatch.setattr(WindowSegment,'finalize',lose_focus)
    with CaptureSession(tmp_path,123,backend=b,clock=c,segment_max_seconds=.1) as session:
        assert session.poll();c.t+=200_000_000
        assert not session.poll()
    assert b.captures==1 and len(list_episodes(tmp_path))==1
    assert 'focus_lost' in session.journal_path.read_text()
