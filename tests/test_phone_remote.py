"""LAN phone remote: OFF-by-default prefs, pure-Python QR, token-guarded stdlib server, queued toggle into TrayApp. Offscreen."""
import os
os.environ['QT_QPA_PLATFORM']='offscreen'
os.environ['LEGAMER_TEST_NO_OS_INPUT']='1'
import http.client,json,socket,threading
import pytest
from legamer.ui.prefs import RecordingPrefs,PHONE_REMOTE_PORT
from legamer.ui.qr import qr_matrix
from legamer.ui import phone_remote
from legamer.ui.phone_remote import PhoneRemote,client_allowed

TOKEN='tok-A_0123456789abcdefghijklmnop'
WRITE={'X-Requested-With':'leGamer'}


def free_port():
    with socket.socket() as s:s.bind(('127.0.0.1',0));return s.getsockname()[1]


def call(port,method,path,headers=None):
    conn=http.client.HTTPConnection('127.0.0.1',port,timeout=5)
    try:
        conn.request(method,path,headers=headers or {});r=conn.getresponse();body=r.read()
        return r.status,r.getheader('Cache-Control'),body
    finally:conn.close()


def status_of(port,token):
    code,_,body=call(port,'GET','/api/status',{'X-LeGamer-Token':token})
    return code,json.loads(body)


def refused(port):
    try:socket.create_connection(('127.0.0.1',port),timeout=1).close()
    except OSError:return True
    return False


# ---- prefs

def test_prefs_default_off_and_round_trip(tmp_path):
    prefs=RecordingPrefs()
    assert (prefs.phone_remote,prefs.phone_remote_token,prefs.phone_remote_port)==(False,'',PHONE_REMOTE_PORT)
    old={'version':1,'system_audio':'off','mic':'off','webcam':'off'}   # a file written before the phone remote existed
    assert RecordingPrefs.from_dict(old)==RecordingPrefs()
    prefs.set_phone_remote(True);token=prefs.phone_remote_token
    assert len(token)>=32 and prefs.phone_remote
    path=tmp_path/'prefs.json';prefs.save(path);loaded=RecordingPrefs.load(path)
    assert loaded==prefs and loaded.phone_remote_token==token
    assert prefs.rotate_phone_token()!=token
    for bad in ({'phone_remote_port':80},{'phone_remote_port':True},{'phone_remote':'yes'}):
        with pytest.raises(ValueError):RecordingPrefs.from_dict({**old,**bad})


# ---- QR

def finder_ok(m,x0,y0):
    for dy in range(7):
        for dx in range(7):
            ring=max(abs(dx-3),abs(dy-3))
            if m[y0+dy][x0+dx]!=(ring!=2):return False
    return True


def test_qr_matrix_is_square_with_three_finders():
    url=f'http://192.168.0.12:{PHONE_REMOTE_PORT}/#t={TOKEN}'
    m=qr_matrix(url);n=len(m)
    assert all(len(row)==n for row in m) and (n-17)%4==0 and 1<=(n-17)//4<=6
    assert finder_ok(m,0,0) and finder_ok(m,n-7,0) and finder_ok(m,0,n-7) and not finder_ok(m,n-7,n-7)
    assert all(not m[7][i] and not m[i][7] for i in range(8))   # separator around the top-left finder
    assert qr_matrix(url)==m and qr_matrix(url.replace('12','13'))!=m
    assert len(qr_matrix('A'))==21
    with pytest.raises(ValueError):qr_matrix('x'*107)


def test_qr_decodes_with_opencv():
    cv2=pytest.importorskip('cv2');np=pytest.importorskip('numpy')
    if not hasattr(cv2,'QRCodeDetectorAruco'):pytest.skip('OpenCV without QRCodeDetectorAruco')
    detector=cv2.QRCodeDetectorAruco()
    for text in ('A',f'http://10.0.0.7:{PHONE_REMOTE_PORT}/#t={TOKEN}',f'http://192.168.100.200:65535/#t={TOKEN}x','https://example.org/'+'q'*80):
        m=np.array(qr_matrix(text),dtype=np.uint8)
        image=np.pad((1-m)*255,4,constant_values=255).repeat(8,0).repeat(8,1).astype(np.uint8)
        assert detector.detectAndDecode(image)[0]==text


# ---- server

@pytest.fixture
def server():
    toggles=[];remote=PhoneRemote(TOKEN,lambda:toggles.append(threading.current_thread()),host='127.0.0.1',port=0);remote.start()
    remote.toggles=toggles
    yield remote
    remote.stop()


def test_page_is_public_but_api_needs_the_token(server):
    code,cache,body=call(server.port,'GET','/')
    assert code==200 and cache=='no-store' and b'X-LeGamer-Token' in body and b'manifest.webmanifest' in body and b'apple-mobile-web-app-capable' in body
    code,_,body=call(server.port,'GET','/manifest.webmanifest')
    manifest=json.loads(body);assert code==200 and manifest['display']=='standalone' and 'start_url' not in manifest
    assert call(server.port,'GET','/api/status')[0]==401
    assert call(server.port,'GET','/api/status',{'X-LeGamer-Token':TOKEN+'x'})[0]==401
    assert call(server.port,'GET',f'/api/status?token={TOKEN}')[0]==401   # only the header counts
    code,cache,_=call(server.port,'GET','/api/status',{'X-LeGamer-Token':TOKEN});assert code==200 and cache=='no-store'
    assert call(server.port,'GET','/nope')[0]==404


def test_toggle_needs_token_and_requested_with_header(server):
    assert call(server.port,'POST','/api/toggle',{'X-LeGamer-Token':TOKEN})[0]==401
    assert call(server.port,'POST','/api/toggle',{'X-LeGamer-Token':TOKEN,'X-Requested-With':'XMLHttpRequest'})[0]==401
    assert call(server.port,'POST','/api/toggle',WRITE)[0]==401
    assert server.toggles==[]
    assert call(server.port,'POST','/api/toggle',{'X-LeGamer-Token':TOKEN,**WRITE})[0]==202
    assert len(server.toggles)==1 and server.toggles[0] is not threading.main_thread()


def raw(port,head):
    """Send exact request bytes, read until the server closes; the 5 s client timeout fails a hung server."""
    with socket.create_connection(('127.0.0.1',port),timeout=5) as s:
        s.sendall(head);data=b''
        while chunk:=s.recv(4096):data+=chunk
    return int(data.split(b' ',2)[1]) if data else None


def toggle_head(length,token=TOKEN):
    auth=f'X-LeGamer-Token: {token}\r\nX-Requested-With: leGamer\r\n' if token else ''
    return f'POST /api/toggle HTTP/1.1\r\nHost: x\r\n{auth}Content-Length: {length}\r\n\r\n'.encode()


def test_stalled_client_is_dropped_after_the_socket_timeout(server,monkeypatch):
    import time
    assert phone_remote._Handler.timeout==10
    monkeypatch.setattr(phone_remote._Handler,'timeout',.5)
    with socket.create_connection(('127.0.0.1',server.port),timeout=5) as s:
        s.sendall(b'POST /api/toggle HTTP/1.1\r\nHost: x\r\n');start=time.monotonic()   # headers never finish
        try:left=s.recv(4096)
        except ConnectionResetError:left=b''
        assert left==b'' and time.monotonic()-start<3
    assert server.toggles==[]


def test_bad_content_length_gets_an_answer(server):
    assert raw(server.port,toggle_head('abc'))==400 and server.toggles==[]
    assert raw(server.port,toggle_head(-1))==202 and len(server.toggles)==1   # clamped to 0, never read(-1)


def test_gate_answers_before_any_body_is_read(server,monkeypatch):
    # Promised 4096 body bytes never arrive: reading them first would stall past the client's 5 s timeout.
    assert raw(server.port,toggle_head(4096,token='wrong'))==401
    assert raw(server.port,toggle_head(4096,token=''))==401
    monkeypatch.setattr(phone_remote,'client_allowed',lambda address:False)
    assert raw(server.port,toggle_head(4096))==403 and server.toggles==[]


def test_rotation_invalidates_the_old_token(server):
    server.set_token('fresh-token-0123456789abcdefghij')
    assert call(server.port,'GET','/api/status',{'X-LeGamer-Token':TOKEN})[0]==401
    assert call(server.port,'POST','/api/toggle',{'X-LeGamer-Token':TOKEN,**WRITE})[0]==401
    assert status_of(server.port,'fresh-token-0123456789abcdefghij')[0]==200 and server.toggles==[]


def test_only_lan_and_loopback_clients(server,monkeypatch):
    assert client_allowed('127.0.0.1') and client_allowed('192.168.0.5') and client_allowed('10.1.2.3') and client_allowed('172.16.0.9')
    assert not client_allowed('8.8.8.8') and not client_allowed('1.1.1.1') and not client_allowed('100.64.0.1')
    monkeypatch.setattr(phone_remote,'client_allowed',lambda address:False)   # stand in for a public peer; the loopback socket cannot be one
    assert call(server.port,'GET','/')[0]==403
    assert call(server.port,'POST','/api/toggle',{'X-LeGamer-Token':TOKEN,**WRITE})[0]==403 and server.toggles==[]


def test_status_is_a_snapshot_of_pushed_state(server):
    code,data=status_of(server.port,TOKEN)
    assert code==200 and data['status']=='idle' and not data['active'] and data['target_label']=='모니터'
    server.set_status(dict(status='recording',active=True,target_kind='window',active_game_name='celeste',segment_count=3,drop_count=1,error='',capture=(1,2)))
    code,data=status_of(server.port,TOKEN)
    assert {k:data[k] for k in ('status','active','target_label','segment_count','drop_count')}=={'status':'recording','active':True,'target_label':'celeste','segment_count':3,'drop_count':1}
    assert 0<=data['elapsed_s']<5 and 'capture' not in data
    server.set_status(dict(status='error',active=False,error='캡처 실패'))
    assert status_of(server.port,TOKEN)[1]['error']=='캡처 실패'


def test_start_stop_lifecycle_and_busy_port():
    remote=PhoneRemote(TOKEN,lambda:None,host='127.0.0.1',port=0);remote.start();port=remote.port
    assert remote.running and port>0 and remote.url()==f'http://127.0.0.1:{port}/#t={TOKEN}' and remote.thread.daemon
    thread=remote.thread;remote.stop();remote.stop()
    assert not remote.running and not thread.is_alive() and refused(port)
    with socket.socket() as taken:
        taken.bind(('127.0.0.1',0));taken.listen();busy=taken.getsockname()[1]
        with pytest.raises(OSError):PhoneRemote(TOKEN,lambda:None,host='127.0.0.1',port=busy).start()


# ---- TrayApp wiring

@pytest.fixture(scope='module')
def app():
    from PySide6.QtWidgets import QApplication
    yield QApplication.instance() or QApplication([])


@pytest.fixture
def tray(app,tmp_path,monkeypatch):
    from legamer.ui.app import TrayApp
    from PySide6.QtWidgets import QApplication
    monkeypatch.setenv('LEGAMER_FFMPEG',str(tmp_path/'no-ffmpeg.exe'))
    shell=TrayApp(tmp_path/'out',demo=True);shell.demo_timer.stop();shell.preview_timer.stop()
    shell.prefs=RecordingPrefs(phone_remote_port=free_port());shell.prefs_path=tmp_path/'prefs.json';shell.phone_host='127.0.0.1';shell.action('save')
    yield shell
    from PySide6.QtCore import QEvent
    shell.cleanup();QApplication.processEvents();QApplication.sendPostedEvents(None,QEvent.Type.DeferredDelete)   # no exec() loop: deleteLater needs this


def test_demo_hud_never_listens(tray):
    port=tray.prefs.phone_remote_port;tray.prefs.phone_remote=True;tray.sync_phone_remote()
    assert tray.phone is None and refused(port)
    tray.open_settings()
    assert not tray.settings.phone_choice.isEnabled() and '데모' in tray.settings.phone_status.text() and tray.settings.pairing.isHidden()


def test_default_prefs_open_no_socket(tray):
    tray.demo=False   # the normal-mode gate, without native capture backends
    tray.sync_phone_remote()
    assert tray.phone is None and refused(tray.prefs.phone_remote_port) and '폰 리모컨' not in tray.tray.toolTip()


def test_phone_toggle_reaches_toggle_record_through_a_queued_signal(tray,tmp_path):
    from PySide6.QtWidgets import QApplication
    tray.demo=False;tray.open_settings();port=tray.prefs.phone_remote_port
    tray.settings.phone_choice.buttons['on'].click()
    saved=RecordingPrefs.load(tmp_path/'prefs.json');token=saved.phone_remote_token
    assert tray.phone is not None and saved.phone_remote and token and tray.phone.port==port
    assert tray.settings.qr.text==f'http://127.0.0.1:{port}/#t={token}' and not tray.settings.pairing.isHidden()
    assert tray.settings.phone_status.text()==f'실행 중 · http://127.0.0.1:{port}' and '폰 리모컨 켜짐' in tray.tray.toolTip()
    seen=[];tray.command.connect(lambda name,value:seen.append((name,threading.current_thread())))
    assert call(port,'POST','/api/toggle',{'X-LeGamer-Token':token,**WRITE})[0]==202
    assert seen==[]   # the handler thread only queued it
    QApplication.processEvents()
    assert seen==[('record',threading.main_thread())]
    tray.apply_state({**tray.state,'active_game_name':'celeste','segment_count':4})
    data=status_of(port,token)[1];assert (data['target_label'],data['segment_count'])==('celeste',4)
    tray.settings.rotate_token.click();new=RecordingPrefs.load(tmp_path/'prefs.json').phone_remote_token
    assert new!=token and status_of(port,token)[0]==401 and status_of(port,new)[0]==200 and tray.settings.qr.text.endswith('#t='+new)
    tray.settings.phone_choice.buttons['off'].click()
    assert tray.phone is None and refused(port) and tray.settings.pairing.isHidden() and tray.settings.phone_status.text()=='꺼짐'
    assert not RecordingPrefs.load(tmp_path/'prefs.json').phone_remote


def test_busy_port_is_shown_not_raised(tray):
    tray.demo=False;tray.open_settings()
    with socket.socket() as taken:
        taken.bind(('127.0.0.1',tray.prefs.phone_remote_port));taken.listen()
        tray.settings.phone_choice.buttons['on'].click()
    assert tray.phone is None and f'포트 {tray.prefs.phone_remote_port}' in tray.phone_error
    assert tray.phone_error in tray.tray.toolTip() and tray.settings.phone_status.text()==tray.phone_error and not tray.settings.phone_dot.ok
