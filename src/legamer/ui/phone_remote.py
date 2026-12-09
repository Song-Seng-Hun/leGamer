"""LAN phone remote: a stdlib HTTP server for one big record button on a phone. Off unless the user turns it on.
Handler threads never touch Qt or SessionController: a toggle only calls `on_toggle` (TrayApp passes a queued
signal's emit), and /api/status reads a lock-guarded snapshot that TrayApp pushes from the GUI thread."""
import hmac,ipaddress,json,socket,threading,time
from http.server import BaseHTTPRequestHandler,ThreadingHTTPServer
from urllib.parse import urlsplit
from .phone_page import PAGE,MANIFEST,ICON_SVG

def lan_ip():
    """IPv4 address other devices on the LAN reach this PC at. The UDP connect sends nothing; it only picks the outgoing interface."""
    try:
        with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as probe:probe.connect(('192.0.2.1',80));return probe.getsockname()[0]
    except OSError:   # no route at all (offline PC): fall back to the host name
        try:return socket.gethostbyname(socket.gethostname())
        except OSError:return '127.0.0.1'

def client_allowed(address):
    """Only LAN and this PC; a public client means the PC sits on an open network."""
    ip=ipaddress.ip_address(address)
    return ip.is_private or ip.is_loopback

def status_snapshot(state):
    """The few TrayApp state values the phone shows."""
    label=state.get('tracked_target_label') or state.get('active_game_name') or ('모니터' if state.get('target_kind','monitor')=='monitor' else '선택한 창')
    return dict(status=state.get('status','idle'),active=bool(state.get('active')),saving=bool(state.get('saving')),target_label=label,
        segment_count=int(state.get('segment_count') or 0),drop_count=int(state.get('drop_count') or 0),error=state.get('error') or '')

class _Server(ThreadingHTTPServer):
    allow_reuse_address=False   # on Windows SO_REUSEADDR would let a second bind share a busy port instead of failing
    daemon_threads=True

class _Handler(BaseHTTPRequestHandler):
    server_version='leGamer'
    timeout=10   # socket timeout: a client that stalls mid-request is dropped instead of holding a thread
    def log_message(self,format,*args):pass   # pythonw has no stderr; requests are not worth logging
    def send(self,code,body,kind):
        body=body.encode('utf-8') if isinstance(body,str) else body
        self.send_response(code);self.send_header('Content-Type',kind);self.send_header('Content-Length',str(len(body)))
        self.send_header('Cache-Control','no-store');self.send_header('X-Content-Type-Options','nosniff');self.end_headers();self.wfile.write(body)
    def send_json(self,code,data):self.send(code,json.dumps(data,ensure_ascii=False),'application/json; charset=utf-8')
    def admitted(self):
        if client_allowed(self.client_address[0]):return True
        self.send_json(403,{'error':'LAN only'});return False
    def authorized(self,*,write=False):
        given=self.headers.get('X-LeGamer-Token','').encode('utf-8');token=self.server.remote.token.encode('utf-8')
        ok=bool(token) and hmac.compare_digest(given,token) and (not write or self.headers.get('X-Requested-With')=='leGamer')
        if not ok:self.send_json(401,{'error':'unauthorized'})
        return ok
    def do_GET(self):
        if not self.admitted():return
        path=urlsplit(self.path).path
        if path in ('/','/index.html'):self.send(200,PAGE,'text/html; charset=utf-8')
        elif path=='/manifest.webmanifest':self.send(200,MANIFEST,'application/manifest+json; charset=utf-8')
        elif path=='/icon.svg':self.send(200,ICON_SVG,'image/svg+xml')
        elif path=='/api/status':
            if self.authorized():self.send_json(200,self.server.remote.status())
        else:self.send_json(404,{'error':'not found'})
    def do_POST(self):
        # Gate first: a stranger never gets the server to wait on a body.
        if not self.admitted():return
        if urlsplit(self.path).path!='/api/toggle':self.send_json(404,{'error':'not found'});return
        if not self.authorized(write=True):return
        try:length=max(0,min(int(self.headers.get('Content-Length') or 0),4096))
        except ValueError:self.send_json(400,{'error':'bad Content-Length'});return
        if length:self.rfile.read(length)   # drain the small body the page may send so the reply is not cut off by a reset
        if not self.server.remote.status().get('saving'):self.server.remote.on_toggle()
        self.send_json(202,{'ok':True})

class PhoneRemote:
    """start() raises OSError when the port cannot be bound; stop() is safe to call twice."""
    def __init__(self,token,on_toggle,*,host='0.0.0.0',port=18765):
        self.on_toggle=on_toggle;self.host=host;self.port=port;self.ip=None;self.httpd=None;self.thread=None
        self.lock=threading.Lock();self._token=token;self._status=status_snapshot({});self._since=time.monotonic()
    @property
    def token(self):
        with self.lock:return self._token
    def set_token(self,token):
        with self.lock:self._token=token
    def set_status(self,state):
        snap=status_snapshot(state)
        with self.lock:
            if snap['status']!=self._status['status'] or snap['active']!=self._status['active']:self._since=time.monotonic()
            self._status=snap
    def status(self):
        with self.lock:return {**self._status,'elapsed_s':round(time.monotonic()-self._since,1)}
    @property
    def running(self):return self.httpd is not None
    def start(self):
        httpd=_Server((self.host,self.port),_Handler);httpd.remote=self
        self.httpd=httpd;self.port=httpd.server_address[1];self.refresh_ip()
        self.thread=threading.Thread(target=httpd.serve_forever,kwargs={'poll_interval':.2},name='phone-remote',daemon=True);self.thread.start()
    def stop(self):
        if self.httpd is None:return
        self.httpd.shutdown();self.httpd.server_close();self.thread.join(2);self.httpd=None;self.thread=None
    def refresh_ip(self):self.ip=self.host if self.host not in ('0.0.0.0','') else lan_ip()
    def url(self):
        """Pairing URL for the QR: the token rides in the fragment, which browsers never send to the server."""
        return f'http://{self.ip}:{self.port}/#t={self.token}'
