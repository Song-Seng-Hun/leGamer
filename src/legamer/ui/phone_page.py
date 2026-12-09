"""Static files of the phone remote: one big record button page, its web manifest and icon.
The token lives in the URL fragment (#t=...), never reaches the server in a URL, and stays there so
"홈 화면에 추가" keeps it; the page sends it as X-LeGamer-Token on every /api call."""

ICON_SVG='''<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 96 96"><rect width="96" height="96" rx="22" fill="#151a22"/><circle cx="48" cy="48" r="26" fill="#ff3b3b"/></svg>'''

# No start_url: browsers then use the page's own URL, fragment included, as the home-screen start.
MANIFEST='''{"name":"leGamer 리모컨","short_name":"leGamer","display":"standalone","background_color":"#151a22","theme_color":"#151a22",
"icons":[{"src":"/icon.svg","sizes":"any","type":"image/svg+xml","purpose":"any"}]}'''

PAGE='''<!doctype html>
<html lang="ko"><head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1,maximum-scale=1,user-scalable=no,viewport-fit=cover">
<meta name="theme-color" content="#151a22">
<meta name="apple-mobile-web-app-capable" content="yes">
<meta name="mobile-web-app-capable" content="yes">
<meta name="apple-mobile-web-app-status-bar-style" content="black-translucent">
<meta name="apple-mobile-web-app-title" content="leGamer">
<link rel="manifest" href="/manifest.webmanifest">
<link rel="icon" href="/icon.svg" type="image/svg+xml">
<title>leGamer 리모컨</title>
<style>
*{box-sizing:border-box}
html,body{margin:0;height:100%;background:#151a22;color:#e8ecf3}
body{font-family:-apple-system,"Apple SD Gothic Neo","Malgun Gothic","Noto Sans KR",sans-serif;display:flex;flex-direction:column;align-items:center;
 justify-content:space-between;min-height:100dvh;padding:calc(env(safe-area-inset-top) + 20px) 20px calc(env(safe-area-inset-bottom) + 22px);
 -webkit-tap-highlight-color:transparent;-webkit-user-select:none;user-select:none;-webkit-touch-callout:none}
header{width:100%;display:flex;justify-content:space-between;align-items:baseline;font-size:15px;color:#9aa4b5}
header b{color:#e8ecf3;font-weight:700;letter-spacing:.2px}
#target{max-width:60%;overflow:hidden;text-overflow:ellipsis;white-space:nowrap}
main{display:flex;flex-direction:column;align-items:center;gap:26px;width:100%}
#badge{min-height:34px;padding:7px 14px;border-radius:999px;font-size:14px;line-height:20px;text-align:center;visibility:hidden;max-width:100%;word-break:keep-all}
#badge.warn{visibility:visible;color:#ffb238;background:rgba(255,178,56,.12);border:1px solid rgba(255,178,56,.35)}
#badge.err{visibility:visible;color:#ff8a8a;background:rgba(255,107,107,.12);border:1px solid rgba(255,107,107,.35)}
#go{--face:#2f80ff;--edge:#1c4fa6;width:min(80vw,56vh);aspect-ratio:1;border:0;border-radius:50%;background:var(--face);color:#fff;
 display:flex;flex-direction:column;align-items:center;justify-content:center;gap:10px;font:inherit;cursor:pointer;outline:none;
 box-shadow:0 12px 0 var(--edge),0 26px 44px rgba(0,0,0,.5),inset 0 3px 0 rgba(255,255,255,.22);transition:transform .07s,box-shadow .07s,background .2s}
#go:active,#go.press{transform:translateY(9px);box-shadow:0 3px 0 var(--edge),0 10px 22px rgba(0,0,0,.5),inset 0 3px 0 rgba(255,255,255,.18)}
#go.rec{--face:#ff3b3b;--edge:#a8222a}
#go.stop{--face:#ff3b3b;--edge:#a8222a;outline:7px solid rgba(255,178,56,.6);outline-offset:6px}
#go.off{--face:#2c3646;--edge:#1c2330;color:#9aa4b5}
#label{font-size:clamp(30px,9vw,44px);font-weight:800;letter-spacing:-.5px}
#sub{font-size:16px;opacity:.9;display:flex;align-items:center;gap:8px;min-height:22px;font-variant-numeric:tabular-nums}
.dot{width:10px;height:10px;border-radius:50%;background:#fff;animation:blink 1.2s ease-in-out infinite}
@keyframes blink{50%{opacity:.25}}
footer{font-size:13px;color:#6b7586;display:flex;align-items:center;gap:7px}
footer i{width:7px;height:7px;border-radius:50%;background:#6b7586}
footer.on i{background:#46d39a}
footer.down i{background:#ff6b6b}
</style></head>
<body>
<header><b>leGamer</b><span id="target"></span></header>
<main>
<div id="badge"></div>
<button id="go" class="off" type="button"><span id="label">연결 중…</span><span id="sub"></span></button>
</main>
<footer id="link"><i></i><span id="linktext">연결 중</span></footer>
<script>
const KEY='legamer.token',$=id=>document.getElementById(id);
const fromUrl=new URLSearchParams(location.hash.slice(1)).get('t');
const token=fromUrl||localStorage.getItem(KEY)||'';
if(fromUrl)localStorage.setItem(KEY,fromUrl);
let busy=false,timer=0;
const mmss=s=>{s=Math.max(0,Math.floor(s));return String(Math.floor(s/60)).padStart(2,'0')+':'+String(s%60).padStart(2,'0')};
function badge(kind,text){const b=$('badge');b.className=kind||'';b.textContent=text||''}
function link(kind,text){$('link').className=kind;$('linktext').textContent=text}
async function api(path,opt){
  const r=await fetch(path,Object.assign({cache:'no-store'},opt,{headers:Object.assign({'X-LeGamer-Token':token},(opt||{}).headers)}));
  if(r.status===401)throw new Error('auth');
  if(!r.ok)throw new Error('http '+r.status);
  return r.json();
}
function render(s){
  const saving=!!s.saving,exec=s.status==='executing',active=!!s.active,go=$('go'),sub=$('sub');
  go.className=saving?'off':exec?'stop':active?'rec':'';go.disabled=saving;
  $('label').textContent=saving?'저장 중…':exec?'긴급 정지':active?'정지하고 저장':'녹화 시작';
  sub.textContent='';
  if(!saving&&active&&s.status==='recording'){const d=document.createElement('i');d.className='dot';sub.append(d,mmss(s.elapsed_s)+' · 세그먼트 '+s.segment_count)}
  $('target').textContent=s.target_label||'';
  if(saving)badge();
  else if(exec)badge('warn','AI 실행 중 · 누르면 긴급 정지');
  else if(s.status==='error')badge('err','오류 · '+(s.error||'PC의 트레이 아이콘을 확인하세요'));
  else if(s.status==='paused_focus')badge('warn','일시정지 · 누르면 저장');
  else badge();
  link('on','연결됨');
}
function fail(e){
  const go=$('go');go.className='off';go.disabled=true;$('sub').textContent='';
  if(e&&e.message==='auth'){$('label').textContent='인증 필요';badge('err','토큰이 맞지 않아요 · PC 설정 창의 QR을 다시 찍어 주세요');link('down','인증 실패')}
  else{$('label').textContent='연결 끊김';badge('err','PC와 같은 와이파이인지, 폰 리모컨이 켜져 있는지 확인하세요');link('down','연결 끊김')}
}
async function poll(){
  clearTimeout(timer);
  try{render(await api('/api/status'))}catch(e){fail(e)}
  if(!document.hidden)timer=setTimeout(poll,700);
}
async function keepAwake(){
  try{if(navigator.wakeLock)await navigator.wakeLock.request('screen')}
  catch(e){/* best effort: plain HTTP or a hidden tab refuses the wake lock */}
}
$('go').addEventListener('click',async()=>{
  if(busy||$('go').disabled)return;
  busy=true;if(navigator.vibrate)navigator.vibrate(15);
  try{await api('/api/toggle',{method:'POST',headers:{'X-Requested-With':'leGamer'}})}catch(e){fail(e)}
  setTimeout(()=>{busy=false},400);poll();
});
document.addEventListener('visibilitychange',()=>{if(document.hidden)clearTimeout(timer);else{poll();keepAwake()}});
if(token){poll();keepAwake()}
else{fail({message:'auth'});badge('err','토큰이 없어요 · PC 설정 창의 QR을 찍어 주세요')}
</script>
</body></html>
'''
