import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import json,socket
import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor,QImage
from PySide6.QtWidgets import QApplication
from legamer.ui.hud import ProtectedOverlay,SubtitleOverlay
from legamer.ui.input_hud import InputOverlay
from legamer.ui.mic_hud import MicOverlay
from legamer.ui.score_hud import ScoreOverlay,LIVE_NS,format_score,format_reward
from legamer.ui.state import display_tag,TAG_MAX

READING=dict(score=1250.,reward=1.,event_tag='coin',outcome=None,last_event_ns=10,event_count=1)

@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])

def render(widget):return widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)

def count(image,predicate):
    return sum(predicate(image.pixelColor(x,y)) for x in range(image.width()) for y in range(image.height()) if image.pixelColor(x,y).alpha()>200)

blue=lambda c:c.blue()>200 and c.red()<120 and c.green()>150
red=lambda c:c.red()>200 and c.green()<140 and c.blue()<140

def opaque(image):return sum(image.pixelColor(x,y).alpha()>60 for x in range(image.width()) for y in range(image.height()))

def test_paints_nothing_without_a_mod_packet(app):
    hud=ScoreOverlay();assert isinstance(hud,ProtectedOverlay)
    for reading in (None,{},dict(READING,event_count=0)):
        hud.reading=reading;assert not hud.has_signal() and opaque(render(hud))==0
    hud.reading=dict(READING);image=render(hud)
    assert 0<opaque(image)<image.width()*image.height()*.25   # text only, no card

@pytest.mark.parametrize('screen',[QRect(0,0,1920,1040),QRect(0,0,1280,680),QRect(-2560,0,2560,1400)])
def test_top_right_clear_of_other_overlays(app,screen):
    hud,keys,mic,subtitle=ScoreOverlay(),InputOverlay(),MicOverlay(),SubtitleOverlay()
    for overlay in (hud,keys,mic,subtitle):overlay.screen_rect=lambda screen_arg=None:screen;overlay.anchor()
    g=hud.geometry();assert screen.contains(g)
    assert g.right()==screen.right()-24 and g.top()==screen.top()+24
    for other in (keys,mic,subtitle):assert not g.intersects(other.geometry())

def test_dot_live_then_stale_and_refreshed_by_new_packet(app):
    now=[0];hud=ScoreOverlay(clock=lambda:now[0]);hud.reading=dict(READING,score=None,reward=0.)
    assert hud.live() and count(render(hud),blue)>0
    now[0]+=LIVE_NS-1;hud.reading=dict(READING,score=None,reward=0.);assert hud.live()   # same packet count: no refresh
    now[0]+=2;assert not hud.live() and count(render(hud),blue)==0
    hud.reading=dict(READING,score=None,reward=0.,event_count=2);assert hud.live()

def test_reward_colors_and_number_formats(app):
    hud=ScoreOverlay(clock=lambda:0)
    hud.reading=dict(READING,score=None,reward=-1.,event_count=1);negative=render(hud)
    hud.reading=dict(READING,score=None,reward=1.,event_count=2);positive=render(hud)
    assert count(negative,red)>0 and count(positive,red)==0
    assert count(positive,blue)>count(negative,blue)   # dot is blue in both; reward adds more
    assert [format_score(v) for v in (1250.,125.5,125.,-3.25,0.)]==['1,250','125.5','125','-3.25','0']
    assert format_score(1e20)=='1e+20' and [format_reward(v) for v in (1.,-1.,0.,2.25)]==['+1.0','-1.0','0.0','+2.2']
    hud.reading=dict(READING,score=125.,reward=0.5,event_count=3);assert [t for t,_ in hud.primary_runs()]==['125','+0.5']

def test_reward_sign_and_colour_follow_the_shown_decimal(app):
    from legamer.ui.score_hud import reward_color,NEUTRAL,NEGATIVE
    from legamer.ui.icons import ACCENT
    assert [format_reward(v) for v in (.04,-.04,.05,-.06,-0.)]==['0.0','0.0','+0.1','-0.1','0.0']
    assert [reward_color(v) for v in (.04,-.04,.06,-.06)]==[NEUTRAL,NEUTRAL,ACCENT,NEGATIVE]
    hud=ScoreOverlay(clock=lambda:0)
    for i,reward in enumerate((.04,-.04),1):
        hud.reading=dict(READING,score=None,reward=reward,event_count=i);(text,color),=hud.primary_runs()
        assert text=='0.0' and color==QColor(NEUTRAL) and count(render(hud),red)==0

def test_long_korean_tag_with_loss_fits_the_window(app):
    from PySide6.QtGui import QFontMetricsF
    from legamer.ui.score_hud import PAD
    hud=ScoreOverlay(clock=lambda:0);tag='보스전마지막페이즈클리어보너스획득연속콤보대성공'[:TAG_MAX];assert len(tag)==TAG_MAX
    metrics=QFontMetricsF(hud.small);hud.reading=dict(READING,event_tag=tag,outcome='loss')
    assert sum(metrics.horizontalAdvance(t) for t,_ in hud.detail_runs())<=hud.width()-2*PAD   # the real 440 px window
    hud.reading=dict(READING,event_tag='coin',outcome='loss',event_count=2);assert [t for t,_ in hud.detail_runs()]==['coin','  ·  ','LOSS']
    # Glyph widths depend on which fonts Qt resolved, so force the overflow: narrow the window to half the unelided line.
    hud.setFixedWidth(int(metrics.horizontalAdvance(tag+'  ·  LOSS')/2)+2*PAD)
    hud.reading=dict(READING,event_tag=tag,outcome='loss',event_count=3);runs=[t for t,_ in hud.detail_runs()]
    assert runs[1:]==['  ·  ','LOSS'] and runs[0].endswith('…') and tag.startswith(runs[0][:-1])
    assert sum(metrics.horizontalAdvance(t) for t in runs)<=hud.width()-2*PAD

def test_untrusted_tag_is_one_short_line(app):
    assert display_tag('boss\x00\x1b[31m\nkill\x7f‮  now\t\t!')=='boss[31m kill now !'
    long=display_tag('x'*200);assert len(long)==TAG_MAX and long.endswith('…')
    assert display_tag(None)=='' and display_tag(' \n\t ')==''
    hud=ScoreOverlay(clock=lambda:0);hud.reading=dict(READING,event_tag='a\nb'*40,outcome='win')
    runs=[t for t,_ in hud.detail_runs()];assert runs[-1]=='WIN' and '\n' not in runs[0] and len(runs[0])<=TAG_MAX

def controller(tmp_path,bridge):
    from test_step3 import FakeClock,FakeBackend
    from legamer.ui.state import SessionController
    c=FakeClock();ctrl=SessionController(tmp_path,backend=FakeBackend(c),clock_factory=lambda:c,feedback_bridge=bridge);ctrl.select_target(123)
    return ctrl,c

def send(bridge,**packet):
    with socket.socket(socket.AF_INET,socket.SOCK_DGRAM) as sender:sender.sendto(json.dumps(packet).encode(),('127.0.0.1',bridge.port))

def test_controller_tracks_mod_packets_only_and_resets_per_session(tmp_path):
    from legamer.runtime.feedback_bridge import LoopbackFeedbackBridge
    with LoopbackFeedbackBridge(port=0) as bridge:
        ctrl,c=controller(tmp_path,bridge)
        ctrl.start();ctrl.poll();eid=ctrl.session.segment.episode_id
        assert ctrl.snapshot()['score_hud'] is None
        assert ctrl.mark_feedback(1.,event_tag='good_play');assert ctrl.snapshot()['score_hud'] is None   # hotkey is not a mod link
        send(bridge,episode_id=eid,reward=1.,score=10.,event_tag='coin\x7f‮'+'z'*60,occurred_ns=c.t)
        c.t+=10_000_000;ctrl.poll();first=ctrl.snapshot()['score_hud']
        assert first['score']==10. and first['reward']==1. and first['event_count']==1 and first['last_event_ns']>0
        assert len(first['event_tag'])<=TAG_MAX and '\x7f' not in first['event_tag'] and '‮' not in first['event_tag']
        send(bridge,episode_id=eid,reward=-1.,outcome='loss')   # only reward/outcome change: score sticks
        c.t+=10_000_000;ctrl.poll();second=ctrl.snapshot()['score_hud']
        assert second['score']==10. and second['reward']==-1. and second['outcome']=='loss' and second['event_count']==2 and second['event_tag']==''
        ctrl.stop();assert ctrl.snapshot()['score_hud'] is None
        c.t+=1_000_000_000;ctrl.start();ctrl.poll();assert ctrl.snapshot()['score_hud'] is None
        ctrl.stop()

def test_tray_shows_score_only_while_recording_with_a_reading(tmp_path,app,monkeypatch):
    from legamer.ui.app import TrayApp
    monkeypatch.setattr(QApplication,'beep',lambda:None)
    shell=TrayApp(tmp_path,demo=True,capture_input=False);shell.demo_timer.stop();shell.preview_timer.stop()
    try:
        recording=dict(shell.state,status='recording',active=True)
        shell.apply_state(recording);assert not shell.score_hud.isVisible()
        shell.apply_state(dict(recording,score_hud=dict(READING)));assert shell.score_hud.isVisible() and shell.score_hud.reading['score']==1250.
        shell.apply_state(dict(recording,score_hud=None));assert not shell.score_hud.isVisible()
        shell.apply_state(dict(recording,score_hud=dict(READING)));shell.apply_state(dict(shell.state,status='idle',active=False))
        assert not shell.score_hud.isVisible() and not shell.score_hud.has_signal()
    finally:shell.cleanup()
