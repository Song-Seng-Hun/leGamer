import os
os.environ['QT_QPA_PLATFORM']='offscreen'
import pytest
from PySide6.QtCore import QRect
from PySide6.QtGui import QColor,QImage
from PySide6.QtWidgets import QApplication
from legamer.ui.hud import ProtectedOverlay,SubtitleOverlay
from legamer.ui.input_hud import InputOverlay
from legamer.ui.mic_hud import MicOverlay,PEAK_HOLD_NS

NORMAL=dict(device='Fixture mic',rms_db=-18.,too_quiet=False,error='')
QUIET=dict(device='Fixture mic',rms_db=-70.,too_quiet=True,error='')
ERROR=dict(device='Fixture mic',rms_db=-120.,too_quiet=True,error='device failed')

@pytest.fixture(scope='module')
def app():return QApplication.instance() or QApplication([])

def render(widget):return widget.grab().toImage().convertToFormat(QImage.Format_ARGB32)   # un-premultiplied, so dimmed states keep their hue

def colored(image,predicate):
    return sum(predicate(QColor(image.pixel(x,y))) for x in range(image.width()) for y in range(image.height()) if image.pixelColor(x,y).alpha()>60)

def test_meter_is_small_vertical_and_cardless(app):
    mic=MicOverlay();assert isinstance(mic,ProtectedOverlay)
    assert 14<=mic.width()<=20 and 60<=mic.height()<=90 and mic.height()>mic.width()*3
    mic.reading=dict(QUIET);image=render(mic)
    opaque=sum(image.pixelColor(x,y).alpha()>200 for x in range(image.width()) for y in range(image.height()))
    assert opaque<image.width()*image.height()*.5   # no filled card behind it

def test_level_lights_segments_bottom_to_top(app):
    mic=MicOverlay();mic.reading=dict(NORMAL,rms_db=-30.);image=render(mic)
    blue=lambda c:c.blue()>200 and c.red()<120
    def lit(index):
        r=mic.segment_rect(index).toRect();return image.pixelColor(r.center()).alpha()>150 and blue(image.pixelColor(r.center()))
    assert lit(0) and not lit(6)

def test_three_states_render_differently(app):
    images={}
    for name,reading in (('normal',NORMAL),('quiet',QUIET),('error',ERROR)):
        mic=MicOverlay();mic.reading=dict(reading);images[name]=render(mic)
    blue=lambda c:c.blue()>200 and c.red()<120
    amber=lambda c:c.red()>200 and 120<c.green()<220 and c.blue()<120
    red=lambda c:c.red()>200 and c.green()<140 and c.blue()<140
    assert colored(images['normal'],blue)>colored(images['quiet'],blue) and colored(images['normal'],blue)>colored(images['error'],blue)
    assert colored(images['quiet'],amber)>0 and colored(images['normal'],amber)==0
    assert colored(images['error'],red)>colored(images['quiet'],red) and colored(images['normal'],red)==0

def test_tooltip_carries_device_status_and_error(app):
    mic=MicOverlay();mic.reading=dict(QUIET);assert 'Fixture mic' in mic.toolTip() and '너무 작아요' in mic.toolTip()
    mic.reading=dict(ERROR);assert 'device failed' in mic.toolTip() and '오류' in mic.toolTip()
    mic.reading=None;assert mic.reading=={}

def test_peak_holds_then_follows_level(app):
    now=[0];mic=MicOverlay(clock=lambda:now[0])
    mic.reading=dict(NORMAL,rms_db=-6.);loud=mic.peak
    now[0]+=PEAK_HOLD_NS//2;mic.reading=dict(NORMAL,rms_db=-50.);assert mic.peak==loud
    now[0]+=PEAK_HOLD_NS;mic.reading=dict(NORMAL,rms_db=-50.);assert mic.peak<loud

@pytest.mark.parametrize('screen',[QRect(0,0,1920,1040),QRect(0,0,1280,680),QRect(-2560,0,2560,1400)])
def test_anchor_clear_of_input_and_subtitle(app,screen):
    mic,keys,subtitle=MicOverlay(),InputOverlay(),SubtitleOverlay()
    for overlay in (mic,keys,subtitle):overlay.screen_rect=lambda screen_arg=None:screen;overlay.anchor()
    assert screen.contains(mic.geometry())
    assert not mic.geometry().intersects(keys.geometry()) and not mic.geometry().intersects(subtitle.geometry())
    assert mic.geometry().left()>keys.geometry().right() and mic.geometry().bottom()==keys.geometry().bottom()
