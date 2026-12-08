"""Record start/stop chimes synthesized in memory (stdlib only): start rises D5 -> A5 (280 ms), stop falls G5 -> D5 (300 ms), loud enough to notice mid-game.
Kept out of the recording by order, not by filtering: SessionController plays `start` to the end before the mic
opens and `stop` only after the mic and segment are closed. leGamer's own output is outside the per-process
game-audio loopback, so game_audio/ never hears either."""
import functools,io,math,os,struct,threading,wave

RATE=44100
LEVEL=.6                      # peak as a share of full scale: loud enough to catch while absorbed in a game
FADE_S=.008
NOTES={'start':((587.33,.14),(880.,.14)),'stop':((783.99,.15),(587.33,.15))}   # (Hz, seconds) per note

def _note(freq,seconds):
    """Sine with a soft octave overtone; 8 ms fades so the note edges do not click."""
    n=round(RATE*seconds);fade=round(RATE*FADE_S)
    for i in range(n):
        phase=2*math.pi*freq*i/RATE
        yield LEVEL*min(1.,i/fade,(n-1-i)/fade)*(math.sin(phase)+.25*math.sin(2*phase))/1.25

@functools.cache
def cue_wav(name):
    """Mono 16-bit PCM WAV bytes for 'start' or 'stop'; built once per run."""
    samples=[round(s*32767) for freq,seconds in NOTES[name] for s in _note(freq,seconds)]
    out=io.BytesIO()
    with wave.open(out,'wb') as wav:
        wav.setnchannels(1);wav.setsampwidth(2);wav.setframerate(RATE);wav.writeframes(struct.pack(f'<{len(samples)}h',*samples))
    return out.getvalue()

def os_sound_allowed(*,enabled=True,demo=False):
    """Real Windows desktop runs only: never under tests, offscreen/minimal Qt, --demo-hud or the settings switch off."""
    return (bool(enabled) and not demo and os.name=='nt' and os.environ.get('LEGAMER_TEST_NO_OS_INPUT')!='1'
        and os.environ.get('QT_QPA_PLATFORM') not in ('offscreen','minimal'))

def _os_play(data):
    import winsound
    winsound.PlaySound(data,winsound.SND_MEMORY|winsound.SND_NODEFAULT)   # returns when the sound has finished

def play(name,*,enabled=True,demo=False):
    """'start' returns after the chime has played; 'stop' plays on a short-lived thread and returns at once
    (winsound refuses SND_ASYNC from memory). False when a guard kept it silent."""
    data=cue_wav(name)
    if not os_sound_allowed(enabled=enabled,demo=demo):return False
    if name=='start':_os_play(data)
    else:threading.Thread(target=_os_play,args=(data,),name='stop-cue',daemon=True).start()
    return True
