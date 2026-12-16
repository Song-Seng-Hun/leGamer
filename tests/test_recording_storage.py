import os
import errno
import json
import time

from legamer.dataset import ReplayEnv,list_episodes
from legamer.ui import recording_storage
from legamer.ui.state import TrayStatus
from test_audio_async import controller
from test_audio_flac import decode
from test_step9g_voice_goals import FakeAudioSource


def start_with_audio(root):
    ctrl,clock,games,cues=controller(root)
    mic=FakeAudioSource()
    ctrl.record_audio=True
    ctrl.audio_source_factory=lambda:mic
    ctrl.start()
    assert ctrl.status==TrayStatus.RECORDING and ctrl.audio_sidecar is not None
    stop=time.monotonic()+2
    while not ctrl.audio_sidecar.frames and time.monotonic()<stop:time.sleep(.01)
    assert ctrl.audio_sidecar.frames==32000
    ctrl.poll();clock.t+=100_000_000;ctrl.poll()
    return ctrl,clock,games,cues,mic


def test_falling_space_warns_then_stops_before_next_frame_and_saves_media(tmp_path,monkeypatch):
    free=5*1024**3; queries=[]
    def disk_free(path):
        queries.append(path)
        return free
    monkeypatch.setattr(recording_storage,'free_bytes',disk_free)
    ctrl,clock,games,cues,mic=start_with_audio(tmp_path)
    try:
        assert len(queries)==1  # The capture tick reuses the startup reading.
        free=900*recording_storage.MIB
        ctrl._storage_next_check=0;clock.t+=100_000_000;ctrl.poll()
        assert ctrl.snapshot()['storage_level']=='warning' and ctrl.status==TrayStatus.RECORDING
        episode=ctrl.session.segment.episode_id
        frames=len(ctrl.session.segment.frames)
        captures=ctrl.backend.captures
        free=ctrl.storage_reserve_bytes-1
        assert free>recording_storage.MIN_FINALIZE_BYTES
        ctrl._storage_next_check=0;clock.t+=50_000_000;ctrl.poll()
        state=ctrl.snapshot()
        assert state['storage_level']=='stopped' and not state['active']
        assert ctrl.status==TrayStatus.IDLE and ctrl.backend.captures==captures
        assert games[0].closed and mic.stopped and cues==['start','stop']
        assert ctrl.wait_audio_finalizers(15) and not ctrl.audio_finalize_errors
        assert list_episodes(tmp_path)==[episode]
        replay=ReplayEnv(tmp_path,episode)
        assert replay.validate()['frame_count']==frames
        from legamer.tools.stt_batch import read_mic_audio
        mic_ref=tmp_path/'audio'/(episode+'.micref')
        game_track=tmp_path/'game_audio'/(episode+'.flac')
        for sidecar in (mic_ref,game_track.with_suffix('.json')):
            info=json.loads(sidecar.read_bytes())
            assert info['video_start_ns']==replay.meta.start_ns and info['video_end_ns']==replay.meta.end_ns
        values=read_mic_audio(mic_ref)
        assert len(values)>0 and (values==1/32768).all()
        assert decode(game_track) and set(decode(game_track))=={0,1}
        sessions=list((tmp_path/'audio_sessions').glob('*.flac'))
        assert len(sessions)==1 and decode(sessions[0])
        assert not list((tmp_path/'.pending').iterdir())
        assert not list((tmp_path/'.audio-pending').glob('*.pcm')) and not games[0].path.exists()

        free=10*1024**3;ctrl.start()
        assert ctrl.snapshot()['storage_level']=='' and ctrl.status==TrayStatus.RECORDING
    finally:
        ctrl.stop(cue=False);ctrl.wait_audio_finalizers(10)


def test_storage_refuses_new_recording_before_devices_start(tmp_path,monkeypatch):
    monkeypatch.setattr(recording_storage,'free_bytes',lambda path:0)
    ctrl,_,games,cues=controller(tmp_path)
    ctrl.start()
    assert ctrl.snapshot()['storage_level']=='critical' and not games and not cues
    assert ctrl.session is None and not (tmp_path/'.writer.lock').exists()


def test_late_enospc_keeps_video_recovery_journal_and_audio_jobs(tmp_path,monkeypatch):
    monkeypatch.setattr(recording_storage,'free_bytes',lambda path:10*1024**3)
    ctrl,clock,games,_,_=start_with_audio(tmp_path)
    session=ctrl.session
    eid=session.segment.episode_id
    stage=session.segment.stage
    mic=ctrl.audio_sidecar
    def fail(*args,**kwargs):raise OSError(errno.ENOSPC,'simulated write failure')
    monkeypatch.setattr(session.segment,'append',fail)
    monkeypatch.setattr(session,'_finalize_segment',fail)
    clock.t+=100_000_000;ctrl.poll();ctrl.wait_audio_finalizers(10)
    assert ctrl.snapshot()['storage_level']=='stopped'
    assert ctrl.status==TrayStatus.ERROR and ctrl.session is None and not list_episodes(tmp_path)
    assert (tmp_path/'.writer.lock').exists() == (os.name != 'nt')
    assert (stage/'frames.rgb').stat().st_size and len((stage/'capture_frames.jsonl').read_bytes().splitlines())==2
    assert games[0].path.is_file() and json.loads(games[0].job_path.read_text())['segments'][0]['episode_id']==eid
    assert mic.path.is_file() and mic.meta_path.is_file()
