import json
import os
from pathlib import Path

import numpy as np
import pytest

from legamer.runtime import voice_capture
from legamer.dataset.mic_source import microphone_archive,select_microphone_audio
from legamer.tools.stt_batch import read_mic_audio,run_batch
from legamer.dataset.speech_fill import build_speech_fill_plan
from test_speech_fill import recording


class Source:
    def __init__(self,samples):self.samples=samples
    def start(self):pass
    def stop(self):pass
    def read_pcm16(self):result=self.samples;self.samples=b'';return result


def test_flac_decoder_reuses_reads_and_closes_replaced_and_failed_sources(tmp_path, monkeypatch):
    import soundfile as sf
    from contextlib import ExitStack
    from legamer.tools.stt_batch import _MicFlacDecoder

    a, b = (tmp_path/f'{name}.flac' for name in ('a', 'b'))
    original = (np.arange(4096) % 128 - 64).astype(np.int16)
    sf.write(a, original, 16000)
    sf.write(b, -original, 16000)
    native = sf.SoundFile
    opened = []

    def track(*args, **kwargs):
        handle = native(*args, **kwargs)
        opened.append(handle)
        return handle

    monkeypatch.setattr(sf, 'SoundFile', track)
    with pytest.raises(ValueError, match='range exceeds'), ExitStack() as stack:
        decoder = _MicFlacDecoder()
        stack.callback(decoder.close)
        for lo, hi in ((1024, 1536), (0, 20), (2, 2), (4096, 4096)):
            value = read_mic_audio(a, sample_range=(lo, hi), _flac_decoder=decoder)
            np.testing.assert_array_equal(value, original[lo:hi].astype('f4')/32768)
        assert len(opened) == 1 and not opened[0].closed
        first = opened[0]
        replacement = tmp_path/'replacement.flac'
        with native(str(replacement), 'w', 16000, 1, subtype='PCM_16') as writer:
            writer.write(-original)
        a.write_bytes(replacement.read_bytes())
        np.testing.assert_array_equal(read_mic_audio(a, _flac_decoder=decoder), -original.astype('f4')/32768)
        assert first.closed and len(opened) == 2
        read_mic_audio(b, _flac_decoder=decoder)
        assert opened[-2].closed and not opened[-1].closed
        read_mic_audio(b, sample_range=(0, 4097), _flac_decoder=decoder)
    assert len(opened) == 3 and all(handle.closed for handle in opened)


def test_indexed_clock_reads_one_snapshot_and_validates_archive(tmp_path, monkeypatch):
    from legamer.dataset import mic_source

    (tmp_path / 'audio').mkdir()
    (tmp_path / 'audio_sessions').mkdir()
    source = tmp_path / 'audio/ep0.micref'
    recording = 'a' * 32
    archive = tmp_path / 'audio_sessions' / f'{recording}.flac'
    archive.touch()
    checksum = 'b' * 64
    info = dict(continuous_recording_id=recording, format='legamer-mic-v1', codec='flac-range',
                file=source.name, sample_rate=16000, archive_episode_count=1, first_sample=1,
                frames=4, archive_origin_ns=0, audio_start_ns=62500, video_start_ns=62000,
                archive_sha256=checksum)
    source.write_text(json.dumps(info), encoding='utf8')
    read = Path.read_bytes
    opens = []

    def count(path):
        if path == source:
            opens.append(path)
        return read(path)

    def archived_hash(path):
        assert path == archive
        return checksum

    monkeypatch.setattr(Path, 'read_bytes', count)
    assert mic_source.read_indexed_microphone_clock(source, 62000, cache=archived_hash) == (62500, 4)
    assert opens == [source]
    with pytest.raises(ValueError, match='mic/episode clock mismatch'):
        mic_source.read_indexed_microphone_clock(source, 61999, cache=archived_hash)
    with pytest.raises(ValueError, match='archive checksum mismatch'):
        mic_source.read_indexed_microphone_clock(source, 62000, cache=lambda _: 'c' * 64)


def test_indexed_context_stt_speech_fill_and_training_goal_evidence(tmp_path,monkeypatch):
    from legamer.dataset.voice_goals import read_episode_goals
    from legamer.dataset.dialogue_augmentation import plan_augmentation
    from legamer.dataset.speech_fill import read_speech_fill_plan
    from legamer.tools import stt_model_hash
    recording(tmp_path,speech=True)
    for path in (tmp_path/'audio').iterdir():path.unlink()
    pcm=(np.arange(960000,dtype=np.int32)%3401-1700).astype('<i2')
    mic=voice_capture.RecordingAudioSidecar(Source(pcm.tobytes()),spool_dir=tmp_path/'.audio-pending',
                                          background=False,clock=lambda:1_000_000_000,indexed_session=True)
    mic.pump()
    for eid in ('a','b'):mic.commit(tmp_path,eid)
    assert not list((tmp_path/'audio').iterdir())
    mic.stop_capture();mic.prepare_finalization(());archive=mic.finalize(())
    assert archive.is_file() and not mic.path.exists() and len(list((tmp_path/'audio_sessions').glob('*.flac')))==1
    b=select_microphone_audio(tmp_path/'audio','b')
    assert b.suffix=='.micref' and not list((tmp_path/'audio').glob('*.flac'))
    assert np.array_equal(read_mic_audio(b,sample_range=(7,27)),pcm[480007:480027].astype('f4')/32768)
    assert microphone_archive(b)[1:3]==(480000,960000)
    class VAD:
        def __call__(self,x,c):return [(0,1000)]
        def close(self):pass
    class STT:
        def transcribe_context(self,x):
            text='확인'
            return [dict(start=0.,end=.03,text=text,confidence=.9,tags=['ko'],words=[dict(start=0.,end=.03,text=text)])]
        def close(self):pass
    args=dict(vad_factory=VAD,stt_factory=lambda *_:STT(),write_goals=True)
    reads=[]
    direct=stt_model_hash.file_sha256
    is_ntfs=stt_model_hash._on_local_ntfs(archive)

    def count_archive_reads(path):
        if path==archive:
            reads.append(path)
        return direct(path)

    monkeypatch.setattr(stt_model_hash,'file_sha256',count_archive_reads)
    import soundfile as sf
    native = sf.SoundFile
    opened = []

    def track_decoder(path, *args, **kwargs):
        handle = native(path, *args, **kwargs)
        if Path(path) == archive:
            opened.append(handle)
        return handle

    monkeypatch.setattr(sf, 'SoundFile', track_decoder)
    run_batch(tmp_path,**args)
    assert reads==[archive]
    assert len(opened) == 1 and opened[0].closed
    original={p.name:p.read_bytes() for p in (tmp_path/'audio').glob('*.stt.json')}
    assert all(row['status']=='skipped_existing' for row in run_batch(tmp_path,**args))
    assert len(reads)==(1 if is_ntfs else 2)
    assert {p.name:p.read_bytes() for p in (tmp_path/'audio').glob('*.stt.json')}==original
    for eid in ('a','b'):
        manifest=json.loads((tmp_path/'audio'/f'{eid}.stt.json').read_bytes())
        assert manifest['schema_version']=='stt-batch-v3' and manifest['audio_samples']==480000
        assert read_episode_goals(tmp_path,eid)[0]['audio_relpath']==f'audio/{eid}.micref'
    database=tmp_path/'.mic-archive-hashes-v1.sqlite3'
    saved=database.read_bytes() if is_ntfs else None
    reads.clear()
    plan=build_speech_fill_plan(tmp_path)
    assert archive.relative_to(tmp_path).as_posix() in {row['path'] for row in plan['source_pins']}
    assert len(reads)==(0 if is_ntfs else 1)
    expected_jobs=plan_augmentation(tmp_path,{})
    if is_ntfs:
        assert not reads and database.read_bytes()==saved
        hidden=tmp_path/'hidden-digest.sqlite3'
        database.rename(hidden)
        try:
            assert build_speech_fill_plan(tmp_path,dry_run=True)==plan
            assert read_speech_fill_plan(tmp_path)==plan
            assert plan_augmentation(tmp_path,{})==expected_jobs
            assert reads==[archive]*3 and not database.exists()
        finally:
            hidden.rename(database)
    before=archive.stat()
    with archive.open('r+b') as handle:
        first=handle.read(1)
        handle.seek(0)
        handle.write(bytes([first[0]^1]))
    os.utime(archive,ns=(before.st_atime_ns,before.st_mtime_ns))
    after=archive.stat()
    assert (after.st_size,after.st_mtime_ns)==(before.st_size,before.st_mtime_ns)
    reads.clear()
    with pytest.raises(ValueError,match='archive checksum mismatch'):
        read_speech_fill_plan(tmp_path)
    assert reads==[archive]
    if is_ntfs:
        assert database.read_bytes()==saved
    reads.clear()
    with pytest.raises(ValueError,match='archive checksum mismatch'):run_batch(tmp_path,**args)
    assert reads==[archive]


def test_index_failure_preserves_raw_and_already_published_reference(tmp_path,monkeypatch):
    markers=tmp_path/'meta/episodes';markers.mkdir(parents=True)
    for eid in ('a','b'):(markers/f'{eid}.parquet').touch()
    pcm=np.full(6400,191,dtype='<i2')
    mic=voice_capture.RecordingAudioSidecar(Source(pcm.tobytes()),spool_dir=tmp_path/'.audio-pending',
                                          clock=lambda:0,background=False,indexed_session=True)
    mic.pump();mic.commit(tmp_path,'a',start_ns=0,end_ns=200_000_000)
    mic.commit(tmp_path,'b',start_ns=200_000_000,end_ns=400_000_000)
    mic.stop_capture();mic.prepare_finalization(())
    publish=voice_capture.write_json_atomic
    def inject(path,*args,**kwargs):
        if path.name=='b.micref':raise OSError('injected index publication error')
        return publish(path,*args,**kwargs)
    monkeypatch.setattr(voice_capture,'write_json_atomic',inject)
    with pytest.raises(OSError,match='publication error'):mic.finalize(())
    assert mic.path.read_bytes()==pcm.tobytes() and mic.meta_path.exists()
    assert np.array_equal(read_mic_audio(tmp_path/'audio/a.micref'),pcm[:3200].astype('f4')/32768)
    assert not (tmp_path/'audio/b.micref').exists()


from test_step12a_staging import cold_source


def test_staging_requires_the_whole_shared_audio_recording(cold_source,tmp_path):
    from legamer.dataset.staging import stage_from_archive
    root=cold_source/'long_game'
    pcm=np.arange(6400,dtype='<i2')
    mic=voice_capture.RecordingAudioSidecar(Source(pcm.tobytes()),spool_dir=root/'.audio-pending',
                                          clock=lambda:0,background=False,indexed_session=True)
    mic.pump()
    for index in (0,1):
        eid=f'ep{index}'
        (root/f'audio/{eid}.wav').unlink()
        mic.commit(root,eid,start_ns=index*200_000_000,end_ns=(index+1)*200_000_000)
    mic.stop_capture();mic.prepare_finalization(());mic.finalize(())
    target=tmp_path/'stage'
    with pytest.raises(ValueError,match='every episode in each shared microphone recording'):
        stage_from_archive(cold_source,target,games=['long_game'],seconds_per_game=.001,
                           selection='sequential',include_audio=True)
    assert not target.exists()
    (root/'goals/ep1.parquet').unlink(missing_ok=True)  # Placeholder from the staging fixture.
    stage_from_archive(cold_source,target,games=['long_game'],include_audio=True)
    assert len(list((target/'long_game/audio_sessions').glob('*.flac')))==1
    assert np.array_equal(read_mic_audio(target/'long_game/audio/ep1.micref'),pcm[3200:].astype('f4')/32768)

    import subprocess
    import sys
    from legamer.dataset.voice_goals import read_episode_goals
    transcript=tmp_path/'transcript.json'
    transcript.write_text(json.dumps([dict(start=0.01,end=0.1,text='confirm')]),encoding='utf8')
    script=Path(__file__).resolve().parents[1]/'scripts/align_voice_goals.py'
    staged=target/'long_game'
    subprocess.run([sys.executable,'-I','-B',str(script),'--dataset-root',str(staged),
                    '--episode-id','ep1','--transcript-json',str(transcript)],check=True)
    row,=read_episode_goals(staged,'ep1')
    assert row['start_ns']==210_000_000 and row['audio_relpath']=='audio/ep1.micref'
