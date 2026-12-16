"""Opt-in 16kHz mono PCM microphone sidecars. No GPU/ML/UI imports or auto capture.

AudioFrameSource.read_pcm16 must be nonblocking and return contiguous PCM16 bytes.
A CPU worker spools across slow video seals; commit crops by the capture clock.
"""
from pathlib import Path
from tempfile import TemporaryFile
from typing import Protocol
from uuid import uuid4
import os,time,threading,json,subprocess
from ..core.episode_id import validate_episode_id
from ..core.atomic_json import write_json_atomic
from ..core.audio_clock import sample_index_at, sample_timestamp_ns
from ..core.recording_profile import measure,stage
from ..dataset.episode_marker import read_episode_marker


PCM_BLOCK_BYTES=64*1024


def _read_pcm_blocks(read_frames,frames,frame_bytes,*,block_bytes,track):
    block_frames=max(1,block_bytes//frame_bytes)
    for start in range(0,frames,block_frames):
        count=min(block_frames,frames-start)
        block=read_frames(count)
        if len(block)!=count*frame_bytes:
            raise RuntimeError(f'truncated {track} spool; raw source retained')
        yield block


@stage("audio_encode")
def encode_pcm_flac(data,dest,*,sample_rate,channels,sample_width,ffmpeg,frame_count=None):
    """Atomic lossless publication: native PCM16; FFmpeg for8/24/32bit.

    Pass PCM bytes directly or an iterable of frame-aligned blocks with its
    frame_count. The PCM16 path avoids a child process for each mic/game clip. Codec errors
    fail visibly; no codec fallback or precision reduction. Other widths retain
    FFmpeg because libsndfile FLAC cannot preserve full32-bit input.
    """
    from ..dataset.video import _NO_WINDOW
    formats={1:'u8',2:'s16le',3:'s24le',4:'s32le'}
    if sample_width not in formats:raise ValueError('unsupported PCM sample width')
    if type(sample_rate) is not int or sample_rate<=0 or type(channels) is not int or channels<=0:
        raise ValueError('invalid PCM format')
    frame_bytes=channels*sample_width
    streamed=frame_count is not None
    if streamed:
        if type(frame_count) is not int or frame_count<0:raise ValueError('invalid PCM frame count')
        blocks=data
    else:
        frame_count,remainder=divmod(len(data),frame_bytes)
        if remainder:raise ValueError('invalid PCM frame alignment')
        blocks=(data,)
    temp=dest.parent/f'.{dest.stem}-{uuid4().hex}.tmp.flac'
    args=[ffmpeg,'-hide_banner','-loglevel','error','-f',formats[sample_width],'-ar',str(sample_rate),'-ac',str(channels),'-i','pipe:0',
          '-c:a','flac','-compression_level','5','-bits_per_raw_sample',str(sample_width*8),
          *(['-strict','experimental'] if sample_width==4 else []),'-f','flac',str(temp)]
    try:
        if sample_width==2:
            import soundfile as sf
            import numpy as np
            try:
                with sf.SoundFile(str(temp),'w',samplerate=sample_rate,channels=channels,format='FLAC',subtype='PCM_16',compression_level=5/8) as encoder:
                    for block in blocks:
                        pcm=np.frombuffer(block,dtype='<i2').reshape(-1,channels).astype(np.int16,copy=False)
                        encoder.write(pcm)
            except sf.LibsndfileError as error:raise RuntimeError('FLAC encoding failed: '+str(error)) from error
        else:
            process_options=dict(stdout=subprocess.DEVNULL,stderr=subprocess.PIPE,timeout=120,**_NO_WINDOW)
            if streamed:
                # Preserve the existing precise FFmpeg format and timeout. A
                # seekable scratch input avoids a feeder thread or RAM-sized pipe payload.
                with TemporaryFile(dir=dest.parent) as raw:
                    for block in blocks:
                        if len(block)%frame_bytes:raise ValueError('invalid PCM frame alignment')
                        raw.write(block)
                    raw.seek(0)
                    result=subprocess.run(args,stdin=raw,**process_options)
            else:
                result=subprocess.run(args,input=data,**process_options)
            if result.returncode:raise RuntimeError('FLAC encoding failed: '+result.stderr.decode('utf-8',errors='replace')[-600:])
        with temp.open('r+b') as out:
            header=out.read(42)
            if len(header)!=42 or header[:4]!=b'fLaC' or header[4]&127 or header[5:8]!=b'\x00\x00\x22':raise RuntimeError('FLAC encoding produced invalid STREAMINFO')
            stream=int.from_bytes(header[18:26],'big')
            actual=(stream>>44,((stream>>41)&7)+1,((stream>>36)&31)+1,stream&((1<<36)-1))
            if actual[0]!=sample_rate or actual[1]!=channels or actual[2]<sample_width*8 or actual[3]!=frame_count:
                raise RuntimeError('FLAC encoding changed PCM format or sample count')
            os.fsync(out.fileno())
        os.replace(temp,dest)
    except (OSError,subprocess.TimeoutExpired) as error:raise RuntimeError('FLAC encoding failed') from error
    finally:
        if temp.exists():temp.unlink()


class AudioFrameSource(Protocol):
    def start(self):...
    def read_pcm16(self)->bytes:...
    def stop(self):...


class RecordingAudioSidecar:
    def __init__(self,source,*,spool_dir,clock=time.monotonic_ns,background=True,ffmpeg=None,live_preview=None,defer_preview=False,defer_exports=False,indexed_session=False):
        from ..dataset.video import ffmpeg_path
        try:
            self.ffmpeg=ffmpeg_path(ffmpeg)
            import soundfile as sf
            if not sf.check_format('FLAC','PCM_16'):raise RuntimeError('native PCM16 FLAC unsupported')
        except (ImportError,OSError,RuntimeError) as error:raise OSError('microphone FLAC encoder unavailable: '+str(error)) from error
        from .audio_exports import AudioExportQueue,MAX_SEGMENT_EXPORTS
        self.audio_exports=AudioExportQueue(max_pending=0 if defer_exports else MAX_SEGMENT_EXPORTS,
                                            defer=self._defer_episode)
        self.retain_for_recovery=False;self.episodes_only=False;self.deferred_lock=threading.Lock()
        self.live_preview=live_preview
        self.preview_deferred=defer_preview and live_preview is not None
        self.source=source;self.clock=clock;self.lock=threading.Lock();self.stop_event=threading.Event();self.error=None;self.commit_failed=False;self.closed=False;self.capture_stopped=False;self.thread=None;self.frames=0
        self.session_export=None;self.episode_exports=[];self.indexed_session=indexed_session
        self.rms_db=-120.;self.peak=0.;self.last_loud_ns=time.monotonic_ns()
        self.folder=Path(spool_dir);self.folder.mkdir(parents=True,exist_ok=True);self.path=self.folder/(uuid4().hex+'.pcm');self.fp=self.path.open('x+b');self.meta_path=self.path.with_suffix('.json')
        try:
            with measure('microphone_device_start'):
                self.source.start();self.origin_ns=clock()
            temp_meta=self.meta_path.with_suffix('.json.tmp')
            try:
                with temp_meta.open('x',encoding='utf8') as out:
                    json.dump(dict(format='legamer-mic-spool-v1',origin_ns=self.origin_ns,sample_rate=16000,channels=1,sample_width=2),out);out.flush();os.fsync(out.fileno())
                os.replace(temp_meta,self.meta_path)
            finally:
                if temp_meta.exists():temp_meta.unlink()
            if not self.preview_deferred:self.start_live_preview()
            if background:self.thread=threading.Thread(target=self._run,name='legamer-mic-spool',daemon=True);self.thread.start()
        except BaseException:
            if self.live_preview is not None:self.live_preview.close()
            try:self.source.stop()
            finally:
                self.fp.close();self.path.unlink()
                if self.meta_path.exists():self.meta_path.unlink()
            raise
    def start_live_preview(self):
        self.preview_deferred=False
        if self.live_preview is not None:
            start_preview=getattr(self.live_preview,'arm_on_speech',None)
            if start_preview is None:start_preview=getattr(self.live_preview,'start_background',self.live_preview.start)
            start_preview()

    def pump(self):
        if self.error is not None:raise RuntimeError('microphone spool failed') from self.error
        data=self.source.read_pcm16()
        if not isinstance(data,bytes) or len(data)%2:raise ValueError('source must return PCM16 bytes')
        if data:
            import numpy as np
            samples=np.frombuffer(data,dtype='<i2').astype(np.float32)/32768.
            rms=float(np.sqrt(np.mean(samples*samples)));db=20*__import__('math').log10(max(rms,1e-6))
            with self.lock:
                self.fp.seek(0,2);self.fp.write(data);self.fp.flush();self.frames+=len(data)//2
                self.rms_db=db;self.peak=float(np.abs(samples).max())
                if db>-45:self.last_loud_ns=time.monotonic_ns()
            if self.live_preview is not None:self.live_preview.feed(data)
        return len(data)//2
    def meter(self):
        # Approximate UI telemetry; never wait on spool disk I/O.
        return dict(rms_db=self.rms_db,peak=self.peak,device=getattr(self.source,'device_name','마이크 (장치명 확인 불가)'),too_quiet=time.monotonic_ns()-self.last_loud_ns>3_000_000_000,error=str(self.error) if self.error else '')
    def _run(self):
        try:
            while not self.stop_event.wait(.01):self.pump()
        except Exception as error:self.error=error
        finally:
            try:
                self.source.stop()
                if self.error is None:self.pump()
            except Exception as error:self.error=error
            finally:
                if self.live_preview is not None:self.live_preview.close()
    def commit(self,dataset_root,episode_id,*,start_ns=None,end_ns=None,replay=False):
        try:
            if self.closed:raise RuntimeError('audio sidecar is closed')
            root=Path(dataset_root).resolve();eid=validate_episode_id(episode_id);marker=root/'meta/episodes'/f'{eid}.parquet'
            if not marker.is_file():raise ValueError('audio requires a committed episode')
            if start_ns is None or end_ns is None:
                meta = json.loads(read_episode_marker(marker)['meta_json'])
                start_ns, end_ns = meta['start_ns'], meta['end_ns']
            if type(start_ns) is not int or type(end_ns) is not int or not 0<=start_ns<=end_ns:raise ValueError('invalid audio crop clock')
            # Wait for at most one native 100ms capture buffer, without polling a model.
            needed = sample_index_at(end_ns, self.origin_ns, 16000)
            deadline=time.monotonic()+.25
            while self.thread and self.thread.is_alive() and self.frames<needed and self.error is None and time.monotonic()<deadline:time.sleep(.01)
            if self.error is not None:raise RuntimeError('microphone spool failed') from self.error
            first = sample_index_at(start_ns, self.origin_ns, 16000)
            folder=root/'audio';folder.mkdir(exist_ok=True);dest=folder/f'{eid}.flac';metadata=folder/f'{eid}.json'
            wav=folder/f'{eid}.wav'
            index=folder/f'{eid}.micref'
            already_exists=dest.exists() or wav.exists() or metadata.exists()
            if index.exists() or index.is_symlink():raise ValueError('indexed audio already committed')
            if folder.is_symlink() or any(path.is_symlink() for path in (dest, metadata, wav)):
                raise ValueError('linked microphone output is unsupported')
            if already_exists and not (replay and dest.is_file() and not wav.exists()
                                       and (not metadata.exists() or metadata.is_file())):
                raise ValueError('audio already committed')
            # A separate read handle cannot move the writer's seek position.
            stop=min(self.frames,needed);first=min(first,stop)
            frames=stop-first
            if not frames:raise ValueError('no microphone samples cover this episode')
            # FLAC starts at the actual cropped sample, which may be later than video.
            info=dict(format='legamer-mic-v1',codec='flac',file=dest.name,audio_start_ns=sample_timestamp_ns(first, self.origin_ns, 16000),video_start_ns=start_ns,video_end_ns=end_ns,sample_rate=16000,frames=frames,short_tail_samples=max(0,needed-stop),continuous_recording_id=self.path.stem)
            exported=dict(dataset_root=str(root),episode_id=eid,first_sample=first,stop_sample=stop)
            if getattr(self,'indexed_session',False):
                if already_exists:raise ValueError('conflicting standalone microphone clip')
                exported['clock']=info
                if exported not in self.episode_exports:self.episode_exports.append(exported)
                return index
            if already_exists:
                import soundfile as sf
                has_metadata = metadata.is_file()
                if has_metadata:
                    saved=json.loads(metadata.read_text(encoding='utf8'))
                    if any(saved.get(key)!=value for key,value in info.items()):
                        raise ValueError('existing audio metadata does not match microphone recovery')
                with self.path.open('rb') as raw, sf.SoundFile(str(dest)) as decoded:
                    if ((decoded.format,decoded.subtype,decoded.samplerate,decoded.channels,decoded.frames)
                            != ('FLAC','PCM_16',16000,1,frames)):
                        raise ValueError('existing audio PCM does not match microphone recovery')
                    raw.seek(first*2)
                    blocks=_read_pcm_blocks(lambda count:raw.read(count*2),frames,2,
                                            block_bytes=PCM_BLOCK_BYTES,track='microphone')
                    for block in blocks:
                        if bytes(decoded.buffer_read(len(block)//2,dtype='int16'))!=block:
                            raise ValueError('existing audio PCM does not match microphone recovery')
                if not has_metadata:
                    write_json_atomic(metadata, info)
                if exported not in self.episode_exports:self.episode_exports.append(exported)
                return dest
            try:
                with self.path.open('rb') as raw:
                    raw.seek(first*2)
                    blocks=_read_pcm_blocks(lambda count:raw.read(count*2),frames,2,
                                            block_bytes=PCM_BLOCK_BYTES,track='microphone')
                    encode_pcm_flac(blocks,dest,sample_rate=16000,channels=1,sample_width=2,
                                    ffmpeg=self.ffmpeg,frame_count=frames)
                write_json_atomic(metadata, info)
            except Exception:
                if dest.exists() and not metadata.exists():dest.unlink()
                if not replay:self._defer_episode(root, eid, start_ns, end_ns)
                raise
            self.episode_exports.append(exported)
            return dest
        except BaseException:
            self.commit_failed=True
            raise
    def queue_commit(self,root,episode_id,*,start_ns,end_ns):
        self.audio_exports.submit(self.commit,root,episode_id,start_ns,end_ns)

    @property
    def deferred_path(self):
        return self.path.with_suffix('.exports.jsonl')

    def _defer_episode(self,root,episode_id,start_ns,end_ns):
        record=dict(dataset_root=str(Path(root).resolve()),episode_id=validate_episode_id(episode_id),start_ns=start_ns,end_ns=end_ns)
        try:
            with self.deferred_lock,self.deferred_path.open('a',encoding='utf8') as out:
                out.write(json.dumps(record)+'\n');out.flush();os.fsync(out.fileno())
        except BaseException:
            self.commit_failed=True
            raise

    def _export_deferred_episodes(self):
        journal=self.deferred_path
        if not journal.exists():return
        temp=journal.with_suffix('.retry.tmp')
        failed=0
        try:
            with journal.open(encoding='utf8') as source,temp.open('w',encoding='utf8') as pending:
                for line in source:
                    try:
                        record = json.loads(line)
                        self.commit(record['dataset_root'], record['episode_id'],
                                    start_ns=record['start_ns'], end_ns=record['end_ns'], replay=True)
                    except Exception as error:
                        failed+=1
                        self.commit_failed=True
                        self.audio_exports.record_error('deferred microphone export: '+str(error))
                        pending.write(line)
                if failed:pending.flush();os.fsync(pending.fileno())
            if failed:os.replace(temp,journal)
            else:
                journal.unlink()
                self.audio_exports.deferred_exported()
        except Exception as error:
            self.commit_failed=True
            self.audio_exports.record_error('deferred microphone journal: '+str(error))
        finally:
            temp.unlink(missing_ok=True)

    def retain_unqueued_finalization(self):
        """The stopped source already has a recovery manifest, so release its writer."""
        self.commit_failed=True
        self.audio_exports.close(wait=False)
        self.fp.close();self.closed=True

    def prepare_finalization(self,segments,*,episodes_only=False):
        """Persist recovery clock/exports before the existing audio queue owns us."""
        if not self.capture_stopped:raise RuntimeError('stop microphone before queuing')
        self.episodes_only=episodes_only
        try:
            info=json.loads(self.meta_path.read_text(encoding='utf8'))
            info.update(finalization='episode_exports_pending' if episodes_only else 'continuous_export_pending',frames=self.frames,episode_exports=list(self.episode_exports),pending_episode_exports=self.audio_exports.descriptors())
            if segments:
                info['recovery_segments'] = [dict(episode_id=eid, start_ns=start, end_ns=end)
                                             for eid, start, end in segments]
            if self.deferred_path.exists():info['deferred_episode_exports']=self.deferred_path.name
            write_json_atomic(self.meta_path, info)
        except BaseException:
            self.retain_unqueued_finalization()
            raise
    def finalize(self,segments):
        """Background queue: publish continuous source, then close/retain raw."""
        try:
            if self.retain_for_recovery:
                self.commit_failed=True;self.audio_exports.close();result=None
            elif self.episodes_only and not self.indexed_session:
                self.audio_exports.close()
                self._export_deferred_episodes()
                result=None
            else:result=self.commit_session()
            errors=self.audio_exports.take_errors()
            if errors:raise RuntimeError(('continuous source saved; ' if result is not None else '')+'episode audio export failed: '+'; '.join(errors))
            return result
        finally:self.discard(replay_deferred=False)


    def _publish_microphone_indices(self,archive,archive_info):
        checksum=archive_info['audio_sha256']
        linked={archive.parent.parent.resolve()}
        for item in self.episode_exports:
            root=Path(item['dataset_root']);eid=validate_episode_id(item['episode_id'])
            folder=root/'audio';index=folder/f'{eid}.micref'
            if not (root/'meta/episodes'/f'{eid}.parquet').is_file():raise ValueError('microphone requires a committed episode')
            if folder.resolve()!=folder:raise ValueError('redirected microphone index folder')
            if root not in linked:
                audio_sessions=root/'audio_sessions';audio_sessions.mkdir(exist_ok=True)
                if audio_sessions.resolve()!=audio_sessions:raise ValueError('redirected microphone archive folder')
                alias=audio_sessions/archive.name
                if alias.is_symlink():raise ValueError('redirected microphone archive')
                if alias.exists():
                    if not archive.samefile(alias):raise ValueError('microphone archive already exists')
                else:
                    # Keep each game dataset self-contained without copying its shared recorder audio.
                    os.link(archive,alias)
                linked.add(root)
            row=dict(item['clock'],file=index.name,codec='flac-range',first_sample=item['first_sample'],archive_origin_ns=archive_info['audio_start_ns'],archive_sha256=checksum,
                     archive_episode_count=len(self.episode_exports))
            if index.is_symlink() or any((folder/f'{eid}.{ext}').exists() for ext in ('wav','flac','json')):
                raise ValueError('conflicting episode microphone source')
            if index.exists():
                if json.loads(index.read_bytes())!=row:raise ValueError('microphone index already differs')
            else:write_json_atomic(index,row)

    def commit_session(self):
        """Keep a continuous clock while silencing audio outside committed video."""
        if self.session_export is not None:return self.session_export
        if not self.capture_stopped:
            self.commit_failed=True;raise RuntimeError('stop microphone before publishing continuous audio')
        self.audio_exports.close()  # Background finalizer drains clips before releasing source.
        self._export_deferred_episodes()
        prior_failure=self.commit_failed;self.commit_failed=True
        if self.error is not None:raise RuntimeError('microphone spool failed; retained for recovery') from self.error
        if not self.frames or not self.episode_exports:
            self.commit_failed=prior_failure
            return None
        import hashlib
        import numpy as np
        import soundfile as sf
        folder=self.folder.parent/'audio_sessions';folder.mkdir(exist_ok=True)
        dest=folder/(self.path.stem+'.flac');meta=dest.with_suffix('.json');temp=folder/('.'+self.path.stem+'.tmp.flac');temp_meta=meta.with_suffix('.json.tmp')
        spans = sorted((item['first_sample'], item['stop_sample']) for item in self.episode_exports)
        coverage = []
        for first, stop in spans:
            if coverage and first <= coverage[-1][1]:
                coverage[-1] = (coverage[-1][0], max(stop, coverage[-1][1]))
            else:
                coverage.append((first, stop))
        published = False
        archive_ready = False
        try:
            if dest.exists() or meta.exists():raise ValueError('continuous microphone audio already exists')
            with self.path.open('rb') as raw,sf.SoundFile(str(temp),'w',samplerate=16000,channels=1,format='FLAC',subtype='PCM_16',compression_level=5/8) as out:
                expected_bytes = self.frames * 2
                size = os.fstat(raw.fileno()).st_size
                if size < expected_bytes:
                    raise RuntimeError('truncated microphone spool; raw source retained')
                if size > expected_bytes:
                    raise RuntimeError('continuous microphone sample count changed')
                pcm_hash=hashlib.sha256();count=0;cursor=0
                source_offset = 0
                block_frames = max(1, PCM_BLOCK_BYTES // 2)
                silence = memoryview(bytes(block_frames * 2))
                for start in range(0, self.frames, block_frames):
                    end = min(self.frames, start + block_frames)
                    block_bytes = (end - start) * 2
                    if cursor == len(coverage) or coverage[cursor][0] >= end:
                        masked = silence[:block_bytes]
                    else:
                        # Read at the next covered block, skipping any run of
                        # silent blocks without touching the original samples.
                        offset = start * 2
                        if source_offset != offset:
                            raw.seek(offset)
                        block = raw.read(block_bytes)
                        if len(block) != block_bytes:
                            raise RuntimeError('truncated microphone spool; raw source retained')
                        source_offset = offset + block_bytes
                        first, stop = coverage[cursor]
                        if first <= start and end <= stop:
                            masked = block
                            if stop == end:
                                cursor += 1
                        else:
                            masked = bytearray(block_bytes)
                            source = memoryview(block)
                            while cursor < len(coverage):
                                first, stop = coverage[cursor]
                                if first >= end:
                                    break
                                left = 2 * (max(first, start) - start)
                                right = 2 * (min(stop, end) - start)
                                masked[left:right] = source[left:right]
                                if stop > end:
                                    break
                                cursor += 1
                    pcm_hash.update(masked)
                    out.write(np.frombuffer(masked,dtype='<i2'))
                    count = end
                if os.fstat(raw.fileno()).st_size != expected_bytes:
                    raise RuntimeError('continuous microphone sample count changed')
            if sf.info(temp).frames!=count:raise RuntimeError('continuous microphone sample count changed')
            if self.indexed_session:
                verified=hashlib.sha256()
                with sf.SoundFile(str(temp)) as encoded:
                    while True:
                        block=encoded.buffer_read(PCM_BLOCK_BYTES//2,dtype='int16')
                        if not block:break
                        verified.update(block)
                if verified.digest()!=pcm_hash.digest():raise RuntimeError('continuous microphone PCM verification failed')
            with temp.open('r+b') as encoded:os.fsync(encoded.fileno())
            audio_hash=hashlib.sha256()
            with temp.open('rb') as encoded:
                for block in iter(lambda:encoded.read(65536),b''):audio_hash.update(block)
            info=dict(format='legamer-mic-session-v1',recording_id=self.path.stem,file=dest.name,sample_rate=16000,channels=1,frames=count,
                audio_start_ns=self.origin_ns,audio_end_ns=sample_timestamp_ns(count, self.origin_ns, 16000),
                pcm_sha256=pcm_hash.hexdigest(),audio_sha256=audio_hash.hexdigest(),
                gap_policy='silence_outside_committed_crops',episode_exports=list(self.episode_exports))
            with temp_meta.open('x',encoding='utf8') as out:json.dump(info,out);out.flush();os.fsync(out.fileno())
            os.replace(temp,dest);published=True
            os.replace(temp_meta,meta);archive_ready=True
            if self.indexed_session:self._publish_microphone_indices(dest,info)
            self.session_export=dest;self.commit_failed=prior_failure
            return dest
        except BaseException:
            self.commit_failed=True
            if published and not archive_ready:dest.unlink(missing_ok=True)
            raise
        finally:
            if temp.exists():temp.unlink()
            if temp_meta.exists():temp_meta.unlink()

    def stop_capture(self):
        """Stop physical input before slow video drain, retaining the readable spool."""
        if self.closed or self.capture_stopped:return
        self.stop_event.set()
        try:
            if self.thread:
                self.thread.join(2)
                if self.thread.is_alive():raise RuntimeError('audio source violated nonblocking read contract; spool retained')
            else:
                self.source.stop()
                if self.error is None:self.pump()
            self.capture_stopped=True
        finally:
            if self.live_preview is not None:self.live_preview.close()
    def discard(self,*,replay_deferred=True):
        if self.closed:return
        self.stop_capture();self.audio_exports.close()
        try:
            if replay_deferred and not self.retain_for_recovery and self.deferred_path.exists():
                self._export_deferred_episodes()
                if self.deferred_path.exists():self.prepare_finalization((),episodes_only=True)
        finally:
            self.fp.close();self.closed=True
        if not self.commit_failed and not self.deferred_path.exists():
            self.path.unlink(missing_ok=True);self.meta_path.unlink(missing_ok=True)
        # Shared spool directory outlives individual jobs: never race the next mkdir/open.
    close=discard

    @classmethod
    def recover_episode(cls, spool, dataset_root, episode_id):
        """Recover a committed crop from a stopped spool, with the recorder closed."""
        path = Path(spool)
        if path.suffix != '.pcm' or path.parent.name != '.audio-pending':
            raise ValueError('expected a PCM file in .audio-pending')
        info = json.loads(path.with_suffix('.json').read_text(encoding='utf8'))
        if (info.get('format'), info.get('sample_rate'), info.get('channels'), info.get('sample_width')) != (
                'legamer-mic-spool-v1', 16000, 1, 2):
            raise ValueError('unsupported microphone spool format')
        origin, frames = info.get('origin_ns'), info.get('frames')
        if (type(origin) is not int or origin < 0 or type(frames) is not int or frames <= 0
                or path.stat().st_size != 2 * frames):
            raise ValueError('microphone spool requires a complete finalization clock')
        # These existing references identify the segment and monotonic epoch;
        # a clock overlap alone is insufficient across independent recordings.
        root = Path(dataset_root).resolve()
        eid = validate_episode_id(episode_id)
        references = info.get('episode_exports', []) + info.get('pending_episode_exports', [])
        journal = path.with_suffix('.exports.jsonl')
        if journal.exists():
            with journal.open(encoding='utf8') as pending:
                references += [json.loads(line) for line in pending]
        if (not any(ref['episode_id'] == eid and Path(ref['dataset_root']).resolve() == root
                    for ref in references)
                and not (root == path.parent.parent.resolve()
                         and any(ref['episode_id'] == eid for ref in info.get('recovery_segments', [])))):
            raise ValueError('episode is not linked to this microphone spool')
        index=root/'audio'/f'{eid}.micref'
        if index.exists() or index.is_symlink():
            from ..dataset.mic_source import microphone_archive
            archive, _, _, _ = microphone_archive(index)
            if archive.stem != path.stem:
                raise ValueError('episode is indexed by a different microphone spool')
            return index
        audio = cls.__new__(cls)
        audio.path = path
        audio.origin_ns = origin
        audio.frames = frames
        audio.closed = audio.commit_failed = False
        audio.error = audio.thread = audio.ffmpeg = None
        audio.episode_exports = []
        return audio.commit(root, eid, replay=True)


class WindowsMicSource:
    """WinMM PCM input, constructed only after explicit record_audio opt-in.

    https://learn.microsoft.com/windows/win32/multimedia/managing-waveform-audio-recording
    Small standard-library fallback; no WASAPI dependency or STT model. Native
    capture is unavailable under LEGAMER_TEST_NO_OS_INPUT/offscreen test guards.
    """
    def __init__(self):
        if os.name!='nt' or os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise OSError('native microphone disabled in this environment')
        import ctypes as C
        from ctypes import wintypes as W
        class Format(C.Structure):
            _pack_=2
            _fields_=[('tag',W.WORD),('channels',W.WORD),('rate',W.DWORD),('avg',W.DWORD),('align',W.WORD),('bits',W.WORD),('extra',W.WORD)]
        class Header(C.Structure):
            _fields_=[('data',C.c_void_p),('length',W.DWORD),('recorded',W.DWORD),('user',C.c_size_t),('flags',W.DWORD),('loops',W.DWORD),('next',C.c_void_p),('reserved',C.c_size_t)]
        self.C=C;self.Header=Header;self.format=Format(1,1,16000,32000,2,16,0);self.api=C.WinDLL('winmm');self.handle=C.c_void_p();self.buffers=[];self.index=0;self.running=False;self.tail=b''
        signatures={'waveInOpen':[C.POINTER(C.c_void_p),W.UINT,C.POINTER(Format),C.c_size_t,C.c_size_t,W.DWORD], 'waveInStart':[C.c_void_p], 'waveInReset':[C.c_void_p], 'waveInClose':[C.c_void_p]}
        for name in ('waveInPrepareHeader','waveInUnprepareHeader','waveInAddBuffer'):signatures[name]=[C.c_void_p,C.POINTER(Header),W.UINT]
        for name,args in signatures.items():fn=getattr(self.api,name);fn.argtypes=args;fn.restype=W.UINT
    def _check(self,result):
        if result:raise OSError('WinMM microphone error '+str(result))
    def start(self):
        C=self.C;self._check(self.api.waveInOpen(C.byref(self.handle),0xffffffff,C.byref(self.format),0,0,0))
        try:
            from ctypes import wintypes as W
            class Caps(C.Structure):
                _fields_=[('mid',W.WORD),('pid',W.WORD),('version',W.DWORD),('name',W.WCHAR*32),('formats',W.DWORD),('channels',W.WORD),('reserved',W.WORD)]
            self.api.waveInGetID.argtypes=[C.c_void_p,C.POINTER(W.UINT)];self.api.waveInGetID.restype=W.UINT
            self.api.waveInGetDevCapsW.argtypes=[C.c_size_t,C.POINTER(Caps),W.UINT];self.api.waveInGetDevCapsW.restype=W.UINT
            device=W.UINT();caps=Caps();self._check(self.api.waveInGetID(self.handle,C.byref(device)))
            self._check(self.api.waveInGetDevCapsW(device.value,C.byref(caps),C.sizeof(caps)));self.device_name=caps.name
            for _ in range(20):
                data=C.create_string_buffer(3200);header=self.Header(C.addressof(data),3200,0,0,0,0,None,0)
                self._check(self.api.waveInPrepareHeader(self.handle,C.byref(header),C.sizeof(header)));self.buffers.append((data,header))
                self._check(self.api.waveInAddBuffer(self.handle,C.byref(header),C.sizeof(header)))
            self._check(self.api.waveInStart(self.handle));self.running=True
        except BaseException:self.stop();raise
    def read_pcm16(self):
        if not self.running:data=self.tail;self.tail=b'';return data
        if self.buffers and all(header.flags&1 for _,header in self.buffers):raise OSError('microphone buffer overrun; audio clock continuity lost')
        result=[]
        for _ in range(len(self.buffers)):
            data,header=self.buffers[self.index]
            if not header.flags&1:break
            result.append(data.raw[:header.recorded]);header.recorded=0
            self._check(self.api.waveInAddBuffer(self.handle,self.C.byref(header),self.C.sizeof(header)));self.index=(self.index+1)%len(self.buffers)
        return b''.join(result)
    def stop(self):
        if not self.handle.value:return
        self._check(self.api.waveInReset(self.handle));chunks=[]
        for i in range(len(self.buffers)):
            data,header=self.buffers[(self.index+i)%len(self.buffers)];chunks.append(data.raw[:header.recorded])
            self._check(self.api.waveInUnprepareHeader(self.handle,self.C.byref(header),self.C.sizeof(header)))
        self.tail=b''.join(chunks);self._check(self.api.waveInClose(self.handle));self.handle=self.C.c_void_p();self.running=False;self.buffers=[]


if __name__ == '__main__':
    from argparse import ArgumentParser

    parser = ArgumentParser(description='Recover one committed microphone crop with the recorder closed.')
    parser.add_argument('spool', type=Path)
    parser.add_argument('dataset_root', type=Path)
    parser.add_argument('episode_id')
    args = parser.parse_args()
    try:
        print(RecordingAudioSidecar.recover_episode(args.spool, args.dataset_root, args.episode_id))
    except (OSError, ValueError, RuntimeError) as error:
        parser.exit(1, f'{error}\n')
