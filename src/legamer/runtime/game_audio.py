"""Pure process-render WASAPI track, never system mix or microphone fallback."""
from bisect import bisect_right
from operator import itemgetter
from pathlib import Path
from uuid import uuid4
import hashlib,json,os,re,struct,subprocess,sys,time,wave
from concurrent.futures import ThreadPoolExecutor
from contextvars import copy_context
from contextlib import ExitStack
from functools import partial
from itertools import islice
from tempfile import TemporaryDirectory
from .native_game_audio import FRAME_BYTES,SAMPLE_RATE,NativeGameAudio,pcm_parts
from ..capture.writer_lease import close_writer_lease,open_writer_lease
from ..dataset.video import _NO_WINDOW,ffmpeg_path
from ..dataset.staging_asset_cache import archive_stamp
from ..tools.stt_model_hash import _on_local_ntfs, file_sha256_read_session
from .voice_capture import PCM_BLOCK_BYTES, _read_pcm_blocks, encode_pcm_flac
from ..core.atomic_json import write_json_atomic
from ..core.audio_clock import sample_index_at, sample_timestamp_ns
from ..core.recording_profile import stage
from ..core.episode_id import validate_episode_id

def _float_wave_layout(raw):
    """Read the RIFF float layout without converting samples or trusting a short data chunk."""
    file_size=raw.seek(0,os.SEEK_END)
    raw.seek(0)
    header=raw.read(12)
    if len(header)!=12 or header[:4]!=b'RIFF' or header[8:]!=b'WAVE':
        raise ValueError('expected little-endian float WAV')
    end=struct.unpack_from('<I',header,4)[0]+8
    if not 12<=end<=file_size:raise ValueError('truncated float WAV')
    fmt=None
    while raw.tell()+8<=end:
        name,size=struct.unpack('<4sI',raw.read(8))
        pos=raw.tell()
        if pos+size>end:raise ValueError('truncated float WAV chunk')
        if name==b'fmt ':
            if not 16<=size<=64:raise ValueError('invalid float WAV format chunk')
            fmt=raw.read(size)
        elif name==b'data' and fmt is not None:
            tag,channels,rate,_,align,bits=struct.unpack_from('<HHIIHH',fmt)
            float_guid=bytes.fromhex('0300000000001000800000aa00389b71')
            is_float=tag==3 or (tag==0xfffe and len(fmt)>=40 and fmt[24:40]==float_guid
                                and struct.unpack_from('<HH',fmt,16)==(22,32))
            if not is_float or not channels or not rate or bits!=32 or align!=channels*4 or size%align:
                raise ValueError('expected aligned float32 WAV samples')
            return fmt,channels,rate,pos,size//align
        raw.seek(pos+size+(size&1))
    raise ValueError('float WAV has no complete audio data chunk')


def _audio_process_options(background):
    if not background or os.name!='nt':return _NO_WINDOW
    return dict(creationflags=_NO_WINDOW.get('creationflags',0) | subprocess.BELOW_NORMAL_PRIORITY_CLASS)


def _encode_float_wavpack(source,dest,*,ffmpeg,offset,frames,channels,rate,background=False):
    """Encode float samples directly from a seekable capture spool."""
    inputs = [*_float_pcm_input(source, offset, channels, rate), '-af', f'atrim=end_sample={frames}']
    _write_float_wavpack(inputs, dest, ffmpeg=ffmpeg, frames=frames, background=background)


def _float_pcm_input(source, offset, channels, rate):
    return ['-f', 'f32le', '-ar', str(rate), '-ac', str(channels),
            '-skip_initial_bytes', str(offset), '-i', str(source)]


@stage('audio_encode')
def _write_float_wavpack(inputs, dest, *, ffmpeg, frames, background=False):
    temp=dest.with_name(f'.{dest.stem}-{uuid4().hex}.tmp.wv')
    args=[ffmpeg,'-nostdin','-hide_banner','-loglevel','error',*inputs,
          '-c:a','wavpack','-frame_size','4096','-f','wv',str(temp)]
    try:
        result=subprocess.run(args,stdin=subprocess.DEVNULL,stdout=subprocess.DEVNULL,
                              stderr=subprocess.PIPE,timeout=120,**_audio_process_options(background))
        if result.returncode:
            raise RuntimeError('WavPack encoding failed: '+result.stderr.decode('utf-8',errors='replace')[-600:])
        with temp.open('r+b') as out:
            header=out.read(32)
            if len(header)!=32 or header[:4]!=b'wvpk' or struct.unpack_from('<I',header,12)[0]!=frames:
                raise RuntimeError('WavPack encoding changed the sample count')
            os.fsync(out.fileno())
        os.replace(temp,dest)
    except (OSError,subprocess.TimeoutExpired) as error:
        raise RuntimeError('WavPack encoding failed') from error
    finally:
        temp.unlink(missing_ok=True)


_MIN_LIVE_WAIT_CACHE_SPANS = 256


class ProcessGameAudio:
    def __init__(self,pid,root,clock,*,capture_factory=None,ffmpeg=None):
        if type(pid) is not int or pid<=0:raise ValueError('selected game PID required')
        self.native=capture_factory is None
        if self.native:
            if os.name!='nt' or sys.getwindowsversion().build<20348:raise OSError('process loopback requires Windows build 20348+')
            if os.environ.get('LEGAMER_TEST_NO_OS_INPUT')=='1' or os.environ.get('QT_QPA_PLATFORM') in ('offscreen','minimal'):raise OSError('native audio disabled in tests')
        self.ffmpeg=ffmpeg_path(ffmpeg)
        self.root=Path(root).resolve();self.folder=self.root/'game_audio';self.folder.mkdir(parents=True,exist_ok=True)
        self.path=self.folder/f'raw-session-{uuid4().hex}{".parts" if self.native else ".wav"}'
        self.job_path=self.path.with_suffix('.pending.json');self.pid=pid
        self.closed=False;self.finalization_started=False;self.native_status=None;self.source_error=None
        self.clock_basis='host-activation-estimate-not-device-clock'
        self.clock_owner=getattr(clock,'__self__',None)
        self.capture=(NativeGameAudio(pid,self.path) if self.native else capture_factory(pid=pid,output_path=str(self.path),mode=0))
        self._part_bytes=getattr(self.capture,'part_bytes',None)
        self._live_executor=None;self._live_future=None;self._live_after=0.;self._live_signature=None
        self._live_output_hashes = {}
        self._live_wait_cursor = None
        self._live_pcm_wait = None
        self.origin_ns=self.activation_begin_ns=clock()
        try:
            self.capture.start()
            self.activation_end_ns=clock()
        except BaseException:
            if not self.native:self.capture.stop()
            raise

    def stop_capture(self):
        """Stop the single stream. The finalizer owns the closed raw parts."""
        if self.closed:return
        if self._live_executor is not None:self._live_executor.shutdown(wait=False)
        try:
            outcome=self.capture.stop()
            if self.native:
                self.native_status=outcome
                qpc=outcome['first_qpc_100ns']
                clock=self.clock_owner
                if qpc and getattr(clock,'frequency',None)==self.capture.frequency:
                    self.origin_ns=qpc*100-clock.origin_ticks*1_000_000_000//clock.frequency
                    self.clock_basis='wasapi-first-sample-qpc'
        except OSError as error:
            if not self.native:raise
            self.source_error=str(error)
        finally:
            self.closed=True;self.capture=None

    def raw_size(self):
        if self.native:
            total=0
            for path in self.path.iterdir():
                if path.suffix in ('.pcm','.writing'):
                    try:total+=path.stat().st_size
                    except FileNotFoundError:pass  # A closed part just moved or was reclaimed.
            return total
        return self.path.stat().st_size

    def _remove_source(self):
        if self.native:
            _clean_native_parts(self.path)
            self.path.with_suffix('.live.json').unlink(missing_ok=True)
        else:self.path.unlink(missing_ok=True)

    def discard_unprepared(self):
        if not self.closed or self.finalization_started or self.job_path.exists():
            raise RuntimeError('cannot discard active or prepared game audio')
        self._remove_source()


    def queue_live_export(self,segments):
        """The capture owner hands off immutable spans; file I/O is on one worker."""
        if (not self.native or self.closed or not segments or
                (self._live_future is not None and not self._live_future.done())):
            return
        signature=(len(segments),segments[-1][0])
        now=time.monotonic()
        if now<self._live_after:return
        self._live_after=now+1.
        if self._live_future is not None:
            if self._live_future.exception() is not None:return  # Retry through the stopped-source finalizer.
            if self._live_future.result() and self._live_signature==signature:return
        self._live_signature=signature
        if self._live_executor is None:
            self._live_executor=ThreadPoolExecutor(max_workers=1,thread_name_prefix='legamer-game-live')
        context=copy_context()
        self._live_future=self._live_executor.submit(context.run,self._export_live,tuple(segments))

    @stage('game_audio_live_export')
    def _export_live(self,segments):
        lock=self.job_path.with_suffix('.lock');fd=open_writer_lease(lock)
        try:return self._export_live_locked(segments)
        finally:close_writer_lease(lock,fd)

    def _export_live_locked(self,segments):
        clock_path=self.path/'clock.txt'
        try:qpc=int(clock_path.read_bytes())
        except FileNotFoundError:return False
        if not qpc or self.clock_owner is None:return False
        origin=qpc*100-self.clock_owner.origin_ticks*1_000_000_000//self.clock_owner.frequency
        ledger=self.path.with_suffix('.live.json')
        segments = tuple(segments)
        stamp = None
        if len(segments) >= _MIN_LIVE_WAIT_CACHE_SPANS and not ledger.is_symlink():
            stamp = archive_stamp(ledger)
        key = (stamp, origin, self._part_bytes)
        cached = getattr(self, '_live_wait_cursor', None)
        self._live_wait_cursor = None
        reused = stamp is not None and cached is not None and cached[0] == key
        first_unchecked = 0
        if reused:
            _, receipt, prefix = cached
            if segments[:len(prefix)] == prefix:
                first_unchecked = len(prefix)
        else:
            receipt=_live_receipt(ledger,origin,self._part_bytes)
        head=receipt['head'];done=receipt['completed'];watermark=receipt['watermark']
        pending = getattr(self, '_live_pcm_wait', None)
        self._live_pcm_wait = None
        parts = None
        if pending is not None and pending[0] == head:
            _, total, next_closed = pending
        else:
            parts,total=pcm_parts(self.path,start_index=head,part_bytes=self._part_bytes)
        for index in range(first_unchecked, len(segments)):
            eid,start,end = segments[index]
            if eid in done:continue
            first=sample_index_at(start,origin,SAMPLE_RATE);last=sample_index_at(end,origin,SAMPLE_RATE)
            if parts is None:
                # WASAPI publishes closed parts in order by renaming .writing
                # to .pcm. A still-missing frontier can only defer the export.
                try:
                    if last > total:
                        next_closed.lstat()
                except FileNotFoundError:
                    pass
                else:
                    parts,total=pcm_parts(self.path,start_index=head,part_bytes=self._part_bytes)
            if last>total:
                if parts is not None:
                    next_closed = self.path/f'{head + len(parts):08d}.pcm'
                self._live_pcm_wait = head, total, next_closed
                # Wait on the writable part without advancing the durable receipt.
                if stamp is not None and (reused or (_on_local_ntfs(ledger) and archive_stamp(ledger) == stamp)):
                    self._live_wait_cursor = key, receipt, segments[:index]
                return False
            if first>=last:continue
            if first<watermark or first<receipt['head']*(self._part_bytes//FRAME_BYTES):
                raise ValueError('game audio spans overlap the reclaimed prefix')
            if not (self.root/'meta/episodes'/f'{validate_episode_id(eid)}.parquet').is_file():
                raise ValueError('game audio live export requires a committed video segment')
            info=dict(pid=self.pid,origin_ns=origin,activation_begin_ns=self.activation_begin_ns,
                      activation_end_ns=self.activation_end_ns,clock_basis='wasapi-first-sample-qpc')
            expected=_clip_info(info,self.path,eid,start,end,first,last-first,2,SAMPLE_RATE,4,True)
            dest=self.folder/expected['file'];meta=dest.with_suffix('.json')
            def pcm():return _part_blocks(parts,first,last)
            if not dest.exists():_encode_part_span(parts,first,last,dest,self.ffmpeg,background=True)
            stamp = archive_stamp(dest) if _on_local_ntfs(dest) else None
            checksum=_verify_existing(dest,meta,expected,pcm,self.ffmpeg,'f32le',background=True)
            if checksum is None:
                checksum=_sha256(dest)
                write_json_atomic(meta,dict(expected,encoded_sha256=checksum))
            if stamp is not None and archive_stamp(dest) != stamp:
                raise ValueError('game audio output changed during verification')
            disposable=[path for path,begin,stop in parts if stop<=last and (stop-begin)*FRAME_BYTES==self._part_bytes]
            done[eid]=checksum
            write_json_atomic(ledger,dict(receipt,head=head+len(disposable),watermark=last,completed=done))
            if stamp is not None:
                self._live_output_hashes[dest] = (stamp, checksum)
            # Recoverability is already durable. A retry can tolerate any older
            # parts left behind if unlinking is interrupted.
            for path in disposable:path.unlink(missing_ok=True)
            return False  # Yield between clips so a slow disk cannot build a work queue.
        if parts is None:
            pcm_parts(self.path,start_index=head,part_bytes=self._part_bytes)
        return True

    def prepare_finalization(self,segments):
        if not self.closed:raise RuntimeError('stop game capture before queuing')
        if self.job_path.exists():raise ValueError('game audio job already prepared')
        info=dict(format='legamer-game-audio-pending-v2' if self.native else 'legamer-game-audio-pending-v1',
                  raw_file=self.path.name,pid=self.pid,origin_ns=self.origin_ns,activation_end_ns=self.activation_end_ns,
                  segments=[dict(episode_id=eid,start_ns=start,end_ns=end) for eid,start,end in segments])
        if self.native:info.update(clock_basis=self.clock_basis,activation_begin_ns=self.activation_begin_ns,
                                   native_status=self.native_status,source_error=self.source_error,part_bytes=self._part_bytes)
        write_json_atomic(self.job_path, info)

    def finish(self,segments):
        self.stop_capture();self.finalize(tuple(segments))

    @stage('game_audio_finalize')
    def finalize(self,segments):
        """Retry the same prepared source after a partial export."""
        if not self.closed:raise RuntimeError('stop game capture before finalizing')
        if self.finalization_started:raise RuntimeError('game audio export already running')
        if self._live_executor is not None:self._live_executor.shutdown(wait=True)
        if not self.job_path.exists():
            if not self.path.exists():return 0
            self.prepare_finalization(segments)
        self.finalization_started=True
        try:
            count = resume_pending_game_audio(self.job_path, ffmpeg=self.ffmpeg,
                                              _live_output_hashes=self._live_output_hashes)
            if not self.job_path.exists():
                self._live_output_hashes.clear()
            return count
        finally:
            self.finalization_started=False


def _clean_native_parts(raw_path):
    if raw_path.exists():
        for part in raw_path.iterdir():
            if part.is_file() and not part.is_symlink() and (part.name in ('clock.txt','clock.pending') or re.fullmatch(r'[0-9]{8}\.(pcm|writing)',part.name)):
                part.unlink()
        raw_path.rmdir()



def _live_receipt(path,origin,part_bytes=None):
    if not path.exists():return dict(origin_ns=origin,part_bytes=part_bytes,head=0,watermark=0,completed={})
    row=json.loads(path.read_bytes())
    if (row['origin_ns']!=origin or type(row['part_bytes']) is not int or
            not 0<row['part_bytes']<=1024**3 or row['part_bytes']%FRAME_BYTES or
            (part_bytes is not None and row['part_bytes']!=part_bytes) or
            type(row['head']) is not int or row['head']<0 or row['head']*(row['part_bytes']//FRAME_BYTES)>row['watermark']):
        raise ValueError('invalid live game audio receipt')
    return row


def _encode_part_span(parts,first,last,dest,ffmpeg,*,background=False):
    part_index = bisect_right(parts, first, key=itemgetter(2))
    if part_index == len(parts) or first < parts[part_index][1]:
        raise StopIteration
    path, begin, part_end = parts[part_index]
    if last<=part_end:
        _encode_float_wavpack(path,dest,ffmpeg=ffmpeg,offset=(first-begin)*FRAME_BYTES,
                              frames=last-first,channels=2,rate=SAMPLE_RATE,background=background)
        return

    # Bound concurrent FFmpeg inputs for exports spanning many rotated parts.
    ranges = list(islice(_part_ranges(parts, first, last), 4))
    if len(ranges) in (2, 3):
        inputs, filters, labels = [], [], []
        for index, (source, offset, frames) in enumerate(ranges):
            inputs.extend(_float_pcm_input(source, offset, 2, SAMPLE_RATE))
            label = f'[p{index}]'
            filters.append(f'[{index}:a]atrim=end_sample={frames},asetpts=PTS-STARTPTS{label}')
            labels.append(label)
        filters.append(''.join(labels) + f'concat=n={len(ranges)}:v=0:a=1[out]')
        inputs.extend(['-filter_complex_threads', '1', '-filter_complex', ';'.join(filters), '-map', '[out]'])
        _write_float_wavpack(inputs, dest, ffmpeg=ffmpeg, frames=last-first, background=background)
        return

    with TemporaryDirectory(dir=dest.parent,prefix='.game-crop-') as tmp:
        crop=Path(tmp)/'clip.pcm'
        with crop.open('xb') as out:
            for block in _part_blocks(parts,first,last):out.write(block)
        _encode_float_wavpack(crop,dest,ffmpeg=ffmpeg,offset=0,frames=last-first,channels=2,rate=SAMPLE_RATE,background=background)


def _clip_info(info,raw_path,eid,start,end,first,count,channels,rate,width,floating):
    ext='wv' if floating else 'flac'
    result=dict(format='legamer-process-audio-v1',pid=info['pid'],source='process_render_only',
                codec='wavpack' if floating else 'flac',file=f'{eid}.{ext}',raw_session=raw_path.name,
                sample_rate=rate,channels=channels,sample_width=width,sample_count=count,
                audio_start_ns=sample_timestamp_ns(first,info['origin_ns'],rate),video_start_ns=start,video_end_ns=end,
                clock_basis=info.get('clock_basis','host-activation-estimate-not-device-clock'),
                activation_begin_ns=info.get('activation_begin_ns',info['origin_ns']),activation_end_ns=info['activation_end_ns'])
    if floating:result['sample_format']='float32'
    return result

def _part_ranges(parts, first, last):
    first_part = bisect_right(parts, first, key=itemgetter(2))
    for index in range(first_part, len(parts)):
        path, begin, end = parts[index]
        if begin>=last:break
        start=max(first,begin)
        yield path, (start-begin)*FRAME_BYTES, min(last,end)-start


def _part_blocks(parts,first,last):
    for path, offset, frames in _part_ranges(parts, first, last):
        with path.open('rb') as raw:
            raw.seek(offset)
            yield from _read_pcm_blocks(lambda n:raw.read(n*FRAME_BYTES),frames,
                                        FRAME_BYTES,block_bytes=PCM_BLOCK_BYTES,track='game audio part')


def _sha256(path):
    digest=hashlib.sha256()
    with path.open('rb') as stream:
        for chunk in iter(lambda:stream.read(PCM_BLOCK_BYTES),b''):digest.update(chunk)
    return digest.hexdigest()


_MIN_CACHED_RECOVERY_BYTES = 16 * 1024**2


def _recovery_output_sha256(path, cached):
    if path.stat().st_size < _MIN_CACHED_RECOVERY_BYTES or path.is_symlink():
        return _sha256(path)
    return cached(path, path.parent, database_name='.game-audio-hashes-v1.sqlite3')


def _verify_existing(dest,meta,expected,blocks,ffmpeg,pcm_format,*,background=False,digest_output=None):
    """Verify the published bytes or reconcile an output left before its receipt."""
    if dest.is_symlink() or meta.is_symlink():raise ValueError('invalid game audio output path')
    current=json.loads(meta.read_bytes()) if meta.exists() else None
    if current is not None and any(current.get(key)!=value for key,value in expected.items()
                                   if key in current or key in ('raw_session','video_start_ns','video_end_ns','file','pid','audio_start_ns')):
        raise ValueError('existing game audio metadata mismatch')
    if current is not None and current.get('encoded_sha256'):
        checksum = _sha256(dest) if digest_output is None else digest_output(dest)
        if current!=dict(expected,encoded_sha256=checksum):raise ValueError('existing game audio checksum mismatch')
        return checksum
    import av
    with av.open(str(dest)) as container:
        stream=container.streams.audio[0]
        if stream.rate!=expected['sample_rate'] or len(stream.layout.channels)!=expected['channels']:
            raise ValueError('existing game audio sample format mismatch')
    source_hash=hashlib.sha256()
    for block in blocks():source_hash.update(block)
    result=subprocess.run([ffmpeg,'-nostdin','-hide_banner','-loglevel','error','-i',str(dest),
                           '-c:a','pcm_'+pcm_format,'-f','hash','-hash','sha256','pipe:1'],
                          capture_output=True,timeout=120,**_audio_process_options(background))
    if result.returncode or result.stdout.strip()!=f'SHA256={source_hash.hexdigest()}'.encode('ascii'):
        raise ValueError('existing game audio PCM mismatch')


def resume_pending_game_audio(job, *, ffmpeg=None, _live_output_hashes=None):
    """Resume one stopped source. The receipt and raw files survive any failure."""
    job=Path(job).absolute()
    if job.resolve(strict=True)!=job or job.parent.name!='game_audio' or not job.name.endswith('.pending.json'):
        raise ValueError('expected canonical game_audio/*.pending.json')
    lock=job.with_suffix('.lock');fd=open_writer_lease(lock)
    try:
        with file_sha256_read_session(batch_writes=True, publish_pending=job.is_file) as cached:
            return _resume_pending(job, ffmpeg_path(ffmpeg), _live_output_hashes,
                                   partial(_recovery_output_sha256, cached=cached))
    finally:
        close_writer_lease(lock,fd)


def _resume_pending(job, ffmpeg, live_output_hashes, digest_output):
    info=json.loads(job.read_bytes())
    fmt=info['format']
    if fmt not in ('legamer-game-audio-pending-v1','legamer-game-audio-pending-v2'):
        raise ValueError('unknown game audio job format')
    native=fmt=='legamer-game-audio-pending-v2'
    stem=job.name.removesuffix('.pending.json')
    if not re.fullmatch(r'raw-session-[0-9a-f]{32}',stem):raise ValueError('invalid game audio source ID')
    raw_path=job.parent/(stem+('.parts' if native else '.wav'))
    if info['raw_file']!=raw_path.name or raw_path.is_symlink() or raw_path.resolve()!=raw_path:
        raise ValueError('game audio source mismatch')
    root=job.parent.parent;origin=info['origin_ns']
    ledger=raw_path.with_suffix('.live.json')
    live=_live_receipt(ledger,origin,info.get('part_bytes')) if native else None
    completed=info.get('exports_complete')
    if completed is not None:
        for eid,checksum in completed.items():
            eid=validate_episode_id(eid)
            meta=json.loads((job.parent/f'{eid}.json').read_bytes())
            if meta['file'] not in (f'{eid}.wv',f'{eid}.flac') or meta['raw_session']!=raw_path.name or digest_output(job.parent/meta['file'])!=checksum:
                raise ValueError('game audio checksum mismatch during cleanup')
    else:
        with ExitStack() as stack:
            if native:
                parts,total=pcm_parts(raw_path,start_index=live['head'],part_bytes=live['part_bytes'])
                status=info.get('native_status')
                if info.get('source_error') or not status or status['frames']!=total or status['discontinuities'] or (not total and info['segments']):
                    raise ValueError('game audio source is incomplete or has a WASAPI discontinuity; raw parts retained')
                channels,rate,width,floating=2,SAMPLE_RATE,4,True
            else:
                raw=stack.enter_context(raw_path.open('rb'))
                try:src=stack.enter_context(wave.open(raw,'rb'))
                except wave.Error:
                    _,channels,rate,offset,total=_float_wave_layout(raw)
                    floating,width=True,4
                else:
                    channels,rate,width,total=src.getnchannels(),src.getframerate(),src.getsampwidth(),src.getnframes()
                    floating=False
            completed={}
            for segment in info['segments']:
                eid=validate_episode_id(segment['episode_id']); start,end=segment['start_ns'],segment['end_ns']
                if not (root/'meta/episodes'/f'{eid}.parquet').is_file():raise ValueError('game audio requires committed video segment')
                first=sample_index_at(start,origin,rate);last=min(total,sample_index_at(end,origin,rate))
                if first>=last:continue
                count=last-first;frame_bytes=channels*width
                def span_blocks():
                    if native:yield from _part_blocks(parts,first,last)
                    elif floating:
                        raw.seek(offset+first*frame_bytes)
                        yield from _read_pcm_blocks(lambda n:raw.read(n*frame_bytes),count,frame_bytes,block_bytes=PCM_BLOCK_BYTES,track='game audio')
                    else:
                        src.setpos(first)
                        yield from _read_pcm_blocks(src.readframes,count,frame_bytes,block_bytes=PCM_BLOCK_BYTES,track='game audio')
                ext='wv' if floating else 'flac';dest=job.parent/f'{eid}.{ext}';meta=job.parent/f'{eid}.json'
                expected=_clip_info(info,raw_path,eid,start,end,first,count,channels,rate,width,floating)
                if native and info.get('part_bytes') is None:
                    expected['max_clock_error_ns']=info['native_status']['max_clock_error_100ns']*100
                if native and eid in live['completed']:
                    sha=live['completed'][eid]
                    if (not dest.is_file() or not meta.is_file() or dest.is_symlink() or meta.is_symlink() or
                            json.loads(meta.read_bytes())!=dict(expected,encoded_sha256=sha)):
                        raise ValueError('reclaimed game audio output or receipt changed')
                    cached = live_output_hashes.get(dest) if live_output_hashes else None
                    if cached is None or cached != (archive_stamp(dest), sha):
                        if digest_output(dest) != sha:
                            raise ValueError('reclaimed game audio output or receipt changed')
                    completed[eid]=sha
                    continue
                if native and first < live['head']*((live['part_bytes'] or 0)//FRAME_BYTES):
                    raise ValueError('unfinished episode overlaps reclaimed raw game audio')
                if dest.exists() or meta.exists():
                    if not dest.is_file():raise ValueError('published game audio is missing')
                    pcm_format='f32le' if floating else {1:'u8',2:'s16le',3:'s24le',4:'s32le'}[width]
                    verified=_verify_existing(dest,meta,expected,span_blocks,ffmpeg,pcm_format,
                                              digest_output=digest_output)
                    if verified:
                        completed[eid]=verified
                        continue
                elif any((job.parent/f'{eid}.{other}').exists() for other in ('wv','flac','wav') if other!=ext):
                    raise ValueError('game track already exists in another format')
                elif floating and native:
                    _encode_part_span(parts,first,last,dest,ffmpeg)
                elif floating:
                    _encode_float_wavpack(raw_path,dest,ffmpeg=ffmpeg,offset=offset+first*frame_bytes,frames=count,channels=channels,rate=rate)
                else:
                    encode_pcm_flac(span_blocks(),dest,sample_rate=rate,channels=channels,sample_width=width,ffmpeg=ffmpeg,frame_count=count)
                checksum=_sha256(dest)
                if not meta.exists() or json.loads(meta.read_bytes()).get('encoded_sha256')!=checksum:
                    write_json_atomic(meta,dict(expected,encoded_sha256=checksum))
                completed[eid]=checksum
        if len(completed)!=len(info['segments']):return len(completed)
        write_json_atomic(job,dict(info,exports_complete=completed))
    # All clips are committed. The receipt makes cleanup retryable even after a partial unlink.
    if native:
        _clean_native_parts(raw_path)
        ledger.unlink(missing_ok=True)
    else:raw_path.unlink(missing_ok=True)
    job.unlink()
    return len(completed)


def main():
    import argparse
    parser=argparse.ArgumentParser(description='Resume one stopped game audio capture')
    parser.add_argument('pending_job',type=Path)
    count=resume_pending_game_audio(parser.parse_args().pending_job)
    print(f'Verified or exported {count} game audio episode(s)')


if __name__=='__main__':main()
