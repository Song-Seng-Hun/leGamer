"""Short language probes and timed Japanese patches for offline Whisper."""
from bisect import bisect_left, bisect_right
from contextlib import ExitStack, closing, contextmanager
from hashlib import sha256
from itertools import accumulate
import json
import math
import re
import sqlite3
from struct import Struct

RATE=16000
LANGUAGE='ko-en-ja'
RECIPE_VERSION=2
_KANA=re.compile(r'[ぁ-ゖァ-ヺ]')


_APP_ID = 0x4C474A50
_MAX_CACHE_BYTES = 16 * 1024**2
_MAX_SCORES = 50_000
_LOOKUP_BATCH = 256
_WRITE_BATCH = 64
_SCORE = Struct('<d')


class JapaneseProbeCache:
    def __init__(self, path, detector_identity):
        self.path = path.absolute()
        recipe = ('japanese-pcm-window-v2', RATE, 1, detector_identity)
        self.identity = json.dumps(recipe, sort_keys=True).encode()
        self._reader = None
        self._read_stack = None
        self._pending = None

    @contextmanager
    def session(self):
        with ExitStack() as stack:
            self._read_stack = stack
            self._pending = {}
            try:
                yield
            finally:
                try:
                    self._write(self._pending)
                finally:
                    self._reader = self._read_stack = self._pending = None

    def _key(self, audio):
        digest = sha256(self.identity)
        digest.update(repr((audio.shape, audio.dtype.str)).encode())
        digest.update(memoryview(audio if audio.flags.c_contiguous else audio.copy()).cast('B'))
        return digest.digest()

    def _read(self, keys):
        found = {}
        if not keys or not self.path.is_file() or self.path.is_symlink():
            return found
        keys = tuple(dict.fromkeys(keys))
        try:
            with ExitStack() as temporary:
                db = self._reader
                if db is None:
                    db = temporary.enter_context(closing(sqlite3.connect(
                        self.path.as_uri()+'?mode=ro', uri=True, timeout=.1)))
                    with closing(db.execute('PRAGMA application_id')) as cursor:
                        if cursor.fetchone()[0] != _APP_ID:
                            return found
                    if self._read_stack is not None:
                        self._read_stack.enter_context(temporary.pop_all())
                        self._reader = db
                for start in range(0, len(keys), _LOOKUP_BATCH):
                    group = keys[start:start+_LOOKUP_BATCH]
                    placeholders = ','.join('?' for _ in group)
                    with closing(db.execute(
                        f'SELECT key, score, checksum FROM japanese_scores WHERE key IN ({placeholders})', group
                    )) as cursor:
                        for key, payload, checksum in cursor:
                            if type(payload) is bytes and len(payload) == _SCORE.size and sha256(key+payload).digest() == checksum:
                                value, = _SCORE.unpack(payload)
                                if 0 <= value <= 1:
                                    found[key] = value
        except (OSError, sqlite3.Error):
            pass
        return found

    def _write(self, found):
        if not found or self.path.is_symlink():
            return
        rows = [(key, _SCORE.pack(value)) for key, value in found.items() if 0 <= value <= 1][-_MAX_SCORES:]
        if not rows:
            return
        try:
            self.path.parent.mkdir(parents=True, exist_ok=True)
            with closing(sqlite3.connect(self.path, timeout=.1)) as db, db:
                page_size, = db.execute('PRAGMA page_size').fetchone()
                page_limit = _MAX_CACHE_BYTES // page_size
                if db.execute(f'PRAGMA max_page_count={page_limit}').fetchone()[0] > page_limit:
                    return
                db.execute('BEGIN IMMEDIATE')
                app, = db.execute('PRAGMA application_id').fetchone()
                if app == 0 and db.execute('SELECT 1 FROM sqlite_master LIMIT 1').fetchone() is None:
                    db.execute(f'PRAGMA application_id={_APP_ID}')
                    db.execute('CREATE TABLE japanese_scores (key BLOB UNIQUE,score BLOB NOT NULL,checksum BLOB NOT NULL)')
                elif app != _APP_ID:
                    return
                db.executemany('DELETE FROM japanese_scores WHERE key=?', ((key,) for key, _ in rows))
                db.execute('DELETE FROM japanese_scores WHERE rowid IN '
                           '(SELECT rowid FROM japanese_scores ORDER BY rowid DESC LIMIT -1 OFFSET ?)',
                           (_MAX_SCORES - len(rows),))
                db.executemany('INSERT INTO japanese_scores VALUES (?,?,?)',
                               ((key, payload, sha256(key+payload).digest()) for key, payload in rows))
        except (OSError, sqlite3.Error):
            pass  # A derived cache failure does not replace the detector result.

    def scores(self, samples, windows, detect):
        if self.path.resolve() != self.path or self.path.drive.startswith('\\'):
            return [detect(samples[at:stop]) for at, stop in windows]
        keys = [self._key(samples[at:stop]) for at, stop in windows]
        pending = self._pending
        found = {key: pending[key] for key in keys if key in pending} if pending else {}
        found.update(self._read([key for key in keys if key not in found]))
        fresh = {}
        for key, (at, stop) in zip(keys, windows, strict=True):
            if key not in found:
                found[key] = fresh[key] = detect(samples[at:stop])
        if pending is None:
            self._write(fresh)
        elif fresh:
            if len(pending) + len(fresh) > _WRITE_BATCH:
                self._write(pending)
                pending.clear()
            if len(fresh) >= _WRITE_BATCH:
                self._write(fresh)
            else:
                pending.update((key, value) for key, value in fresh.items() if 0 <= value <= 1)
                if len(pending) == _WRITE_BATCH:
                    self._write(pending)
                    pending.clear()
        return [found[key] for key in keys]


def transcribe_mixed(samples,model,decode,*,probe_cache=None):
    from faster_whisper.vad import VadOptions,get_speech_timestamps

    base=decode(samples,language=None,words=True)
    spans=get_speech_timestamps(samples,VadOptions(threshold=.38,min_speech_duration_ms=120,
        min_silence_duration_ms=180,speech_pad_ms=40))
    if not spans:return base
    # Place probe boundaries in short pauses, without cutting the audio decoded later.
    cuts=[int(spans[0]['start'])]
    last=int(spans[-1]['end'])
    for left,right in zip(spans,spans[1:]):
        point=(left['end']+right['start'])//2
        if point-cuts[-1]>=13600 and last-point>=13600:cuts.append(int(point))
    cuts.append(last)
    windows = [(at, min(at+48000, end)) for start, end in zip(cuts, cuts[1:])
               for at in range(start, end, 48000)]

    def detect(audio):
        _, _, probabilities = model.detect_language(audio=audio, language_detection_segments=1)
        return float(dict(probabilities).get('ja', 0.))

    scores = ([detect(samples[at:stop]) for at, stop in windows] if probe_cache is None
              else probe_cache.scores(samples, windows, detect))
    groups=[];run=[]
    for (at, stop), ja in zip(windows, scores, strict=True):
        if ja>=.25:run.append((at,stop,ja))
        elif run:groups.append(run);run=[]
    if run:groups.append(run)
    if not any(max(row[2] for row in group)>=.60 for group in groups):return base

    patches=[]
    for i,group in enumerate(groups):
        if max(row[2] for row in group)<.60:continue
        # A detector may select Japanese only after hearing its second phrase.
        a=max(0,group[0][0]-36000);b=min(len(samples),group[-1][1]+5120)
        if i:a=max(a,(groups[i-1][-1][1]+group[0][0])//2)
        if i+1<len(groups):b=min(b,(group[-1][1]+groups[i+1][0][0])//2)
        rows=decode(samples[a:b],language='ja',words=True)
        # Decode pre-roll for context, but only replace text supported by the
        # language probes. A forced-Japanese decode can emit kana for KO/EN.
        patches.extend(_japanese_regions(rows,a/RATE,b/RATE,
                                        group[0][0]/RATE,group[-1][1]/RATE))
    if not patches:return base

    bounds = sorted((a, b) for a, b, _ in patches)
    starts, ends = zip(*bounds)
    # A longer patch can contain later patches, so their raw end times need not be sorted.
    max_ends = list(accumulate(ends, max))
    result=[]
    for row in base:
        start, end = row['start'], row['end']
        first = bisect_right(max_ends, start)
        stop = bisect_left(starts, end, lo=first)
        touching = [(a, b) for a, b in bounds[first:stop] if a < end and b > start]
        if not touching:
            result.append(row);continue
        words=row.get('words')
        if not _valid_words(row,words):return base
        replaced=[any(a<=(word['start']+word['end'])/2<b for a,b in touching) for word in words]
        if not any(replaced):
            result.append(row);continue
        keep=[]
        for word,remove in zip(words,replaced):
            if remove:
                if keep:result.append(_fragment(row,keep));keep=[]
            else:keep.append(word)
        if keep:result.append(_fragment(row,keep))
    result.extend(row for _,_,rows in patches for row in rows)
    return sorted(result,key=lambda row:row['start'])


def _valid_words(row,words):
    return (bool(words) and ''.join(row['text'].split())==''.join(''.join(w['text'].split()) for w in words)
        and all(math.isfinite(w['start']) and math.isfinite(w['end']) and w['start']<=w['end'] for w in words))


def _fragment(row,words):
    return dict(row,start=words[0]['start'],end=words[-1]['end'],text=''.join(w['text'] for w in words).strip(),words=words)


def _japanese_regions(rows,start,end,replace_start,replace_end):
    regions=[]
    for row in rows:
        if not _KANA.search(row['text']):continue
        words=row.get('words')
        if not _valid_words(row,words):return []
        if any(not 0<=w['start']<=w['end']<=end-start+.001 for w in words):return []
        aligned=[]
        for word in words:
            at=start+word['start'];until=start+word['end']
            if replace_start<=(at+until)/2<replace_end:
                aligned.append(dict(word,start=max(replace_start,at),end=min(replace_end,until)))
        if aligned:
            fragment=_fragment(row,aligned)
            if _KANA.search(fragment['text']):
                regions.append((fragment['start'],fragment['end'],[fragment]))
    return regions
