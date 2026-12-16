"""Explicit transcript providers and CPU/remote STT to live USER instruction routing.
No microphone, network request or ML model starts on import. HTTP uploads audio only
when explicitly called with a supplied URL. No GPU STT runs in this module.
"""
from os import fstat
from pathlib import Path
from typing import Protocol
import json,math,time,base64
from urllib.parse import urlsplit
from urllib.request import Request,build_opener,HTTPRedirectHandler
from uuid import uuid4
from ..dataset.voice_goals import transcript_fragments


class TranscriptProvider(Protocol):
    def transcribe_wav(self,wav_path)->dict:...


class JsonFileTranscriptProvider:
    def __init__(self,path):self.path=Path(path)
    def transcribe_wav(self,wav_path):return json.loads(self.path.read_text(encoding='utf8'))


class _NoRedirect(HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None


def read_stt_audio(wav_path):
    path = Path(wav_path)
    kind = path.suffix.lower().lstrip('.')
    if kind not in ('wav', 'flac'):
        raise ValueError('explicit WAV or FLAC audio required')
    limit = 64 * 1024**2
    with path.open('rb') as stream:
        size = fstat(stream.fileno()).st_size
        if size > limit:
            raise ValueError('utterance audio exceeds64MiB')
        audio = stream.read(size + 1)
    if len(audio) != size:
        raise ValueError('utterance audio changed during read')
    return audio, kind


class HttpTranscriptProvider:
    """Explicit endpoint; multipart file or JSON audio_base64. No redirects/retries.

    Server must return {text:...} or Whisper segment/word JSON. It is responsible
    for its own CPU/remote execution policy. The client constructs no local model.
    """
    def __init__(self,url,*,timeout=30.,mode='multipart'):
        parsed=urlsplit(url)
        if parsed.scheme not in ('http','https') or not parsed.hostname or parsed.username or parsed.password or parsed.fragment:raise ValueError('explicit http/https STT URL required')
        if not math.isfinite(timeout) or not 0<timeout<=120 or mode not in ('multipart','json'):raise ValueError('invalid HTTP timeout/mode')
        self.url=url;self.timeout=timeout;self.mode=mode
    def transcribe_wav(self,wav_path):
        return self._transcribe_audio(*read_stt_audio(wav_path))

    def _transcribe_audio(self, audio, kind):
        if self.mode=='json':body=json.dumps({'audio_base64':base64.b64encode(audio).decode('ascii'),'format':kind}).encode();content='application/json'
        else:
            boundary=uuid4().hex;body=(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="utterance.{kind}"\r\nContent-Type: audio/{kind}\r\n\r\n'.encode()+audio+f'\r\n--{boundary}--\r\n'.encode());content='multipart/form-data; boundary='+boundary
        request=Request(self.url,data=body,headers={'Content-Type':content},method='POST')
        with build_opener(_NoRedirect).open(request,timeout=self.timeout) as response:
            payload=response.read(2*1024*1024+1)
        if len(payload)>2*1024*1024:raise ValueError('STT response exceeds2MiB')
        result=json.loads(payload)
        if not isinstance(result,(dict,list)):raise ValueError('STT JSON object/list required')
        return result


class VoiceOverrideBridge:
    def __init__(self,instruction_slot,provider,*,default_ttl_s=15.,clock=time.monotonic_ns):
        if not math.isfinite(default_ttl_s) or default_ttl_s<=0:raise ValueError('positive TTL required')
        self.slot=instruction_slot;self.provider=provider;self.ttl=default_ttl_s;self.clock=clock
    def apply_wav(self,wav_path):
        """Explicit call; provider latency is not inside the capture/UI polling loop."""
        result=self.provider.transcribe_wav(wav_path)
        text=result.get('text') if isinstance(result,dict) else None
        if text is None:text=' '.join(r[2] for r in transcript_fragments(result))
        if not isinstance(text,str):raise ValueError('STT text required')
        text=text.strip()
        if not text:return None
        if len(text)>512:raise ValueError('live utterance exceeds512characters')
        now=self.clock();self.slot.set_user(text,ttl_s=self.ttl,now_ns=now)
        return self.slot.poll(now)
