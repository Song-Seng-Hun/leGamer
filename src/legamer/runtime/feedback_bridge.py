"""Receive-only local mod feedback. Do NOT use the mod bridge on commercial or
online games with anti-cheat systems. Use hotkey tagging or post-hoc grading instead.
No game memory access, injection, or OS input synthesis.
"""
from dataclasses import fields
from pathlib import Path
import json,socket
from ..dataset.feedback import FeedbackEvent

ANTI_CHEAT_NOTICE='Do NOT use the mod bridge on commercial or online games with anti-cheat systems. For anti-cheat protected games, use live hotkey tagging or post-hoc grading instead.'


def parse_feedback_json_line(line,*,episode_id,default_ns=None,source='mod_bridge'):
    if not isinstance(line,str) or len(line.encode('utf8'))>8192:raise ValueError('feedback line exceeds8KiB')
    def pairs(items):
        result={}
        for key,value in items:
            if key in result:raise ValueError('duplicate feedback field')
            result[key]=value
        return result
    def invalid(value):raise ValueError('nonfinite JSON number')
    try:data=json.loads(line,object_pairs_hook=pairs,parse_constant=invalid)
    except RecursionError as error:raise ValueError('feedback JSON nesting exceeds parser limit') from error
    if not isinstance(data,dict) or set(data)-{f.name for f in fields(FeedbackEvent)}:raise ValueError('unknown feedback field')
    if data.get('episode_id',episode_id)!=episode_id or data.get('source',source)!=source:raise ValueError('feedback identity/source mismatch')
    data.update(episode_id=episode_id,source=source)
    data.setdefault('occurred_ns',default_ns)
    data.setdefault('reward',0.)
    return FeedbackEvent(**data)


def read_feedback_jsonl(path,*,episode_id,default_ns=None,source='mod_bridge'):
    """Passive bounded-line JSONL ingest; caller owns file position/tailing policy."""
    result=[]
    with Path(path).open(encoding='utf8') as f:
        while line:=f.readline(8193):
            if len(line.encode('utf8'))>8192:raise ValueError('feedback line exceeds8KiB')
            if line.strip():result.append(parse_feedback_json_line(line,episode_id=episode_id,default_ns=default_ns,source=source))
    return result


class LoopbackFeedbackBridge:
    """127.0.0.1-only nonblocking UDP. ANTI_CHEAT_NOTICE applies to every use.

    Call drain each capture poll. Sender timestamps use the capture clock in ns;
    omitted timestamps use receipt time. Include episode_id to reject stale packets.
    Invalid packets are counted, never interpreted as commands or model input.
    """
    def __init__(self,episode_id=None,*,host='127.0.0.1',port=17845):
        if host!='127.0.0.1':raise ValueError('bridge binds strictly127.0.0.1')
        self.episode_id=episode_id;self.rejected=0;self.closed=False
        self.socket=socket.socket(socket.AF_INET,socket.SOCK_DGRAM)
        try:self.socket.bind((host,port));self.socket.setblocking(False)
        except BaseException:self.socket.close();raise
        self.port=self.socket.getsockname()[1]
    def drain(self,*,episode_id=None,default_ns=None):
        eid=episode_id or self.episode_id;result=[]
        if self.closed:return result
        for _ in range(256):
            try:data,address=self.socket.recvfrom(8193)
            except BlockingIOError:break
            try:
                if address[0]!='127.0.0.1' or eid is None:raise ValueError('active episode required')
                result.append(parse_feedback_json_line(data.decode('utf8'),episode_id=eid,default_ns=default_ns))
            except (ValueError,UnicodeError,TypeError):self.rejected+=1
        return result
    def close(self):
        if not self.closed:self.socket.close();self.closed=True
    def __enter__(self):return self
    def __exit__(self,*exc):self.close()
