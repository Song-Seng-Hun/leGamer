"""UTF-8 byte chat data with assistant-response-only supervision. No torch/UI."""
from dataclasses import dataclass
from hashlib import sha256
from io import TextIOWrapper
from itertools import islice
from pathlib import Path
import json
import os
import re
import numpy as np

END_TURN='\n[END]\n'
_CHAT_CACHE_MIN_BYTES = 256 * 1024
_CHAT_HASH_MIN_BYTES = 16 * 1024**2
_SURROGATE = re.compile(r'[\ud800-\udfff]')


@dataclass(frozen=True)
class ChatMessage:
    role:str
    content:str
    def __post_init__(self):
        if self.role not in ('system','user','assistant') or not isinstance(self.content,str) or not self.content.strip():raise ValueError('valid chat role and nonempty content required')


@dataclass(frozen=True)
class ChatConversation:
    conversation_id:str
    messages:tuple[ChatMessage,...]
    def __post_init__(self):
        if not isinstance(self.conversation_id,str) or not self.conversation_id or len(self.conversation_id)>128 or not isinstance(self.messages,tuple) or not self.messages or not all(isinstance(m,ChatMessage) for m in self.messages):raise ValueError('named nonempty chat conversation required')


def load_dialogue_jsonl(path):
    return list(_iter_dialogue_jsonl(path))


def _iter_dialogue_jsonl(path):
    with Path(path).open(encoding='utf8') as source:
        yield from _iter_dialogue_lines(source)


def _iter_dialogue_lines(source):
    i = 0
    for i,line in enumerate(source,1):
        try:
            if not line.strip():raise ValueError('blank conversation line')
            row=json.loads(line)
            if not isinstance(row,dict) or not isinstance(row.get('messages'),list):raise ValueError('messages list required')
            conversation = ChatConversation(row.get('id',f'line-{i}'),tuple(ChatMessage(**m) for m in row['messages']))
        except (ValueError,TypeError) as error:raise ValueError(f'invalid dialogue JSONL line{i}: {error}') from error
        yield conversation
    if i == 0:raise ValueError('dialogue JSONL is empty')


def format_chat_bytes(messages,*,max_bytes=512):
    return _chat_arrays(*_encode_chat(messages, max_bytes))


def _encode_chat(messages, max_bytes):
    if type(max_bytes) is not int or max_bytes<2:raise ValueError('max_bytes must be an integer>=2')
    limit = max_bytes + 1
    data=bytearray();supervised=[]
    for message in messages:
        prefix = f'[{message.role.upper()}] '.encode('utf8')[:limit - len(data)]
        remaining = limit - len(data) - len(prefix)
        content = message.content
        if len(content) > remaining:
            # The discarded text still needs strict UTF-8 validation.
            if _SURROGATE.search(content):
                (content + END_TURN).encode('utf8')
            body = content[:remaining].encode('utf8')[:remaining]
        else:
            body = (content + END_TURN).encode('utf8')[:remaining]
        data.extend(prefix);supervised.extend([False]*len(prefix));data.extend(body);supervised.extend([message.role=='assistant']*len(body))
    # L inputs/targets need L+1 source bytes. Discard any partial final character.
    raw=data.decode('utf8',errors='ignore').encode('utf8');supervised=np.array(supervised[:len(raw)],dtype=bool)
    if len(raw)<2:raise ValueError('conversation has fewer than2 UTF-8 bytes')
    mask = supervised[1:]
    if not mask.any():raise ValueError('no assistant response fits max_bytes; increase the budget or shorten context')
    return raw, mask


def _chat_arrays(raw, mask):
    ids = np.frombuffer(raw, dtype=np.uint8)
    targets = ids[1:].astype(np.int64)
    targets[~mask] = -100
    return dict(input_ids=ids[:-1].astype(np.int64), target_ids=targets, assistant_mask=mask)


def _packed_samples(conversations, max_bytes):
    for conversation in conversations:
        raw, mask = _encode_chat(conversation.messages, max_bytes)
        yield raw, np.packbits(mask).tobytes()


def _cached_chat_samples(path, max_bytes):
    try:
        import pyarrow as pa
    except ImportError:
        return None  # Keep the standalone NumPy dialogue loader usable.
    from .aligned_label_cache import load_or_compile

    with path.open('rb') as source:
        def source_state(stat):
            return stat.st_dev, stat.st_ino, stat.st_size, stat.st_mtime_ns, stat.st_ctime_ns

        original = os.fstat(source.fileno())
        initial_state = source_state(original)
        stamp = None
        profile = os.environ.get('LOCALAPPDATA') if os.name == 'nt' and original.st_size >= _CHAT_HASH_MIN_BYTES else None
        if profile:
            from ..tools.stt_model_hash import _on_local_ntfs, cached_file_sha256
            from .staging_asset_cache import archive_stamp

            if _on_local_ntfs(path.resolve(strict=True)):
                stamp = archive_stamp(path)

        def check_source():
            if (source_state(os.fstat(source.fileno())) != initial_state
                    or (stamp is not None and (archive_stamp(path) != stamp
                                               or source_state(path.stat()) != initial_state))):
                raise ValueError('dialogue JSONL changed during loading')

        if stamp is not None:
            check_source()
            folder = Path(profile).absolute() / 'legamer'
            content_hash = cached_file_sha256(path, folder, database_name='dialogue-source-hashes-v1.sqlite3')
        else:
            content = sha256()
            for chunk in iter(lambda: source.read(1024 * 1024), b''):
                content.update(chunk)
            content_hash = content.hexdigest()
        check_source()
        key = sha256(b'dialogue-samples-v2')
        key.update(sha256(Path(__file__).read_bytes()).digest())
        key.update(f'{max_bytes}:{content_hash}'.encode())

        schema = pa.schema([('tokens', pa.large_binary()), ('masks', pa.large_binary())])

        def compile_table():
            source.seek(0)
            text = TextIOWrapper(source, encoding='utf8')
            batches = []
            try:
                samples = _packed_samples(_iter_dialogue_lines(text), max_bytes)
                while batch := list(islice(samples, 4096)):
                    tokens, masks = zip(*batch)
                    batches.append(pa.record_batch([pa.array(tokens, type=pa.large_binary()),
                                                    pa.array(masks, type=pa.large_binary())], schema=schema))
            finally:
                text.detach()
            check_source()
            return pa.Table.from_batches(batches, schema=schema)

        # Keep one replaceable cache per source; a different budget invalidates it.
        entry = sha256(os.fsencode(path.name)).hexdigest()
        table = load_or_compile(path.parent / '.dialogue-cache', entry, key.digest(), compile_table)
        check_source()
        return list(zip(table['tokens'].to_pylist(), table['masks'].to_pylist(), strict=True))


class DialogueDataset:
    def __init__(self,path,max_bytes=512):
        path = Path(path)
        samples = None
        if type(max_bytes) is int and max_bytes >= 2 and path.stat().st_size >= _CHAT_CACHE_MIN_BYTES:
            samples = _cached_chat_samples(path, max_bytes)
        self._samples = (list(_packed_samples(_iter_dialogue_jsonl(path), max_bytes))
                         if samples is None else samples)

    def __len__(self):
        return len(self._samples)

    def __getitem__(self,index):
        raw, packed = self._samples[index]
        mask = np.unpackbits(np.frombuffer(packed, dtype=np.uint8), count=len(raw)-1).view(np.bool_)
        return _chat_arrays(raw, mask)
