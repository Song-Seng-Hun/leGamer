"""UTF-8 byte chat data with assistant-response-only supervision. No torch/UI."""
from dataclasses import dataclass
from pathlib import Path
import json
import numpy as np

END_TURN='\n[END]\n'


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
    conversations=[]
    with Path(path).open(encoding='utf8') as f:
        for i,line in enumerate(f,1):
            try:
                if not line.strip():raise ValueError('blank conversation line')
                row=json.loads(line)
                if not isinstance(row,dict) or not isinstance(row.get('messages'),list):raise ValueError('messages list required')
                conversations.append(ChatConversation(row.get('id',f'line-{i}'),tuple(ChatMessage(**m) for m in row['messages'])))
            except (ValueError,TypeError) as error:raise ValueError(f'invalid dialogue JSONL line{i}: {error}') from error
    if not conversations:raise ValueError('dialogue JSONL is empty')
    return conversations


def format_chat_bytes(messages,*,max_bytes=512):
    if type(max_bytes) is not int or max_bytes<2:raise ValueError('max_bytes must be an integer>=2')
    data=bytearray();supervised=[]
    for message in messages:
        prefix=f'[{message.role.upper()}] '.encode('utf8');body=(message.content+END_TURN).encode('utf8')
        data.extend(prefix);supervised.extend([False]*len(prefix));data.extend(body);supervised.extend([message.role=='assistant']*len(body))
    # Valid UTF-8 prefix; L inputs/targets need L+1 source bytes.
    raw=bytes(data[:max_bytes+1]).decode('utf8',errors='ignore').encode('utf8');supervised=np.array(supervised[:len(raw)],dtype=bool)
    if len(raw)<2:raise ValueError('conversation has fewer than2 UTF-8 bytes')
    ids=np.frombuffer(raw,dtype=np.uint8).astype(np.int64);mask=supervised[1:].copy();targets=ids[1:].copy();targets[~mask]=-100
    if not mask.any():raise ValueError('no assistant response fits max_bytes; increase the budget or shorten context')
    return dict(input_ids=ids[:-1],target_ids=targets,assistant_mask=mask)


class DialogueDataset:
    def __init__(self,path,max_bytes=512):
        self.conversations=load_dialogue_jsonl(path);self.samples=[format_chat_bytes(c.messages,max_bytes=max_bytes) for c in self.conversations]
    def __len__(self):return len(self.samples)
    def __getitem__(self,index):return {k:v.copy() for k,v in self.samples[index].items()}
