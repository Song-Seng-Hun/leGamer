"""Offline judges only. External embeddings never enter the own-HiT policy."""
from dataclasses import dataclass,asdict
from pathlib import Path
from typing import Protocol
import gc,math,json
import numpy as np
from ..dataset.feedback import FeedbackEvent,read_episode_feedback,write_episode_feedback
from ..dataset.replay import ReplayEnv,list_episodes


@dataclass(frozen=True)
class GradeRule:
    name:str
    prompts:tuple[str,...]=()
    reference_patches:tuple=()
    threshold:float=.30
    reward:float=0.
    outcome:str|None=None
    window_ms:int=0
    cooldown_ms:int=2000
    def __post_init__(self):
        if not isinstance(self.name,str) or not self.name.strip() or len(self.name)>80 or any(ord(c)<32 for c in self.name):raise ValueError('valid rule name required')
        if not isinstance(self.prompts,tuple) or any(not isinstance(p,str) or not p.strip() or len(p)>512 for p in self.prompts):raise ValueError('bounded prompt tuple required')
        if not isinstance(self.reference_patches,tuple) or not math.isfinite(self.threshold) or not -1<=self.threshold<=1 or not math.isfinite(self.reward) or self.outcome not in (None,'win','loss','neutral'):raise ValueError('invalid grade rule')
        if any(type(n) is not int or n<0 for n in (self.window_ms,self.cooldown_ms)):raise ValueError('nonnegative grade windows required')


class ScreenEmbedder(Protocol):
    def embed_images(self,frames_chw_uint8)->np.ndarray:...
    def embed_texts(self,texts)->np.ndarray:...
    def close(self):...


class EmbeddingGemma2Embedder:
    """Cached/local weights only; construct after game/policy GPU resources release.

    Official AutoProcessor chat-template + mask-aware mean pool + FP32 L2 norm:
    https://huggingface.co/docs/transformers/main/model_doc/embedding_gemma2
    No model is loaded on module import; no policy vision dependency is changed.
    """
    def __init__(self,model_path_or_id,*,device='cpu',local_files_only=True,trust_remote_code=False):
        if not model_path_or_id or not local_files_only:raise ValueError('prestage local/cached model weights; downloads are disabled')
        import torch
        from transformers import AutoModel,AutoProcessor
        self.device=torch.device(device);self.model=None;self.processor=None
        try:
            self.processor=AutoProcessor.from_pretrained(str(model_path_or_id),local_files_only=True,trust_remote_code=trust_remote_code)
            self.model=AutoModel.from_pretrained(str(model_path_or_id),local_files_only=True,trust_remote_code=trust_remote_code,torch_dtype=torch.float16 if self.device.type=='cuda' else torch.float32).to(self.device).eval()
        except BaseException:self.close();raise
    def _embed(self,contents):
        import torch
        if self.model is None:raise RuntimeError('offline embedder is closed')
        conversations=[[{'role':'user','content':content}] for content in contents]
        inputs=self.processor.apply_chat_template(conversations,tokenize=True,return_dict=True,return_tensors='pt',padding=True).to(self.device)
        with torch.inference_mode():
            tokens=self.model(**inputs).last_hidden_state.float();mask=inputs['attention_mask'].unsqueeze(-1).float()
            pooled=(tokens*mask).sum(1)/mask.sum(1).clamp_min(1)
            return torch.nn.functional.normalize(pooled,p=2,dim=-1).cpu().numpy()
    def embed_images(self,frames_chw_uint8):
        from PIL import Image
        frames=np.asarray(frames_chw_uint8)
        if frames.dtype!=np.uint8 or frames.ndim!=4 or frames.shape[1]!=3:raise ValueError('NCHW uint8 images required')
        return self._embed([[{'type':'image','image':Image.fromarray(frame.transpose(1,2,0))}] for frame in frames])
    def embed_texts(self,texts):return self._embed([[{'type':'text','text':text}] for text in texts])
    def close(self):
        self.model=None;self.processor=None;gc.collect()
        import torch
        if torch.cuda.is_initialized():torch.cuda.empty_cache()


def _normalized(values):
    values=np.asarray(values,dtype=np.float32)
    if values.ndim!=2 or not len(values) or not np.isfinite(values).all():raise ValueError('finite batch embeddings required')
    norms=np.linalg.norm(values,axis=1,keepdims=True)
    if (norms<=1e-12).any():raise ValueError('zero embedding cannot be a judge')
    return values/norms


def grade_episode_offline(dataset_root,episode_id,rules,*,embedder=None,roi_detector=None,sample_stride=5,ffmpeg=None,write_sidecar=True):
    return _grade_episode(dataset_root, episode_id, tuple(rules), {}, embedder=embedder,
                          roi_detector=roi_detector, sample_stride=sample_stride, ffmpeg=ffmpeg,
                          write_sidecar=write_sidecar)


def _grade_episode(dataset_root,episode_id,rules,references,*,embedder=None,roi_detector=None,sample_stride=5,ffmpeg=None,write_sidecar=True):
    if not rules or len({r.name for r in rules})!=len(rules) or type(sample_stride) is not int or sample_stride<1 or (embedder is None)==(roi_detector is None):raise ValueError('unique rules, positive stride, exactly one offline backend required')
    replay=ReplayEnv(dataset_root,episode_id,ffmpeg=ffmpeg);by_name={r.name:r for r in rules}
    if roi_detector is not None:
        if not {t.name for t in roi_detector.templates}<=set(by_name):raise ValueError('ROI names require grade rules')
        roi_detector.reset()
    elif not references:
        for rule in rules:
            vectors=[]
            if rule.prompts:vectors.append(_normalized(embedder.embed_texts(rule.prompts)))
            if rule.reference_patches:vectors.append(_normalized(embedder.embed_images(np.stack(rule.reference_patches))))
            if not vectors:raise ValueError('embedding grade requires prompts or reference images')
            references[rule.name]=np.concatenate(vectors)
    events=[];last={};sampled=0
    for index,obs in enumerate(replay.observations()):
        if index%sample_stride:continue
        sampled+=1;at=int(replay.frames[index]['available_ns']);matches=[]
        if roi_detector is not None:
            match=roi_detector.update(obs.image,at)
            if match is not None:matches=[by_name[match.name]]
        else:
            vector=_normalized(embedder.embed_images(obs.image[None]))[0]
            for rule in rules:
                if vector.shape!=references[rule.name].shape[1:]:raise ValueError('image/text embedding dimensions differ')
                score=float(np.max(references[rule.name]@vector))
                if score>=rule.threshold:matches.append(rule)
        for rule in matches:
            if at-last.get(rule.name,-10**30)<rule.cooldown_ms*1_000_000:continue
            last[rule.name]=at
            summary=rule.outcome is not None and rule.window_ms==0
            events.append(FeedbackEvent(episode_id,at,'posthoc',rule.reward,event_tag='episode_summary' if summary else 'auto:'+rule.name,outcome=rule.outcome,window_ms=rule.window_ms))
    existing=read_episode_feedback(dataset_root,episode_id);combined=list(existing);known={json.dumps(r,sort_keys=True) for r in existing};added=0
    for event in events:
        row=asdict(event);row['reward']=float(row['reward']);key=json.dumps(row,sort_keys=True)
        if key not in known:combined.append(row);known.add(key);added+=1
    if write_sidecar:write_episode_feedback(dataset_root,episode_id,combined)
    return dict(episode_id=episode_id,sampled_frames=sampled,matched_events=len(events),added_events=added,positive=sum(e.reward>0 for e in events),negative=sum(e.reward<0 for e in events))


def grade_dataset_offline(dataset_root,rules,**kwargs):
    episode_ids = list_episodes(dataset_root)
    references = {}
    rules = tuple(rules) if episode_ids else ()
    rows = [_grade_episode(dataset_root, eid, rules, references, **kwargs) for eid in episode_ids]
    return dict(episodes=len(rows),events=sum(r['matched_events'] for r in rows),positive=sum(r['positive'] for r in rows),negative=sum(r['negative'] for r in rows),details=rows)
