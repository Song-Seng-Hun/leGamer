"""Opt-in frozen CUDA execution; native block math and event order are retained."""
import math
from types import SimpleNamespace
torch=None

def _runtime():
    # The package's torch-free module discovery must remain usable. Only the
    # explicitly selected adapter path loads native/PyTorch dependencies.
    global torch,GDN2Block,_stream_block,ActionTrajectoryDecoder,ActionStep
    if torch is None:
        import torch
        from hnets.model import GDN2Block,_stream_block
        from hnets.action_hnet import ActionTrajectoryDecoder
        from hnets.action_codec import ActionStep

def _tree(value,fn):
    if torch.is_tensor(value):return fn(value)
    if isinstance(value,dict):return {k:_tree(v,fn) for k,v in value.items()}
    if isinstance(value,tuple):return tuple(_tree(v,fn) for v in value)
    return value

def _signature(value):
    if torch.is_tensor(value):return (tuple(value.shape),value.dtype,value.device)
    if isinstance(value,dict):return tuple((k,_signature(v)) for k,v in value.items())
    if isinstance(value,tuple):return tuple(_signature(v) for v in value)
    return value

class _GraphBlock:
    def __init__(self,block,lattice,args):
        self.args=_tree(args,lambda x:x.detach().clone())
        self.graph=torch.cuda.CUDAGraph()
        stream=torch.cuda.Stream();stream.wait_stream(torch.cuda.current_stream())
        def call():
            x,state,v0,dt=self.args
            # No cached half-weight tensors outside the graph: weight copies
            # after load_state_dict must be visible on every replay.
            with torch.autocast('cuda',dtype=self.dtype,enabled=self.amp,cache_enabled=False):
                return _stream_block(block,x,state,v0,lattice,dt)
        self.amp=torch.is_autocast_enabled('cuda');self.dtype=torch.get_autocast_dtype('cuda')
        with torch.cuda.stream(stream):
            for _ in range(3):call()
        torch.cuda.current_stream().wait_stream(stream)
        with torch.cuda.graph(self.graph):self.out=call()

    def __call__(self,args):
        def copy(dst,src):
            if torch.is_tensor(src):dst.copy_(src)
            elif isinstance(src,dict):
                for k,v in src.items():copy(dst[k],v)
            elif isinstance(src,tuple):
                for a,b in zip(dst,src):copy(a,b)
        copy(self.args,args);self.graph.replay()
        # Callers may retain hidden/state across later calls and reset episodes.
        # Never expose replay-owned buffers as functional session state.
        return _tree(self.out,lambda x:x.clone())

class GraphCenter:
    """Native center orchestration with graph replay of shape-stable blocks.

    Growing attention stays native; full rolling-window KV shapes are stable.
    Graphs are inference-only and per-session; no global native monkeypatch.
    """
    def __init__(self,max_center_tokens):
        _runtime();self.max_center_tokens=max_center_tokens;self.blocks={};self.replays=0
    def __call__(self,m,x,state,byte_pos,cum_ratio):
        if not x.is_cuda or torch.is_grad_enabled() or m.training:
            raise RuntimeError('center_cuda_graph requires CUDA, eval and no_grad')
        s=state or {};valid=torch.ones(x.shape[:2],dtype=torch.bool,device=x.device)
        positions=torch.as_tensor(byte_pos,device=x.device,dtype=torch.long).reshape(1,-1)
        previous=positions[:,:1]-1 if 'last_byte_pos' not in s else positions.new_full((1,1),s['last_byte_pos'])
        dt=(positions-torch.cat([previous,positions[:,:-1]],1)).float().clamp_min(1.)
        dt_norm=torch.log1p(dt)/math.log1p(1/max(cum_ratio,1e-4))
        states=s.get('blocks');new=[];v0=None;history=[x]
        if m.ldm is not None:
            slots=m.spec.ldm_slots;M=x.new_zeros(*x.shape,slots,dtype=torch.float32)
            P=torch.eye(slots,device=x.device).view(1,1,slots,slots).expand(x.size(0),x.size(1),slots,slots).clone()
        for i,(sym,block) in enumerate(zip(m.symbols,m.blocks)):
            lattice=m.lattice[i] if m.lattice is not None else None
            h=m.ldm[i].read(x,M) if m.ldm is not None else m.attnres[i](history,valid=valid) if m.attnres is not None else history[-1]
            old=states[i] if states else None
            args=(h,old,v0,dt_norm)
            stable=isinstance(block,GDN2Block) or s.get('count',0)+x.size(1)==self.max_center_tokens
            if stable and old is not None:
                key=(i,_signature(args),torch.is_autocast_enabled('cuda'),torch.get_autocast_dtype('cuda'))
                if key not in self.blocks:
                    # New event lengths beyond the fixed cache budget execute
                    # natively; never grow a graph cache for arbitrary frame tapes.
                    if len(self.blocks)<32:self.blocks[key]=_GraphBlock(block,lattice,args)
                if key in self.blocks:
                    out,vr,bs=self.blocks[key](args);self.replays+=1
                else:out,vr,bs=_stream_block(block,h,old,v0,lattice,dt_norm)
            else:out,vr,bs=_stream_block(block,h,old,v0,lattice,dt_norm)
            if sym=='G' and v0 is None:v0=vr
            if m.ldm is not None:
                delta=out-h;x=x+delta
                if m.ldm[i].has_write:M,P=m.ldm[i].write(delta,M,P,valid=valid)
            else:history.append(out)
            new.append(bs)
        return m.out_norm(x if m.ldm is not None else history[-1]),dict(blocks=tuple(new),last_byte_pos=int(positions[0,-1]),count=s.get('count',0)+x.size(1))

class _FirstDecoder:
    def __init__(self,decoder):
        self.decoder=decoder
        # This is an execution-loop bound, not a new ActionHNetConfig: the
        # public model/profile still has its validated 4..8-step horizon.
        self.cfg=SimpleNamespace(**(vars(decoder.cfg)|{'horizon':1}))
    def __getattr__(self,name):return getattr(self.decoder,name)

def first_action(action,hidden,state):
    """Compute native decoder's first causal step only; predict commits one step."""
    _runtime()
    if state.text_ready and state.text_focus and not state.ime_preedit:
        # Native chunk validation may reject an unprepared TEXT_COMMIT in a
        # later uncommitted step. Preserve that existing public exception too.
        return action.generate_action_chunk(hidden,[state],commit_prefix=1)['chunks'][0].steps[0]
    out=ActionTrajectoryDecoder.forward(_FirstDecoder(action.decoder),hidden,action.state_encoder([state]),[state])
    if bool(out['text_selected'][0,0]):raise ValueError('TEXT_COMMIT selected without prepared payload')
    values=torch.cat([out['dx_ids'][0,0:1],out['dy_ids'][0,0:1],out['commands'][0,0],out['wheel'][0,0:1],out['valid_steps'][0,0:1].long()]).cpu().tolist()
    return ActionStep('0',0,int(values[0]),int(values[1]),tuple(values[2:65]),int(values[65]),None,'STATE' if values[66] else 'PAD')
