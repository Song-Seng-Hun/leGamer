"""ROI/backend contracts and real CPU collect-score-update. Never downloads models."""
from pathlib import Path
import sys,subprocess,json,types
import numpy as np
import pytest
from legamer.runtime.roi_detector import RoiBox,RoiTemplate,RoiStateDetector,extract_roi_patch,roi_similarity,save_roi_templates,load_roi_templates
from legamer.adapters.auto_grader import GradeRule,grade_episode_offline
from legamer.dataset.feedback import read_episode_feedback


def test_imports_roi_background_flat_debounce_and_pack(tmp_path):
    repo=Path(__file__).resolve().parents[1]
    code="import sys;sys.path.insert(0,sys.argv[1]);import legamer.runtime.roi_detector,legamer.adapters.auto_grader,legamer.adapters.rest;assert 'torch' not in sys.modules and 'PyQt5' not in sys.modules and 'PySide6' not in sys.modules and 'transformers' not in sys.modules"
    p=subprocess.run([sys.executable,'-I','-B','-c',code,str(repo/'src')],capture_output=True,text=True);assert p.returncode==0,p.stderr
    box=RoiBox(.25,.25,.75,.75);frame=np.zeros((3,64,64),np.uint8);frame[:,16:48,16:48]=255
    template=RoiTemplate('win',box,extract_roi_patch(frame,box),threshold=.99)
    detector=RoiStateDetector([template],min_consecutive=2)
    assert detector.update(frame,0) is None
    changed=np.full_like(frame,100);changed[:,16:48,16:48]=255
    assert detector.update(changed,1).name=='win' and detector.update(frame,2) is None
    black=np.zeros_like(frame);assert detector.update(black,3) is None and detector.update(black,4) is None
    assert detector.update(frame,5) is None and detector.update(frame,6).name=='win'
    assert roi_similarity(np.zeros((32,32)),np.zeros((32,32)))==1 and roi_similarity(np.ones((32,32)),np.zeros((32,32)))==0
    # Compare cached/NCC refactor against the original uncached formula.
    rng=np.random.default_rng(88)
    for _ in range(20):
        a=rng.random((32,32),dtype=np.float32);b=rng.random((32,32),dtype=np.float32)
        aa=a-a.mean();bb=b-b.mean();den=float(np.sqrt(np.sum(aa*aa)*np.sum(bb*bb)))
        expected=.7*float(1-np.abs(a-b).mean())+.3*(float(np.sum(aa*bb)/den)+1)/2
        assert np.isclose(roi_similarity(a,b),expected,rtol=0,atol=1e-6)
    pack=tmp_path/'roi.json';save_roi_templates(pack,[template]);loaded=load_roi_templates(pack);assert loaded[0].roi==box and np.array_equal(loaded[0].patch_gray,template.patch_gray)
    with pytest.raises(ValueError):RoiBox(1,0,.5,1)
    with pytest.raises(ValueError):detector.update(frame,0)


class StubEmbedder:
    def __init__(self):self.closed=False
    def embed_images(self,frames):return np.tile([1.,0.],(len(frames),1))
    def embed_texts(self,texts):return np.tile([1.,0.],(len(texts),1))
    def close(self):self.closed=True


def test_roi_and_stub_embedding_feedback_cooldown_originals(tmp_path):
    from test_step9f_quality_feedback import record,originals
    from legamer.dataset.replay import ReplayEnv
    root=tmp_path/'data';eid=record(root);before=originals(root);embedder=StubEmbedder()
    rules=[GradeRule('win',prompts=('victory',),threshold=.9,reward=1,outcome='win',cooldown_ms=100000)]
    report=grade_episode_offline(root,eid,rules,embedder=embedder,sample_stride=1)
    assert report['matched_events']==1 and report['positive']==1 and originals(root)==before
    assert read_episode_feedback(root,eid)[0]['event_tag']=='episode_summary'
    again=grade_episode_offline(root,eid,rules,embedder=embedder,sample_stride=1);assert again['added_events']==0 and len(read_episode_feedback(root,eid))==1
    replay=ReplayEnv(root,eid);frame=next(replay.observations()).image;box=RoiBox(.8,.8,1,1)
    detector=RoiStateDetector([RoiTemplate('bad',box,extract_roi_patch(frame,box),threshold=.99)],min_consecutive=2)
    report=grade_episode_offline(root,eid,[GradeRule('bad',reward=-2.,window_ms=4000)],roi_detector=detector,sample_stride=1)
    assert report['negative']>=1 and originals(root)==before and ReplayEnv(root,eid).validate()['frames_valid']
    assert {r['reward'] for r in read_episode_feedback(root,eid)}=={1.,-2.}


def test_dataset_grading_reuses_references_without_sharing_episode_cooldown(tmp_path):
    from legamer.adapters.auto_grader import grade_dataset_offline
    from test_step9f_quality_feedback import record

    class CountingEmbedder(StubEmbedder):
        def __init__(self):
            super().__init__()
            self.text_batches, self.image_batches = [], []

        def embed_images(self, frames):
            self.image_batches.append(len(frames))
            return super().embed_images(frames)

        def embed_texts(self, texts):
            self.text_batches.append(tuple(texts))
            return super().embed_texts(texts)

    root = tmp_path/'data'
    episodes = sorted([record(root), record(root)])
    patch = np.zeros((3, 32, 32), np.uint8)
    rules = [GradeRule('win', prompts=('victory',), reference_patches=(patch, patch),
                       threshold=.9, reward=1., outcome='win', cooldown_ms=100_000)]
    baseline = CountingEmbedder()
    expected = [grade_episode_offline(root, eid, rules, embedder=baseline, sample_stride=1)
                for eid in episodes]
    expected_feedback = [read_episode_feedback(root, eid) for eid in episodes]
    for eid in episodes:
        (root/'feedback'/f'{eid}.parquet').unlink()

    embedder = CountingEmbedder()
    result = grade_dataset_offline(root, rules, embedder=embedder, sample_stride=1)
    assert result['details'] == expected and result['events'] == 2
    assert [read_episode_feedback(root, eid) for eid in episodes] == expected_feedback
    assert baseline.text_batches == [('victory',)] * 2
    assert embedder.text_batches == [('victory',)]
    assert baseline.image_batches.count(2) == 2 and embedder.image_batches.count(2) == 1
    assert embedder.image_batches.count(1) == sum(row['sampled_frames'] for row in expected)

    again = grade_dataset_offline(root, rules, embedder=embedder, sample_stride=1)
    assert all(row['matched_events'] == 1 and row['added_events'] == 0 for row in again['details'])
    assert embedder.text_batches == [('victory',)] * 2 and embedder.image_batches.count(2) == 2


def test_embeddinggemma_loader_offline_masked_pool_contract(monkeypatch):
    import torch
    from legamer.adapters.auto_grader import EmbeddingGemma2Embedder
    calls=[]
    class Batch(dict):
        def to(self,device):return self
    class Processor:
        @classmethod
        def from_pretrained(cls,path,**kwargs):calls.append(('processor',kwargs));return cls()
        def apply_chat_template(self,conversations,**kwargs):
            calls.append(('contents',conversations));return Batch(attention_mask=torch.tensor([[1,1,0]]*len(conversations)))
    class Model(torch.nn.Module):
        @classmethod
        def from_pretrained(cls,path,**kwargs):calls.append(('model',kwargs));return cls()
        def forward(self,attention_mask):return types.SimpleNamespace(last_hidden_state=torch.tensor([[[1.,0.],[0.,1.],[99.,99.]]]*len(attention_mask)))
    monkeypatch.setitem(sys.modules,'transformers',types.SimpleNamespace(AutoProcessor=Processor,AutoModel=Model))
    with pytest.raises(ValueError):EmbeddingGemma2Embedder('not-downloaded',local_files_only=False)
    embedder=EmbeddingGemma2Embedder('local-fixture');a=embedder.embed_images(np.zeros((1,3,32,32),np.uint8));b=embedder.embed_texts(['victory'])
    assert np.allclose(a,[[2**-.5,2**-.5]]) and np.allclose(a,b)
    assert all(options['local_files_only'] and options['trust_remote_code'] is False for name,options in calls if name in ('model','processor'))
    image_contents=[data for name,data in calls if name=='contents'][0];assert image_contents[0][0]['content'][0]['type']=='image'
    embedder.close()
    with pytest.raises(RuntimeError):embedder.embed_texts(['closed'])


def test_rest_actual_three_phases_and_cli(tmp_path,monkeypatch):
    from legamer.adapters.rest import run_synthetic_demo,OfflineGradePhase
    from legamer.adapters.trainer import MixedGameTrainer
    events=[];original_call=OfflineGradePhase.__call__;original_close=OfflineGradePhase.close;original_init=MixedGameTrainer.__init__
    def score(self,root):events.append('score');return original_call(self,root)
    def close(self):events.append('grader_closed');return original_close(self)
    def update(self,*args,**kwargs):
        assert events[-1]=='grader_closed';events.append('update');original_init(self,*args,**kwargs)
        assert all(self.quality_weights[g][r.episode_id][r.tick_index]>0 for g in self.mixed.game_names for r in self.mixed.games[g])
    monkeypatch.setattr(OfflineGradePhase,'__call__',score);monkeypatch.setattr(OfflineGradePhase,'close',close);monkeypatch.setattr(MixedGameTrainer,'__init__',update)
    result=run_synthetic_demo(tmp_path/'round',train_steps=1)
    assert result['status']=='complete' and result['scored']['positive']>0 and result['scored']['negative']>0 and np.isfinite(result['mean_loss']) and result['quality_weight_min']>0
    assert Path(result['checkpoint']).is_file() and json.loads((tmp_path/'round/round_summary.json').read_text())['status']=='complete'
    import torch
    state=torch.load(result['checkpoint'],map_location='cpu',weights_only=True);assert not any(k.startswith('lm.') for k in state)
    repo=Path(__file__).resolve().parents[1]
    cli=subprocess.run([sys.executable,'-I','-B',str(repo/'scripts/rest_loop.py'),'--demo-synthetic','--round-dir',str(tmp_path/'cli-round'),'--train-steps','1'],capture_output=True,text=True,timeout=90)
    assert cli.returncode==0,cli.stderr
    assert json.loads(cli.stdout.splitlines()[-1])['status']=='complete'


def test_score_failure_closes_resources_and_records_failed_phase(tmp_path):
    import torch
    from legamer.adapters.rest import run_rest_round
    class Policy(torch.nn.Module):
        def __init__(self):super().__init__();self.weight=torch.nn.Parameter(torch.ones(1))
        def reset_memory(self,reason):pass
    class BadGrade:
        closed=False
        def __call__(self,root):raise RuntimeError('judge failed')
        def close(self):self.closed=True
    judge=BadGrade()
    with pytest.raises(RuntimeError,match='judge failed'):run_rest_round(Policy(),round_dir=tmp_path/'failure',rollout_fn=lambda p,r:{},grade_fn=judge,train_steps=1)
    assert judge.closed and json.loads((tmp_path/'failure/round_summary.json').read_text())['phase']=='score' and not (tmp_path/'failure/updated_policy.pt').exists()
