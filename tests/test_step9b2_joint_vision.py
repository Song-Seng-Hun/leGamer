"""Detail loss and supervised readout invariants, without native input."""

def test_detail_weights_prioritize_edges_and_keep_flat_input_finite():
    import torch
    from legamer.adapters.hnets import LearnedHiTPrecisionBridge
    torch.set_num_threads(1)
    x=torch.zeros(1,3,64,96);x[:,:,20:36,40:56]=1
    weights,detail=LearnedHiTPrecisionBridge.detail_regions(x)
    assert torch.allclose(weights.mean(),torch.tensor(1.))
    assert weights[detail.bool()].mean()>weights[~detail.bool()].mean()
    assert detail.sum()>0 and detail.sum()<64*96
    flat,empty=LearnedHiTPrecisionBridge.detail_regions(torch.ones_like(x)*.2)
    assert torch.allclose(flat,torch.ones_like(flat),atol=1e-3) and not empty.any()

def test_details_share_exact_forward_and_supervised_gradients_are_finite():
    import torch
    from legamer.adapters.hnets import LearnedHiTPrecisionBridge
    torch.manual_seed(44);torch.set_num_threads(1)
    m=LearnedHiTPrecisionBridge(64).train()
    x=torch.rand(1,3,64,96);goal=torch.rand(1,64);context=torch.zeros(1,64)
    details=m.forward_details(x,goal,(.5,.5),context)
    assert torch.equal(details[0].tokens,m(x,goal,(.5,.5),context).tokens)
    objective=m.localization_loss(details,[[.7,.3]],(64,96))
    objective['loss'].backward()
    for parameter in (m.key.weight,m.appearance.weight,m.offset.weight):
        assert parameter.grad is not None and parameter.grad.isfinite().all() and parameter.grad.abs().sum()>0

def test_logit_loss_keeps_gradient_when_wrong_cell_is_extremely_sharp():
    import torch
    from legamer.adapters.hnets import LearnedHiTPrecisionBridge
    torch.set_num_threads(1);m=LearnedHiTPrecisionBridge(64)
    with torch.no_grad():details=m.forward_details(torch.zeros(1,3,32,32),torch.zeros(1,64),(.5,.5),torch.zeros(1,64))
    packet,_,coords,offsets,spacing=details
    scores=torch.zeros_like(details[1]);scores[0,0]=1000.;scores.requires_grad_()
    loss=m.localization_loss((packet,scores,coords,offsets,spacing),[[.8,.8]],(32,32))['loss']
    loss.backward();assert torch.isfinite(loss) and scores.grad.abs().sum()>0


def test_wide_training_factory_covers_reference_combinations_and_excludes_labels():
    import sys,pytest
    from pathlib import Path
    sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'scripts'))
    from train_step9b3_unet_e2e import wide_case
    for index in list(range(36))+[4095]:
        sample,target,uv=wide_case(index,split='train')
        assert sample['images'].shape==(4,3,432,768)
        assert all(0<=float(v)<=1 for v in uv)
        assert not {'target_uv','bbox','labels','target'} & sample.keys()
        import numpy as np
        extent = np.array([767,431])
        delta = (uv - sample['state'].cursor_uv) * extent
        if target.commands[0] == 3:
            assert (target.dx, target.dy) == (0., 0.)
        else:
            np.testing.assert_allclose((target.dx,target.dy),delta,atol=4e-5,rtol=0)
    with pytest.raises(ValueError,match='never opens heldout'):wide_case(0,split='dev')
