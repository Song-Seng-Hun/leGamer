"""Learned U-Net skips and explicitly approved sanity metric."""
def test_unet_uses_both_learned_skips_and_keeps_deep_gradient():
    import torch
    from legamer.adapters.hnets import LearnedHiTPrecisionBridge
    torch.set_num_threads(1);m=LearnedHiTPrecisionBridge(64).train()
    result=m.reconstruction_loss(torch.rand(1,3,64,96))
    result['loss'].backward()
    for value in (m.reconstruction_decoder.skip4.weight,m.reconstruction_decoder.skip8.weight,next(m.encoder.lv1_stage.parameters()),m.reduction.stages[0][0].weight):
        assert value.grad is not None and value.grad.isfinite().all() and value.grad.abs().sum()>0

def test_approved_sanity_keeps_raw_ce_and_exact_training_gradient():
    import torch
    from legamer.adapters.hnets import LearnedHiTPrecisionBridge
    torch.set_num_threads(1);m=LearnedHiTPrecisionBridge(64)
    details=m.forward_details(torch.rand(1,3,64,96),torch.rand(1,64),(.5,.5),torch.zeros(1,64))
    score=details[1];loc=m.localization_loss(details,[[.5,.5]],(64,96))
    assert torch.allclose(loc['loss']-loc['sanity_loss'],loc['entropy'])
    assert loc['entropy']>.8
    ce=torch.autograd.grad(loc['loss'],score,retain_graph=True)[0]
    kl=torch.autograd.grad(loc['sanity_loss'],score)[0]
    assert torch.equal(ce,kl)
