import pytest
import torch
from pmhcf.models import FusionModel, NEURAL_MODELS


def inputs():
    return dict(ecg=torch.randn(2,1,6000),current=torch.randn(2,8),delta=torch.randn(2,2,4),
                mask=torch.ones(2,2),context=torch.randn(2,2,8),context_mask=torch.ones(2,2))


@pytest.mark.parametrize('name',NEURAL_MODELS)
def test_forward_and_training_gradient(name):
    torch.set_num_threads(2)
    model=FusionModel(name); out=model(**inputs())
    assert out.shape==(2,); assert torch.isfinite(out).all()
    loss=torch.nn.functional.binary_cross_entropy_with_logits(out,torch.tensor([0.,1.]))
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())


def test_missing_history_has_no_effect_on_predictions():
    model=FusionModel('pmhcf').eval(); x=inputs(); x['mask'].zero_()
    a=model(**x); x['delta'].fill_(10000)
    torch.testing.assert_close(a,model(**x))
    h=model.hrv_encoder(x['current']); fused,weights=model.temporal_fusion(h,x['delta'],x['mask'])
    torch.testing.assert_close(weights,torch.tensor([[1.,0.,0.],[1.,0.,0.]]))
    torch.testing.assert_close(fused,h)


def test_single_scale_masks_other_scale():
    model=FusionModel('pmhcf5').eval(); x=inputs()
    a=model(**x); x['delta'][:,1]=10000
    torch.testing.assert_close(a,model(**x))


def test_capacity_control_has_same_size_but_cannot_use_history():
    control = FusionModel('baseline_capacity').eval()
    proposed = FusionModel('pmhcf_residual')
    assert sum(p.numel() for p in control.parameters()) == sum(p.numel() for p in proposed.parameters())
    x = inputs(); a = control(**x)
    x['delta'].fill_(10000); x['mask'].zero_(); x['context'].fill_(10000)
    torch.testing.assert_close(a, control(**x))


@pytest.mark.parametrize('name', ['pmhcf_residual', 'pmhcf_residual5', 'pmhcf_residual15'])
def test_residual_model_masks_unavailable_changes(name):
    model = FusionModel(name).eval(); x = inputs(); x['mask'].zero_()
    a = model(**x); x['delta'].fill_(10000)
    torch.testing.assert_close(a, model(**x))
