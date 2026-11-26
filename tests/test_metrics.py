import pytest
from pmhcf.metrics import metrics, choose_threshold


def test_metrics_known_confusion():
    r=metrics([0,0,1,1],[.1,.8,.9,.4])
    assert r['confusion']=={'tn':1,'fp':1,'fn':1,'tp':1}
    assert r['f1']==.5 and r['sensitivity']==.5 and r['specificity']==.5


def test_single_class_auc_is_undefined():
    r=metrics([0,0],[.1,.2]); assert r['auroc'] is None and r['sensitivity'] is None


def test_invalid_scores_rejected():
    with pytest.raises(ValueError): metrics([0,1],[.5,float('nan')])


def test_threshold_uses_provided_validation_only():
    t=choose_threshold([0,0,1,1],[.1,.2,.3,.4])
    assert .2<t<=.3
