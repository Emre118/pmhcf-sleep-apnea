import numpy as np
import pytest
from pmhcf.features import past_context, FeatureScaler, hrv_from_peaks


def test_future_and_current_never_enter_reference():
    h = np.arange(30 * 4).reshape(30, 4).astype(float)
    a = past_context(h, np.arange(30))
    h[10:] = 90000
    b = past_context(h, np.arange(30))
    np.testing.assert_allclose(a[0][:11], b[0][:11], equal_nan=True)
    assert a[0][10, 0, 0] == np.median(np.arange(5, 10) * 4)


def test_gaps_are_minutes_not_row_counts():
    h = np.ones((6, 4))
    _, _, mask = past_context(h, [0, 1, 2, 3, 4, 50])
    assert not mask[-1].any()
    assert not mask[0].any()


def test_missing_history_is_masked_and_finite():
    h = np.ones((20, 4)); h[5:10] = np.nan
    med, mad, avail = past_context(h, np.arange(20))
    scaler = FeatureScaler.fit(h[:5])
    x = scaler.transform(h, med, mad, avail)
    assert not x['mask'][5:10].any()
    assert all(np.isfinite(a).all() for a in x.values())
    assert not x['delta'][0].any()


def test_scaler_does_not_refit_on_test():
    scaler = FeatureScaler.fit(np.ones((4,4)))
    before = scaler.to_dict()
    h = np.full((20,4),10000.)
    scaler.transform(h, *past_context(h, np.arange(20)))
    assert scaler.to_dict() == before


def test_rr_features_known_regular_beats():
    h, ratio = hrv_from_peaks(np.arange(0, 6000, 100),100)
    np.testing.assert_allclose(h,[1000,0,0,0])
    assert ratio == 1
    assert np.isnan(hrv_from_peaks([1,3],100)[0]).all()


def test_no_differences_across_rejected_intervals():
    rr = np.tile([800.,1000.],20); rr[20] = 10000.
    peaks = np.r_[0, np.cumsum(rr)]
    h, _ = hrv_from_peaks(peaks,1000)
    assert h[2] == pytest.approx(200.)


def test_reject_unsorted_minutes():
    with pytest.raises(ValueError): past_context(np.ones((3,4)),[1,1,2])
