import importlib.util
from pathlib import Path
import numpy as np

spec=importlib.util.spec_from_file_location('correction',Path(__file__).resolve().parents[1]/'scripts/personalized_correction.py')
correction=importlib.util.module_from_spec(spec); spec.loader.exec_module(correction)


def test_unavailable_history_cannot_affect_correction_features():
    rng=np.random.default_rng(1)
    f={'current':rng.normal(size=(12,8)),'delta':rng.normal(size=(12,2,4)),'mask':np.zeros((12,2))}
    first=correction.features_for(f,'pmhcf_correction')
    f['delta'][:]=10000
    np.testing.assert_array_equal(first,correction.features_for(f,'pmhcf_correction'))
    assert first.shape==correction.features_for(f,'current_correction').shape==(12,26)


def test_correction_learns_signal_and_penalty_reduces_coefficients():
    x=np.linspace(-2,2,100)[:,None]; y=(x[:,0]>0).astype(int); offset=np.zeros(100)
    small=correction.fit_correction(x,y,offset,.001)
    large=correction.fit_correction(x,y,offset,1.)
    predicted=correction.apply_correction(x,offset,small)
    assert np.mean((predicted>=.5)==y)>.98
    assert abs(small['coefficients'][0])>abs(large['coefficients'][0])
    before=small.copy(); correction.apply_correction(np.array([[1e6]]),np.zeros(1),small)
    assert small==before  # inference cannot refit training statistics


def test_single_scale_excludes_other_scale():
    f={'current':np.ones((10,8)),'delta':np.ones((10,2,4)),'mask':np.ones((10,2))}
    first=correction.features_for(f,'pmhcf_correction5'); f['delta'][:,1]=99
    np.testing.assert_array_equal(first,correction.features_for(f,'pmhcf_correction5'))
