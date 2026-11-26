import importlib.util
from pathlib import Path
import numpy as np
import pandas as pd
import pytest


spec=importlib.util.spec_from_file_location('report',Path(__file__).resolve().parents[1]/'scripts/build_full_report.py')
report=importlib.util.module_from_spec(spec); spec.loader.exec_module(report)


def test_paired_seed_group_bootstrap_and_metadata_check(tmp_path):
    frame=pd.DataFrame({'sample_id':['a:0','a:1','b:0','b:1'],'group_id':['a','a','b','b'],
                        'label':[0,1,0,1],'prediction':[0,1,0,1], 'dataset_fingerprint':['d']*4,
                        'partition':['test']*4,'grouping':['inferred']*4})
    for seed in (42,43):
        for name in ('baseline','pmhcf'):
            target=tmp_path/f'{name}_seed{seed}'; target.mkdir()
            frame.assign(seed=seed,model=name).to_csv(target/'test_predictions.csv',index=False)
    equal=report.paired_uncertainty(tmp_path,'baseline','pmhcf',[42,43],100)
    assert equal['mean_f1_difference']==0
    assert equal['ci95']==[0,0]
    for seed in (42,43):
        frame.assign(seed=seed,model='baseline',prediction=0).to_csv(tmp_path/f'baseline_seed{seed}'/'test_predictions.csv',index=False)
    improved=report.paired_uncertainty(tmp_path,'baseline','pmhcf',[42,43],100)
    assert improved['mean_f1_difference']==1
    assert improved['ci95']==[1,1]
    frame.assign(seed=43,model='pmhcf',label=[1,1,0,1]).to_csv(tmp_path/'pmhcf_seed43'/'test_predictions.csv',index=False)
    with pytest.raises(ValueError,match='paired'): report.paired_uncertainty(tmp_path,'baseline','pmhcf',[42,43],100)


def test_f1_zero_denominator_is_explicit():
    assert report.f1(np.array([0,0,0]))==0
