import numpy as np
import pandas as pd
import pytest
from pmhcf.data import Corpus
from pmhcf.demo import synthetic_dataset
from pmhcf.experiment import train, evaluate, summarize
from pmhcf.io import read_json
from pmhcf.metrics import paired_bootstrap
from pmhcf.splits import make_split


@pytest.fixture
def artificial(tmp_path):
    data=tmp_path/'data'; synthetic_dataset(data,n_records=6,minutes=18)
    c=Corpus(data); split=tmp_path/'split.json'; make_split(c,split)
    return data,split


def test_end_to_end_reload_and_paired_evaluation(artificial,tmp_path):
    data,split=artificial; runs=tmp_path/'runs'
    results=train(data,split,runs,models=['baseline','pmhcf','rf'],epochs=1,batch_size=16)
    assert len(results)==3
    assert not list(runs.glob('*/test_metrics.json'))  # train must not score test
    for name in ('baseline','pmhcf','rf'):
        run=runs/f'{name}_seed42'; first=evaluate(data,run); second=evaluate(data,run)
        assert first==second
        assert first['dataset_kind']=='synthetic_demo'
        assert 0<=first['f1']<=1
    comparison=paired_bootstrap(runs/'baseline_seed42/test_predictions.csv',runs/'pmhcf_seed42/test_predictions.csv',100)
    assert comparison['n_groups']==2
    assert len(summarize(runs))==3


def test_modified_data_is_rejected(artificial):
    data,_=artificial
    with (data/'demo00.npy').open('ab') as stream: stream.write(b'corrupted')
    with pytest.raises(ValueError,match='Dataset changed'): Corpus(data)


def test_history_does_not_cross_record_boundaries(artificial):
    data,_=artificial; c=Corpus(data)
    starts=c.index.groupby('record',sort=False).head(1).index.to_numpy()
    assert not c.available[starts].any()


def test_bootstrap_rejects_unpaired_samples(tmp_path):
    frame=pd.DataFrame({'sample_id':['a:1','b:1'],'group_id':['a','b'],'label':[0,1],
                        'prediction':[0,1],'dataset_fingerprint':['d','d'],'partition':['test','test'],
                        'grouping':['record','record'],'model':['baseline','baseline'],'seed':[42,42],
                        'dataset_kind':['synthetic_demo','synthetic_demo']})
    a=tmp_path/'a.csv'; b=tmp_path/'b.csv'; frame.to_csv(a,index=False)
    frame.loc[1,'sample_id']='c:1';frame.to_csv(b,index=False)
    with pytest.raises(ValueError,match='same unique'): paired_bootstrap(a,b,100)
