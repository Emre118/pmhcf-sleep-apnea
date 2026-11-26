from types import SimpleNamespace
import numpy as np
import pandas as pd
import pytest
from pmhcf.splits import make_split, validate_split


def corpus():
    records = ['c05', 'c06', 'a01', 'a02', 'a03', 'a04', 'b01', 'b02', 'b03']
    return SimpleNamespace(index=pd.DataFrame({'record': np.repeat(records, 4)}),
                           labels=np.tile([0,1,0,1],len(records)),fingerprint='test-data')


def test_split_covers_all_rows_and_holds_duplicates_together(tmp_path):
    c = corpus(); s = make_split(c,tmp_path/'split.json')
    ids = validate_split(c,s)
    assert sum(len(x) for x in ids.values()) == len(c.labels)
    assert s['record_groups']['c05'] == s['record_groups']['c06']
    assert all(not set(ids[a]) & set(ids[b]) for a,b in [('train','test'),('train','validation'),('validation','test')])


def test_reject_group_leakage_even_if_records_differ(tmp_path):
    c=corpus(); s=make_split(c,tmp_path/'s.json')
    tr=s['records']['train'][0]; te=s['records']['test'][0]
    s['record_groups'][te] = s['record_groups'][tr]
    with pytest.raises(ValueError): validate_split(c,s)


def test_cannot_overwrite_locked_split(tmp_path):
    c=corpus(); path=tmp_path/'split.json'; make_split(c,path)
    with pytest.raises(ValueError): make_split(c,path)


def test_missing_subject_ids_rejected(tmp_path):
    path=tmp_path/'groups.csv'; pd.DataFrame({'record':['a01'],'group_id':['p1']}).to_csv(path,index=False)
    with pytest.raises(ValueError): make_split(corpus(),tmp_path/'s.json',path)


def test_previously_seen_groups_never_enter_new_test(tmp_path):
    c = corpus()
    s = make_split(c, tmp_path/'split.json', test_exclude_records=['c05','a01'])
    assert not {'c05','c06','a01'} & set(s['records']['test'])
    s['test_excluded_groups'].append(s['record_groups'][s['records']['test'][0]])
    with pytest.raises(ValueError, match='Previously inspected'):
        validate_split(c, s)


def test_prevalence_balancing_avoids_single_apnea_training_minute(tmp_path):
    counts=[47,39,47,0,1,0]
    c=SimpleNamespace(index=pd.DataFrame({'record':np.repeat(['a01','a02','a03','c01','c02','c03'],60)}),
                      labels=np.concatenate([np.r_[np.ones(n),np.zeros(60-n)] for n in counts]),fingerprint='balanced')
    s=make_split(c,tmp_path/'split.json')
    ids=validate_split(c,s)
    assert .1 < c.labels[ids['train']].mean() < .7
