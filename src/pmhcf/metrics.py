"""Validation-only thresholds and group-level paired uncertainty."""
import numpy as np
import pandas as pd
from sklearn.metrics import confusion_matrix, f1_score, precision_score, roc_auc_score, average_precision_score


def metrics(y, probability, threshold=.5):
    y=np.asarray(y,dtype=int); probability=np.asarray(probability,dtype=float)
    if len(y)==0 or y.shape != probability.shape or not np.isin(y,[0,1]).all():
        raise ValueError('Expected aligned nonempty binary labels and scores.')
    if not np.isfinite(probability).all() or ((probability<0)|(probability>1)).any():
        raise ValueError('Probabilities must be finite and within [0,1].')
    predicted=(probability>=threshold).astype(int)
    tn,fp,fn,tp=confusion_matrix(y,predicted,labels=[0,1]).ravel()
    sensitivity=float(tp/(tp+fn)) if tp+fn else None
    specificity=float(tn/(tn+fp)) if tn+fp else None
    both=len(np.unique(y))==2
    return {'n':len(y),'f1':float(f1_score(y,predicted,zero_division=0)),
        'precision':float(precision_score(y,predicted,zero_division=0)),
        'sensitivity':sensitivity,'specificity':specificity,
        'balanced_accuracy':(sensitivity+specificity)/2 if both else None,
        'auroc':float(roc_auc_score(y,probability)) if both else None,
        'average_precision':float(average_precision_score(y,probability)) if both else None,
        'threshold':float(threshold),'confusion':{'tn':int(tn),'fp':int(fp),'fn':int(fn),'tp':int(tp)}}


def choose_threshold(y_validation, probability):
    thresholds=sorted(np.arange(.1,.91,.05),key=lambda t:abs(t-.5))
    return float(max(thresholds,key=lambda t:f1_score(y_validation,probability>=t,zero_division=0)))


def paired_bootstrap(base_path, candidate_path, repetitions=1000, seed=42):
    if repetitions<100: raise ValueError('Use at least 100 bootstrap replicates.')
    a=pd.read_csv(base_path); b=pd.read_csv(candidate_path)
    required={'sample_id','group_id','label','prediction','dataset_fingerprint','dataset_kind','partition','grouping','model','seed'}
    if not required.issubset(a.columns) or not required.issubset(b.columns):
        raise ValueError('Prediction files do not match the evaluation schema.')
    if a.sample_id.duplicated().any() or b.sample_id.duplicated().any() or set(a.sample_id)!=set(b.sample_id):
        raise ValueError('Comparison requires exactly the same unique test samples.')
    a=a.sort_values('sample_id').reset_index(drop=True); b=b.sort_values('sample_id').reset_index(drop=True)
    for col in ('group_id','label','dataset_fingerprint','dataset_kind','partition','grouping','seed'):
        if not a[col].equals(b[col]): raise ValueError(f'Mismatched paired metadata: {col}')
    if set(a.partition) != {'test'}: raise ValueError('This command reports held-out test comparisons only.')
    groups=a.group_id.unique()
    if len(groups)<2: raise ValueError('At least two independent test groups required.')
    indices={g:np.flatnonzero(a.group_id.to_numpy()==g) for g in groups}
    y=a.label.to_numpy(); pa=a.prediction.to_numpy(); pb=b.prediction.to_numpy()
    def f1(y,p):
        tp=np.sum((y==1)&(p==1)); fp=np.sum((y==0)&(p==1)); fn=np.sum((y==1)&(p==0))
        return float(2*tp/(2*tp+fp+fn)) if 2*tp+fp+fn else 0.
    rng=np.random.default_rng(seed); diffs=[]
    for _ in range(repetitions):
        idx=np.concatenate([indices[g] for g in rng.choice(groups,len(groups),replace=True)])
        diffs.append(f1(y[idx],pb[idx])-f1(y[idx],pa[idx]))
    return {'metric':'apnea_f1','difference':f1(y,pb)-f1(y,pa),'ci95':np.quantile(diffs,[.025,.975]).tolist(),
            'n_groups':len(groups),'grouping':str(a.grouping.iloc[0]),'dataset_kind':str(a.dataset_kind.iloc[0]),'repetitions':repetitions,
            'note':'Conditional on this paired training seed; not uncertainty across training seeds. Record groups do not establish subject independence.'}
