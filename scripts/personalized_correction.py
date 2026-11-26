"""Frozen CNN-HRV plus regularized personal-change logit corrections.

See docs/CORRECTION_AMENDMENT.md. No test prediction during --stage train.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import numpy as np
from scipy.optimize import minimize
from scipy.special import expit
import torch
from threadpoolctl import threadpool_limits
from pmhcf.data import Corpus
from pmhcf.experiment import loader, predict_neural, seed_everything, summarize
from pmhcf.features import FeatureScaler
from pmhcf.io import digest_file, read_json, write_json
from pmhcf.metrics import choose_threshold, metrics
from pmhcf.models import FusionModel
from pmhcf.splits import load_split

ROOT=Path('runs/full_v1')
DATA=Path('data/processed_full_v1')
SEEDS=(42,43,44,45,46)
NAMES=('pmhcf_correction','current_correction','bias_correction','pmhcf_correction5','pmhcf_correction15')
PENALTIES=(0.001,0.01,0.1,1.0)


def features_for(features,name):
    current=features['current'].astype(float)
    if name=='bias_correction': return np.empty((len(current),0))
    if name=='current_correction':
        h=current[:,:4]
        interactions=np.column_stack([h[:,i]*h[:,j] for i in range(4) for j in range(i+1,4)])
        return np.column_stack([current,np.abs(h),h*h,interactions,h**3])
    mask=features['mask'].copy()
    if name=='pmhcf_correction5': mask[:,1]=0
    if name=='pmhcf_correction15': mask[:,0]=0
    delta=(features['delta']*mask[:,:,None]).reshape(len(current),-1)
    return np.column_stack([current,delta,np.abs(delta),mask])


def fit_correction(x,y,offset,penalty):
    mean=x.mean(0); scale=np.maximum(x.std(0),1e-6)
    z=np.column_stack([np.clip((x-mean)/scale,-8,8),np.ones(len(x))])
    weights=np.where(y==1,(y==0).sum()/(y==1).sum(),1.0); weights=weights/weights.sum()
    def objective(beta):
        logits=offset+z@beta; penalized=beta.copy(); penalized[-1]=0
        loss=np.sum(weights*(np.logaddexp(0,logits)-y*logits))+.5*penalty*np.dot(penalized,penalized)
        gradient=z.T@(weights*(expit(logits)-y))+penalty*penalized
        return float(loss),gradient
    result=minimize(objective,np.zeros(z.shape[1]),jac=True,method='L-BFGS-B',options={'maxiter':500,'ftol':1e-10,'gtol':1e-7})
    if not result.success: raise RuntimeError(f'Correction failed to converge: {result.message}')
    return {'mean':mean.tolist(),'scale':scale.tolist(),'coefficients':result.x.tolist(),
            'penalty':penalty,'iterations':int(result.nit),'objective':float(result.fun)}


def apply_correction(x,offset,fit):
    z=np.column_stack([np.clip((x-np.asarray(fit['mean']))/np.asarray(fit['scale']),-8,8),np.ones(len(x))])
    return expit(offset+z@np.asarray(fit['coefficients']))


def baseline_path(seed):
    selected=ROOT/'selected'/f'baseline_seed{seed}'
    if (selected/'run.json').exists(): return selected
    rate=read_json(ROOT/'selection.json')['by_model']['baseline']['learning_rate']
    return ROOT/'development'/f'lr_{rate:g}'/f'baseline_seed{seed}'


def get_base(corpus,partitions,seed,partition,features):
    if partition=='test' and not (ROOT/'correction_lock.json').exists():
        raise ValueError('Test predictions require frozen corrections.')
    run=baseline_path(seed); meta=read_json(run/'run.json')
    cache=ROOT/'correction_cache'/f'{partition}_seed{seed}.npz'
    signature=digest_file(run/'model.pt')+digest_file(run/'run.json')+corpus.fingerprint
    if cache.exists():
        packed=np.load(cache,allow_pickle=False)
        if str(packed['signature'])!=signature: raise ValueError('Stale baseline cache.')
        return packed['logit']
    seed_everything(seed); model=FusionModel('baseline')
    model.load_state_dict(torch.load(run/'model.pt',map_location='cpu',weights_only=True))
    p=predict_neural(model,loader(corpus,features,partitions[partition],64),'cpu')
    p=np.clip(p.astype(float),1e-6,1-1e-6); logits=np.log(p)-np.log1p(-p)
    cache.parent.mkdir(parents=True,exist_ok=True)
    np.savez_compressed(cache,logit=logits,signature=signature)
    return logits


def setup():
    corpus=Corpus(DATA); split,partitions=load_split(corpus,'configs/full_v1_split.json')
    meta=read_json(baseline_path(42)/'run.json')
    features=FeatureScaler.from_dict(meta['scaler']).transform(corpus.hrv,corpus.medians,corpus.mads,corpus.available)
    for seed in SEEDS:
        other=read_json(baseline_path(seed)/'run.json')
        if other['scaler']!=meta['scaler'] or other['split']!=split or other['dataset_fingerprint']!=corpus.fingerprint:
            raise ValueError('Baseline runs must share data, preprocessing, and split.')
    return corpus,split,partitions,features


def train():
    corpus,split,parts,features=setup()
    frozen=ROOT/'correction_lock.json'
    if frozen.exists(): raise ValueError('Corrections already frozen; do not rerun training.')
    if (ROOT/'test_opened.json').exists(): raise ValueError('The held-out test was already opened.')
    write_json(ROOT/'correction_protocol_lock.json',{'locked_at_utc':datetime.now(timezone.utc).isoformat(),
        'amendment_sha256':digest_file('docs/CORRECTION_AMENDMENT.md'),
        'code_sha256':digest_file(__file__),'penalties':PENALTIES,'seeds':SEEDS,'models':NAMES,
        'dataset_fingerprint':corpus.fingerprint,
        'baseline_sha256':{str(s):{'model':digest_file(baseline_path(s)/'model.pt'),
                                  'metadata':digest_file(baseline_path(s)/'run.json')} for s in SEEDS}})
    offsets={seed:{part:get_base(corpus,parts,seed,part,features) for part in ('train','validation')} for seed in SEEDS}
    chosen={}; scores=[]
    for name in NAMES:
        x=features_for(features,name); trial=[]
        for penalty in ((1.0,) if name=='bias_correction' else PENALTIES):
            values=[]
            for seed in SEEDS[:2]:
                fit=fit_correction(x[parts['train']],corpus.labels[parts['train']],offsets[seed]['train'],penalty)
                prob=apply_correction(x[parts['validation']],offsets[seed]['validation'],fit)
                threshold=choose_threshold(corpus.labels[parts['validation']],prob)
                value=metrics(corpus.labels[parts['validation']],prob,threshold)
                values.append(value)
                write_json(ROOT/'correction_development'/f'{name}_p{penalty:g}_seed{seed}.json',{'fit':fit,'validation':value})
            row={'model':name,'penalty':penalty,'mean_validation_f1':float(np.mean([v['f1'] for v in values])),
                 'mean_validation_ap':float(np.mean([v['average_precision'] for v in values]))}
            trial.append(row); scores.append(row)
        chosen[name]=max(trial,key=lambda r:(r['mean_validation_f1'],r['mean_validation_ap'],r['penalty']))
        print('VALIDATION',chosen[name],flush=True)
    old=read_json(ROOT/'selection.json'); old_name=old['primary_candidate']; old_score=old['by_model'][old_name]
    new=chosen['pmhcf_correction']
    primary='pmhcf_correction' if (new['mean_validation_f1'],new['mean_validation_ap'])>(old_score['mean_validation_f1'],old_score['mean_validation_ap']) else old_name
    write_json(ROOT/'correction_selection.json',{'selected_at_utc':datetime.now(timezone.utc).isoformat(),
        'primary_candidate':primary,'previous_primary_candidate':old_name,'by_model':chosen,'all_validation_scores':scores})
    for name,choice in chosen.items():
        x=features_for(features,name)
        for seed in SEEDS:
            fit=fit_correction(x[parts['train']],corpus.labels[parts['train']],offsets[seed]['train'],choice['penalty'])
            prob=apply_correction(x[parts['validation']],offsets[seed]['validation'],fit)
            threshold=choose_threshold(corpus.labels[parts['validation']],prob)
            base=baseline_path(seed); meta=read_json(base/'run.json')
            write_json(ROOT/'corrections_selected'/f'{name}_seed{seed}'/'correction.json',
                {'model':name,'seed':seed,'fit':fit,'threshold':threshold,
                 'validation':metrics(corpus.labels[parts['validation']],prob,threshold),
                 'dataset_fingerprint':corpus.fingerprint,'baseline_model_sha256':digest_file(base/'model.pt'),
                 'baseline_metadata_sha256':digest_file(base/'run.json'),'split':split,
                 'parameters':len(fit['coefficients']),'baseline_parameters':meta['parameters']})
    artifacts={p.parent.name:digest_file(p) for p in (ROOT/'corrections_selected').glob('*/correction.json')}
    write_json(frozen,{'frozen_at_utc':datetime.now(timezone.utc).isoformat(),'primary_candidate':primary,
                      'selection_sha256':digest_file(ROOT/'correction_selection.json'),'code_sha256':digest_file(__file__),
                      'artifacts':artifacts})
    print('CORRECTIONS FROZEN; test still unopened. Primary:',primary,flush=True)


def evaluate():
    frozen=read_json(ROOT/'correction_lock.json')
    if frozen['code_sha256']!=digest_file(__file__) or frozen['selection_sha256']!=digest_file(ROOT/'correction_selection.json'):
        raise ValueError('Frozen correction code or selection changed.')
    corpus,split,parts,features=setup(); ids=parts['test']
    if not (ROOT/'test_opened.json').exists():
        write_json(ROOT/'test_opened.json',{'first_opened_at_utc':datetime.now(timezone.utc).isoformat(),
                                         'test_lock_sha256':digest_file(ROOT/'test_lock.json'),
                                         'correction_lock_sha256':digest_file(ROOT/'correction_lock.json')})
    offsets={seed:get_base(corpus,parts,seed,'test',features) for seed in SEEDS}
    for run_name,expected in frozen['artifacts'].items():
        run=ROOT/'corrections_selected'/run_name; path=run/'correction.json'
        if digest_file(path)!=expected: raise ValueError('Frozen correction changed.')
        meta=read_json(path); base=baseline_path(meta['seed'])
        if digest_file(base/'model.pt')!=meta['baseline_model_sha256'] or digest_file(base/'run.json')!=meta['baseline_metadata_sha256']:
            raise ValueError('Frozen baseline changed.')
        x=features_for(features,meta['model'])
        prob=apply_correction(x[ids],offsets[meta['seed']],meta['fit'])
        result=metrics(corpus.labels[ids],prob,meta['threshold'])
        tags={'model':meta['model'],'seed':meta['seed'],'dataset_kind':corpus.info['kind'],
              'grouping':split['grouping'],'partition':'test','dataset_fingerprint':corpus.fingerprint}
        result.update(tags)
        frame=corpus.index.iloc[ids].copy(); frame['sample_id']=frame.record+':'+frame.minute.astype(str)
        frame['group_id']=frame.record.map(split['record_groups']); frame['probability']=prob
        frame['prediction']=(prob>=meta['threshold']).astype(int)
        for k,v in tags.items(): frame[k]=v
        frame.to_csv(run/'test_predictions.csv',index=False); write_json(run/'test_metrics.json',result)
        print(run_name,'test F1',round(result['f1'],4),flush=True)
    summarize(ROOT/'corrections_selected')


if __name__=='__main__':
    parser=argparse.ArgumentParser(); parser.add_argument('--stage',choices=['train','evaluate'],required=True)
    args=parser.parse_args()
    with threadpool_limits(limits=2): {'train':train,'evaluate':evaluate}[args.stage]()
