"""Training never computes test scores. Evaluation is a separate explicit action."""
import copy
import os
import importlib.metadata
import random
import time
from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import torch
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier
from sklearn.svm import SVC
from torch.utils.data import DataLoader
from .data import Corpus
from .features import FeatureScaler
from .io import digest_file, empty_output, read_json, write_json
from .metrics import choose_threshold, metrics
from .models import ALL_MODELS, TRADITIONAL_MODELS, FusionModel, WindowDataset
from .splits import load_split, validate_split


def seed_everything(seed):
    os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)
    torch.set_num_threads(min(torch.get_num_threads(),4))
    torch.use_deterministic_algorithms(True,warn_only=True)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


def loader(corpus, features, indices, batch_size, shuffle=False):
    generator=torch.Generator().manual_seed(torch.initial_seed())
    return DataLoader(WindowDataset(corpus,features,indices),batch_size=batch_size,shuffle=shuffle,num_workers=0,generator=generator)


def predict_neural(model, batches, device):
    model.eval(); predictions=[]
    with torch.no_grad():
        for x,_ in batches:
            predictions.append(torch.sigmoid(model(**{k:v.to(device) for k,v in x.items()})).cpu().numpy())
    return np.concatenate(predictions)


def fit_neural(name, corpus, features, partitions, epochs, batch_size, learning_rate, patience, device):
    model=FusionModel(name).to(device)
    optimizer=torch.optim.Adam(model.parameters(),lr=learning_rate)
    labels=corpus.labels[partitions['train']]
    loss_fn=torch.nn.BCEWithLogitsLoss(pos_weight=torch.tensor([(labels==0).sum()/(labels==1).sum()],dtype=torch.float32,device=device))
    train_loader=loader(corpus,features,partitions['train'],batch_size,True)
    val_loader=loader(corpus,features,partitions['validation'],batch_size)
    best=float('inf'); state=None; stale=0; history=[]
    for epoch in range(1,epochs+1):
        model.train(); loss_sum=0.
        for x,y in train_loader:
            optimizer.zero_grad(set_to_none=True)
            loss=loss_fn(model(**{k:v.to(device) for k,v in x.items()}),y.to(device))
            if not torch.isfinite(loss): raise RuntimeError('Nonfinite loss; inspect input features.')
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(),5.0); optimizer.step()
            loss_sum+=float(loss.detach())*len(y)
        prob=predict_neural(model,val_loader,device)
        val_y=corpus.labels[partitions['validation']]
        clipped=np.clip(prob,1e-7,1-1e-7)
        val_loss=float(-np.mean(val_y*np.log(clipped)+(1-val_y)*np.log1p(-clipped)))
        history.append({'epoch':epoch,'train_loss':loss_sum/len(labels),'validation_log_loss':val_loss})
        print(f'{name} epoch {epoch}/{epochs}: validation loss={val_loss:.4f}',flush=True)
        if val_loss<best:
            best=val_loss; state=copy.deepcopy({k:v.cpu() for k,v in model.state_dict().items()}); stale=0
        else: stale+=1
        if stale>=patience: break
    model.load_state_dict(state)
    return model, predict_neural(model,val_loader,device), history


def traditional_candidates(name, seed, n):
    if name=='knn':
        return [KNeighborsClassifier(n_neighbors=k,weights='distance') for k in (3,9,17) if k<=n]
    if name=='svm':
        return [SVC(C=c,kernel='rbf',gamma='scale',probability=True,class_weight='balanced',random_state=seed) for c in (.1,1,10)]
    return [RandomForestClassifier(n_estimators=200,max_depth=d,min_samples_leaf=2,class_weight='balanced',random_state=seed,n_jobs=2) for d in (6,None)]


def train(data, split_path, output, models=('baseline','delta','pmhcf','knn','svm','rf'), seeds=(42,),
          epochs=20, batch_size=32, learning_rate=.001, patience=5, device='cpu'):
    if not models or len(set(models))!=len(models) or any(m not in ALL_MODELS for m in models):
        raise ValueError('Select unique supported models.')
    if not seeds or len(set(seeds))!=len(seeds) or min(epochs,batch_size,patience)<=0 or learning_rate<=0:
        raise ValueError('Positive training settings and unique nonempty seeds required.')
    if device=='cuda' and not torch.cuda.is_available(): raise ValueError('CUDA is unavailable; use cpu.')
    corpus=Corpus(data); split,partitions=load_split(corpus,split_path)
    scaler=FeatureScaler.fit(corpus.hrv[partitions['train']])
    features=scaler.transform(corpus.hrv,corpus.medians,corpus.mads,corpus.available)
    out=empty_output(output)
    summaries=[]
    versions={p:importlib.metadata.version(p) for p in ('numpy','scipy','scikit-learn','torch','wfdb')}
    for name in models:
        for seed in seeds:
            seed_everything(seed); start=time.perf_counter()
            run=out/f'{name}_seed{seed}'; run.mkdir()
            parameters=None; history=[]
            if name in TRADITIONAL_MODELS:
                x=features['current']; tr=partitions['train']; va=partitions['validation']
                best=-1.; model=None
                for candidate in traditional_candidates(name,seed,len(tr)):
                    candidate.fit(x[tr],corpus.labels[tr]); score=candidate.predict_proba(x[va])[:,1]
                    t=choose_threshold(corpus.labels[va],score); f=metrics(corpus.labels[va],score,t)['f1']
                    if f>best: best=f; model=candidate; prob=score
                if model is None: raise ValueError('Not enough training samples.')
                joblib.dump(model,run/'model.joblib')
                history=[{'chosen_parameters':model.get_params()}]
            else:
                model,prob,history=fit_neural(name,corpus,features,partitions,epochs,batch_size,learning_rate,patience,device)
                torch.save({k:v.cpu() for k,v in model.state_dict().items()},run/'model.pt')
                parameters=sum(p.numel() for p in model.parameters())
            threshold=choose_threshold(corpus.labels[partitions['validation']],prob)
            validation=metrics(corpus.labels[partitions['validation']],prob,threshold)
            metadata={'schema':1,'model':name,'seed':seed,'dataset_kind':corpus.info['kind'],
                      'dataset_fingerprint':corpus.fingerprint,'split':split,'scaler':scaler.to_dict(),
                      'threshold':threshold,'validation':validation,'parameters':parameters,
                      'training_seconds':time.perf_counter()-start,'versions':versions,
                      'source_sha256':{p.name:digest_file(p) for p in Path(__file__).parent.glob('*.py')},
                      'settings':{'epochs':epochs,'batch_size':batch_size,'learning_rate':learning_rate,'patience':patience,'device':device}}
            write_json(run/'run.json',metadata); write_json(run/'history.json',history)
            validation_rows = corpus.index.iloc[partitions['validation']].copy()
            validation_rows['probability'] = prob
            validation_rows['prediction'] = (prob >= threshold).astype(int)
            validation_rows.to_csv(run/'validation_predictions.csv',index=False)
            summaries.append({'model':name,'seed':seed,**validation,'parameters':parameters})
            print(f'Saved {run} (validation F1={validation["f1"]:.3f}; test not evaluated)',flush=True)
    write_json(out/'validation_summary.json',summaries)
    return summaries


def evaluate(data, run_dir, partition='test', device='cpu'):
    if partition not in ('validation','test'): raise ValueError('Choose validation or test.')
    run=Path(run_dir); meta=read_json(run/'run.json'); corpus=Corpus(data)
    if meta['dataset_fingerprint']!=corpus.fingerprint: raise ValueError('Dataset differs from training.')
    partitions=validate_split(corpus,meta['split']); ids=partitions[partition]
    features=FeatureScaler.from_dict(meta['scaler']).transform(corpus.hrv,corpus.medians,corpus.mads,corpus.available)
    seed_everything(meta['seed'])
    if meta['model'] in TRADITIONAL_MODELS:
        # Only load locally produced artifacts; pickle/joblib from strangers is unsafe.
        model=joblib.load(run/'model.joblib'); prob=model.predict_proba(features['current'][ids])[:,1]
    else:
        model=FusionModel(meta['model']).to(device)
        model.load_state_dict(torch.load(run/'model.pt',map_location=device,weights_only=True))
        prob=predict_neural(model,loader(corpus,features,ids,meta['settings']['batch_size']),device)
    result=metrics(corpus.labels[ids],prob,meta['threshold'])
    result.update({'dataset_kind':meta['dataset_kind'],'grouping':meta['split']['grouping'],
                   'model':meta['model'],'seed':meta['seed'],'partition':partition})
    frame=corpus.index.iloc[ids].copy()
    frame['sample_id']=frame.record+':'+frame.minute.astype(str)
    frame['group_id']=frame.record.map(meta['split']['record_groups'])
    frame['probability']=prob; frame['prediction']=(prob>=meta['threshold']).astype(int)
    for key,value in {'dataset_fingerprint':corpus.fingerprint,'dataset_kind':corpus.info['kind'],'partition':partition,
                      'grouping':meta['split']['grouping'],'model':meta['model'],'seed':meta['seed']}.items(): frame[key]=value
    frame.to_csv(run/f'{partition}_predictions.csv',index=False)
    result['per_group']={str(g):metrics(rows.label.to_numpy(),rows.probability.to_numpy(),meta['threshold']) for g,rows in frame.groupby('group_id')}
    write_json(run/f'{partition}_metrics.json',result)
    return result


def summarize(experiment_dir, partition='test'):
    rows=[]
    for path in sorted(Path(experiment_dir).glob(f'*/{partition}_metrics.json')):
        result=read_json(path)
        rows.append({k:result[k] for k in ('model','seed','f1','sensitivity','specificity','average_precision','auroc','dataset_kind','grouping')})
    if not rows: raise ValueError('No evaluated runs found.')
    frame=pd.DataFrame(rows)
    frame.to_csv(Path(experiment_dir)/f'{partition}_summary.csv',index=False)
    summary=frame.groupby('model')[['f1','sensitivity','specificity','average_precision','auroc']].agg(['mean','std','count'])
    summary.to_csv(Path(experiment_dir)/f'{partition}_mean_std.csv')
    return frame
