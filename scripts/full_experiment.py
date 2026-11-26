"""Predeclared validation search, five-seed training, then explicit held-out evaluation.

Run from the project root. Never chooses a model using test metrics.
Completed runs are reused after their provenance is checked; partial runs fail closed.
"""
import argparse
from datetime import datetime, timezone
from pathlib import Path
import shutil
import numpy as np
from pmhcf.data import Corpus
from pmhcf.experiment import train, evaluate, summarize
from pmhcf.io import digest_file, read_json, write_json
from pmhcf.splits import make_split

ROOT = Path('runs/full_v1')
DATA = Path('data/processed_full_v1')
SPLIT = Path('configs/full_v1_split.json')
MODELS = ('baseline', 'baseline_capacity', 'delta', 'context', 'pmhcf', 'pmhcf_residual')
RATES = (0.001, 0.0003)
SEEDS = (42, 43, 44, 45, 46)
SEEN = ('a01', 'a02', 'a03', 'c01', 'c02', 'c03')
SETTINGS = dict(epochs=30, batch_size=64, patience=7)


def now():
    return datetime.now(timezone.utc).isoformat()


def lock():
    corpus = Corpus(DATA)
    if not SPLIT.exists():
        split = make_split(corpus, SPLIT, 'configs/literature_groups.csv', 42, SEEN)
        split['grouping'] = 'literature_inferred_subject_groups'
        split['group_source'] = 'https://www.mdpi.com/1424-8220/22/2/510#sensors-22-00510-t001'
        split['group_note'] = 'Table 1 inferred identities; c05/c06 merged per PhysioNet. Not provider-verified IDs.'
        write_json(SPLIT, split)
    manifest = ROOT/'protocol_lock.json'
    value = dict(dataset_fingerprint=corpus.fingerprint, split_sha256=digest_file(SPLIT),
                 models=list(MODELS), rates=list(RATES), seeds=list(SEEDS), settings=SETTINGS,
                 source_sha256={str(p):digest_file(p) for p in Path('src/pmhcf').glob('*.py')},
                 protocol_sha256=digest_file('docs/FULL_EXPERIMENT_PROTOCOL.md'))
    if manifest.exists():
        saved = read_json(manifest)
        if any(saved[k] != v for k,v in value.items()):
            raise ValueError('The locked protocol or dataset changed; start a new documented experiment.')
    else:
        write_json(manifest, {**value, 'locked_at_utc': now()})
    return corpus


def development_path(name, rate, seed):
    return ROOT/'development'/f'lr_{rate:g}'/f'{name}_seed{seed}'


def run_one(name, rate, seed, device):
    final = development_path(name,rate,seed)
    if (final/'run.json').exists():
        meta = read_json(final/'run.json')
        if meta['seed'] != seed or meta['model'] != name or meta['settings']['learning_rate'] != rate:
            raise ValueError(f'Run metadata mismatch: {final}')
        if meta['dataset_fingerprint'] != read_json(ROOT/'protocol_lock.json')['dataset_fingerprint']:
            raise ValueError('Cannot reuse a run trained on another dataset.')
        if meta['split'] != read_json(SPLIT) or any(meta['settings'][k]!=v for k,v in SETTINGS.items()):
            raise ValueError('Cannot reuse a run with different split/settings.')
        return meta
    temporary = ROOT/'training_jobs'/f'{name}_lr{rate:g}_seed{seed}'
    train(DATA, SPLIT, temporary, models=[name], seeds=[seed], learning_rate=rate, device=device, **SETTINGS)
    final.parent.mkdir(parents=True,exist_ok=True)
    shutil.copytree(temporary/f'{name}_seed{seed}',final)
    return read_json(final/'run.json')


def develop(device):
    lock()
    for name in MODELS:
        for rate in RATES:
            for seed in SEEDS[:2]:
                run_one(name,rate,seed,device)
    selection = {}; all_scores=[]
    for name in MODELS:
        scored=[]
        for rate in RATES:
            runs=[read_json(development_path(name,rate,s)/'run.json') for s in SEEDS[:2]]
            row={'model':name,'learning_rate':rate,
                 'mean_validation_f1':float(np.mean([r['validation']['f1'] for r in runs])),
                 'mean_validation_ap':float(np.mean([r['validation']['average_precision'] for r in runs]))}
            scored.append(row); all_scores.append(row)
        selection[name]=max(scored,key=lambda r:(r['mean_validation_f1'],r['mean_validation_ap'],r['learning_rate']))
    candidate=max(('pmhcf','pmhcf_residual'),key=lambda n:(selection[n]['mean_validation_f1'],selection[n]['mean_validation_ap'], n=='pmhcf'))
    value={'selected_at_utc':now(),'primary_candidate':candidate,'by_model':selection,'all_validation_scores':all_scores,
           'selection_seeds':list(SEEDS[:2]),'rule':'mean validation F1, then AP, then lr=0.001; no test metrics'}
    path=ROOT/'selection.json'
    if path.exists():
        previous=read_json(path)
        if any(previous[k]!=value[k] for k in ('primary_candidate','by_model','all_validation_scores')):
            raise ValueError('Frozen model selection changed.')
    else: write_json(path,value)
    print('VALIDATION-ONLY SELECTION:',candidate,selection[candidate],flush=True)


def complete_training(device):
    lock(); selection=read_json(ROOT/'selection.json')
    for name,chosen in selection['by_model'].items():
        rate=chosen['learning_rate']
        for seed in SEEDS:
            run_one(name,rate,seed,device)
    for name in ('knn','svm','rf'):
        for seed in SEEDS:
            run_one(name,0.001,seed,device)
    final=ROOT/'selected'
    for name in (*MODELS,'knn','svm','rf'):
        rate=selection['by_model'][name]['learning_rate'] if name in MODELS else 0.001
        for seed in SEEDS:
            source=development_path(name,rate,seed); target=final/source.name
            if not target.exists(): shutil.copytree(source,target)
            elif digest_file(source/'run.json')!=digest_file(target/'run.json'):
                raise ValueError('Selected model differs from its recorded source.')
    artifacts={}
    for run in sorted(final.iterdir()):
        artifacts[run.name]={p.name:digest_file(p) for p in run.iterdir() if p.suffix in ('.pt','.joblib') or p.name=='run.json'}
    frozen={'frozen_at_utc':now(),'primary_candidate':selection['primary_candidate'],
            'selection_sha256':digest_file(ROOT/'selection.json'),'artifacts':artifacts}
    if not (ROOT/'test_lock.json').exists(): write_json(ROOT/'test_lock.json',frozen)
    print('Training complete. Test is unopened. Run --stage evaluate explicitly.',flush=True)


def held_out(device):
    lock(); frozen=read_json(ROOT/'test_lock.json')
    if frozen['selection_sha256']!=digest_file(ROOT/'selection.json'): raise ValueError('Selection changed after freezing.')
    for name,files in frozen['artifacts'].items():
        for filename,expected in files.items():
            if digest_file(ROOT/'selected'/name/filename)!=expected: raise ValueError('Frozen artifact changed.')
    opened=ROOT/'test_opened.json'
    if not opened.exists(): write_json(opened,{'first_opened_at_utc':now(),'test_lock_sha256':digest_file(ROOT/'test_lock.json')})
    for name in sorted(frozen['artifacts']):
        run=ROOT/'selected'/name
        if not (run/'test_metrics.json').exists():
            result=evaluate(DATA,run,device=device)
            print(name,result['f1'],flush=True)
    summarize(ROOT/'selected')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--stage',choices=['develop','train','evaluate'],required=True)
    parser.add_argument('--device',choices=['cpu','cuda'],default='cuda')
    args=parser.parse_args()
    {'develop':develop,'train':complete_training,'evaluate':held_out}[args.stage](args.device)
