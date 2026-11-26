"""Command-line entry point; use --help on a subcommand for its options."""
import argparse
from pathlib import Path
from .data import Corpus, DEFAULT_RECORDS, download, prepare
from .io import empty_output, write_json
from .splits import make_split


def comma(text):
    return [item.strip() for item in text.split(',') if item.strip()]


def main():
    parser=argparse.ArgumentParser(description='PMHCF research workflow. No validated clinical claims.')
    commands=parser.add_subparsers(dest='command',required=True)
    d=commands.add_parser('download',help='Download version-pinned, checksum-verified PhysioNet files')
    d.add_argument('--raw',default='data/raw'); d.add_argument('--records',type=comma,default=DEFAULT_RECORDS)
    p=commands.add_parser('prepare',help='Extract ECG windows and RR-derived HRV')
    p.add_argument('--raw',default='data/raw'); p.add_argument('--out',default='data/processed')
    p.add_argument('--records',type=comma,default=DEFAULT_RECORDS); p.add_argument('--max-minutes',type=int)
    s=commands.add_parser('split',help='Lock group-disjoint train/validation/test records')
    s.add_argument('--data',default='data/processed'); s.add_argument('--out',default='configs/split.json')
    s.add_argument('--groups',help='Verified record,group_id CSV; absent means record-level grouping only')
    s.add_argument('--seed',type=int,default=42)
    s.add_argument('--test-exclude',type=comma,default=[],help='Previously inspected records/groups excluded from new test')
    t=commands.add_parser('train',help='Fit models and select thresholds on validation only')
    t.add_argument('--data',default='data/processed'); t.add_argument('--split',default='configs/split.json')
    t.add_argument('--out',required=True); t.add_argument('--models',type=comma,default=comma('baseline,delta,pmhcf,knn,svm,rf'))
    t.add_argument('--seeds',type=comma,default=['42']); t.add_argument('--epochs',type=int,default=20)
    t.add_argument('--batch-size',type=int,default=32); t.add_argument('--learning-rate',type=float,default=.001)
    t.add_argument('--patience',type=int,default=5); t.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    e=commands.add_parser('evaluate',help='Explicitly evaluate saved runs after model choices are fixed')
    e.add_argument('--data',default='data/processed'); e.add_argument('--runs',required=True)
    e.add_argument('--partition',choices=['test','validation'],default='test')
    e.add_argument('--device',choices=['cpu','cuda'],default='cpu')
    c=commands.add_parser('compare',help='Paired group bootstrap for two evaluated runs with the same seed')
    c.add_argument('--base',required=True); c.add_argument('--candidate',required=True)
    c.add_argument('--out',required=True); c.add_argument('--repetitions',type=int,default=1000)
    dm=commands.add_parser('demo',help='Artificial-data end-to-end software demonstration')
    dm.add_argument('--out',default='runs/demo'); dm.add_argument('--epochs',type=int,default=2)
    args=parser.parse_args()
    try:
        if args.command=='download': download(args.raw,args.records)
        elif args.command=='prepare':
            if args.max_minutes is not None and args.max_minutes<1: raise ValueError('max-minutes must be positive.')
            prepare(args.raw,args.out,args.records,args.max_minutes)
        elif args.command=='split':
            result=make_split(Corpus(args.data),args.out,args.groups,args.seed,args.test_exclude)
            print(f'Saved {args.out}; grouping: {result["grouping"]}')
        elif args.command=='train':
            from .experiment import train
            train(args.data,args.split,args.out,args.models,[int(x) for x in args.seeds],args.epochs,
                  args.batch_size,args.learning_rate,args.patience,args.device)
        elif args.command=='evaluate':
            from .experiment import evaluate, summarize
            root=Path(args.runs)
            runs=[root] if (root/'run.json').exists() else sorted(p.parent for p in root.glob('*/run.json'))
            if not runs: raise ValueError('No model runs found.')
            for run in runs:
                r=evaluate(args.data,run,args.partition,args.device)
                print(f'{run.name}: {args.partition} F1={r["f1"]:.3f}; {r["dataset_kind"]}; {r["grouping"]}')
            if not (root/'run.json').exists(): summarize(root,args.partition)
        elif args.command=='compare':
            from .metrics import paired_bootstrap
            r=paired_bootstrap(args.base,args.candidate,args.repetitions)
            write_json(args.out,r); print(f'Saved {args.out}: difference={r["difference"]:.3f}, CI={r["ci95"]}')
        elif args.command=='demo':
            from .demo import synthetic_dataset
            from .experiment import train, evaluate, summarize
            root=empty_output(args.out); data=root/'data'; split=root/'split.json'; runs=root/'models'
            synthetic_dataset(data); make_split(Corpus(data),split)
            train(data,split,runs,epochs=args.epochs)
            for run in sorted(runs.glob('*/run.json')): evaluate(data,run.parent)
            summarize(runs)
            print(f'Demo complete: {root}. Artificial signals only; not apnea-detection evidence.')
    except (ValueError, FileNotFoundError) as error:
        parser.exit(2,f'Error: {error}\n')


if __name__=='__main__': main()
