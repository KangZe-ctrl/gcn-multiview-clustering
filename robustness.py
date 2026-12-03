"""Controlled robustness benchmark for reliability-aware GCN.

Labels are used only in evaluate(), never for corruption, gates or training.
Every method sees the identical corrupted inputs for a given trial.
"""
import argparse
import hashlib
import json
import csv
from pathlib import Path
import numpy as np
import torch
from torch.nn import functional as F
from sklearn.preprocessing import normalize as l2
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from gcnlab.data import synthetic
from gcnlab.evaluation import evaluate
from gcnlab.graph import normalize
from gcnlab.improved import fit_residual
from gcnlab.reliability import agreement_graphs, corrupt_text

METHODS = ('image_only','text_only','raw_concat','graph_smoothing',
           'reliability_smoothing','residual_gcn','reliability_gcn')
METRICS = ('acc','nmi','ari','macro_f1','silhouette')


def run(views, labels, clusters, neighbors=10, epochs=100, seeds=(42,43,44),
        levels=(0,.25,.5,.75), kinds=('swap','gaussian'), floor=.2):
    if len(views) != 2 or any(v.ndim != 2 or not v.shape[1] or not np.isfinite(v).all() for v in views):
        raise ValueError('Expected two finite feature matrices.')
    n = len(views[0])
    if len(views[1]) != n or not 2 <= clusters < n or not 1 <= neighbors < n:
        raise ValueError('Invalid paired data, cluster count or neighbors.')
    if labels is not None and (labels.ndim != 1 or len(labels) != n):
        raise ValueError('Invalid evaluation labels.')
    if epochs < 1 or not seeds or len(set(seeds)) != len(seeds) or not levels or not kinds:
        raise ValueError('Need positive epochs and distinct seeds.')
    if len(set(levels)) != len(levels) or len(set(kinds)) != len(kinds):
        raise ValueError('Duplicate conditions.')
    trials = []
    for kind in kinds:
        for level in levels:
            for seed in seeds:
                # Fixed clean data across trials, matched corruption across methods.
                xs = corrupt_text(views, kind, level, seed)
                raw, gated = agreement_graphs(xs, neighbors, floor)
                fused, smooth, losses = fit_residual(xs, seed, neighbors, epochs, raw_graphs=raw)
                reliable, reliable_smooth, rloss = fit_residual(xs, seed, neighbors, epochs, raw_graphs=gated)
                methods = dict(zip(METHODS, (xs[0],xs[1],l2(np.concatenate(xs,axis=1)),
                    smooth,reliable_smooth,fused,reliable)))
                scores = {name:evaluate(x, clusters, seed, labels)[1] for name,x in methods.items()}
                trials.append({'kind':kind,'level':float(level),'seed':int(seed),
                    'metrics':scores,'ordinary_loss':[losses[0],losses[-1]],
                    'reliability_loss':[rloss[0],rloss[-1]]})
    summary = []
    for kind in kinds:
        for level in levels:
            rows = [r for r in trials if r['kind']==kind and r['level']==level]
            stats = {}
            for method in METHODS:
                stats[method] = {}
                for metric in METRICS:
                    vals = [r['metrics'][method].get(metric) for r in rows]
                    if all(v is not None for v in vals):
                        stats[method][metric] = {'mean':float(np.mean(vals)),
                                                 'std':float(np.std(vals))}
            contrasts = {}
            for baseline in ('raw_concat','residual_gcn','reliability_smoothing'):
                contrasts[baseline] = {}
                for metric in ('acc','nmi','ari','macro_f1'):
                    if metric not in stats[baseline]:
                        continue
                    delta = np.array([r['metrics']['reliability_gcn'][metric] -
                                      r['metrics'][baseline][metric] for r in rows])
                    contrasts[baseline][metric] = {
                        'mean_delta':float(delta.mean()),'std_delta':float(delta.std()),
                        'wins':int((delta>1e-8).sum()),'ties':int((np.abs(delta)<=1e-8).sum()),
                        'losses':int((delta< -1e-8).sum()),'paired_deltas':delta.tolist()}
            summary.append({'kind':kind,'level':float(level),'methods':stats,
                            'paired_comparisons':contrasts})
    return {'n_samples':n,'clusters':clusters,'neighbors':neighbors,'epochs':epochs,
            'seeds':list(seeds),'levels':list(levels),'kinds':list(kinds),'gate_floor':floor,
            'protocol':'text feature corruption; fixed hyperparameters; no label-based selection',
            'trials':trials,'summary':summary}


def export(report, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (out/'summary.csv').open('w',encoding='utf-8',newline='') as f:
        w=csv.writer(f)
        w.writerow(['kind','level','method','metric','mean','std'])
        for row in report['summary']:
            for method, metrics in row['methods'].items():
                for metric, stats in metrics.items():
                    w.writerow([row['kind'],row['level'],method,metric,stats['mean'],stats['std']])
    for kind in report['kinds']:
        rows=sorted([r for r in report['summary'] if r['kind']==kind],key=lambda r:r['level'])
        for metric in METRICS:
            fig,ax=plt.subplots(figsize=(8,5))
            plotted=False
            for method in METHODS:
                if not all(metric in r['methods'][method] for r in rows):
                    continue
                stats=[r['methods'][method][metric] for r in rows]
                ax.errorbar([r['level'] for r in rows],[v['mean'] for v in stats],
                            yerr=[v['std'] for v in stats],marker='o',capsize=3,label=method)
                plotted=True
            if plotted:
                ax.set(xlabel='Text embedding corruption level',ylabel=metric.upper(),title=kind)
                ax.legend(fontsize=8)
                fig.tight_layout()
                fig.savefig(out/f'{kind}_{metric}.png',dpi=150)
            plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    p.add_argument('--clusters',type=int,default=3)
    p.add_argument('--neighbors',type=int,default=10)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--levels',type=float,nargs='+',default=[0,.25,.5,.75])
    p.add_argument('--kinds',choices=['swap','gaussian'],nargs='+',default=['swap','gaussian'])
    p.add_argument('--floor',type=float,default=.2)
    p.add_argument('--out',type=Path,default=Path('outputs/robustness'))
    a=p.parse_args()
    if a.data:
        with np.load(a.data,allow_pickle=False) as f:
            views=[f['x1'],f['x2']]
            labels=f['y'] if 'y' in f else None
        metadata=a.data.with_suffix('.metadata.json')
        source={'npz_sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),
                'metadata':json.loads(metadata.read_text(encoding='utf-8')) if metadata.is_file() else None}
    else:
        views,labels=synthetic(seed=42,clusters=a.clusters)
        source={'dataset':'synthetic','data_seed':42}
    report=run(views,labels,a.clusters,a.neighbors,a.epochs,a.seeds,a.levels,a.kinds,a.floor)
    report['source']=source
    report['versions']={'torch':str(torch.__version__),'numpy':np.__version__}
    export(report,a.out)
    # Print paired accuracy differences for quick inspection of CI logs.
    for row in report['summary']:
        print(json.dumps({'kind':row['kind'],'level':row['level'],
            'acc':{m:s['acc'] for m,s in row['methods'].items() if 'acc' in s},
            'paired_acc':{m:s.get('acc') for m,s in row['paired_comparisons'].items()}}))


if __name__=='__main__':
    main()
