"""Matched benchmarks for quality-aware fusion; no labels enter training."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import numpy as np
import torch
from sklearn.preprocessing import normalize as l2
from gcnlab.adaptive import fit_adaptive
from gcnlab.data import synthetic
from gcnlab.evaluation import evaluate
from gcnlab.improved import fit_residual
from gcnlab.reliability import agreement_graphs
from gcnlab.device import resolve_device

METRICS=('acc','nmi','ari','macro_f1','silhouette')
METHODS=('image_only','text_only','raw_concat','residual_gcn','v3_reliability_gcn',
         'adaptive_raw','adaptive_smoothing','equal_readout','adaptive_gcn')


def corrupt(views, target, kind, level, seed):
    if target not in ('image','text','both') or kind not in ('swap','gaussian','missing') or not 0<=level<=1:
        raise ValueError('Invalid corruption setting.')
    xs=[l2(np.asarray(v,dtype=np.float32)).copy() for v in views]
    for i in (range(2) if target=='both' else [0 if target=='image' else 1]):
        rng=np.random.default_rng(seed+1009*i)
        x=xs[i]
        if kind=='gaussian':
            x += rng.standard_normal(x.shape).astype(np.float32)*(level/np.sqrt(x.shape[1]))
        else:
            n=int(round(level*len(x)))
            if kind=='swap' and n==1: n=2
            ids=rng.permutation(len(x))[:n]
            if kind=='swap' and n>=2: x[ids]=x[np.roll(ids,1)].copy()
            if kind=='missing': x[ids]=0
        xs[i]=l2(x)
    return xs


def run(views, labels, clusters, k=10, epochs=100, seeds=(42,43,44),
        targets=('image','text','both'), kinds=('swap','gaussian','missing'),
        levels=(0,.25,.5,.75), device='auto'):
    if len(views)!=2 or any(v.ndim!=2 or not v.shape[1] or not np.isfinite(v).all() for v in views):
        raise ValueError('Two finite 2D views required.')
    n=len(views[0])
    if len(views[1])!=n or not 2<=clusters<n or not 1<=k<n or epochs<1 or not seeds:
        raise ValueError('Invalid benchmark configuration.')
    if labels is not None and (labels.ndim!=1 or len(labels)!=n):
        raise ValueError('Invalid evaluation labels.')
    if any(not v or len(set(v))!=len(v) for v in (seeds,targets,kinds,levels)):
        raise ValueError('Empty or duplicate conditions.')
    dev=str(resolve_device(device))
    trials=[]; summary=[]
    # Avoid redundant clean trials across targets and kinds.
    conditions=[('none','clean',0.)] if 0 in levels else []
    conditions += [(target,kind,level) for target in targets for kind in kinds for level in levels if level!=0]
    for target,kind,level in conditions:
        group=[]
        for seed in seeds:
            xs=[l2(v.astype(np.float32)) for v in views] if kind=='clean' else corrupt(views,target,kind,level,seed)
            # The v2/v3 baselines use the same original graph construction and training.
            raw,gated=agreement_graphs(xs,k)
            base=fit_residual(xs,seed,k,epochs,raw_graphs=raw,device=dev)[0]
            v3=fit_residual(xs,seed,k,epochs,raw_graphs=gated,device=dev)[0]
            adapt,history=fit_adaptive(xs,k,epochs,seed,dev)
            methods={'image_only':xs[0],'text_only':xs[1],'raw_concat':l2(np.concatenate(xs,axis=1)),
                     'residual_gcn':base,'v3_reliability_gcn':v3}
            methods.update({m:adapt[m] for m in METHODS if m in adapt})
            scores={m:evaluate(x,clusters,seed,labels)[1] for m,x in methods.items()}
            row={'target':target,'kind':kind,'level':float(level),'seed':int(seed),'metrics':scores,
                 'mean_weights':adapt['weights'].mean(0).tolist(),
                 'both_missing':int((np.linalg.norm(xs[0],axis=1)==0).astype(int) @ (np.linalg.norm(xs[1],axis=1)==0).astype(int)),
                 'loss':[history[0],history[-1]]}
            group.append(row); trials.append(row)
        stats={m:{key:{'mean':float(np.mean(v)),'std':float(np.std(v))}
                  for key in METRICS if all((x:=r['metrics'][m].get(key)) is not None for r in group)
                  for v in [[r['metrics'][m][key] for r in group]]} for m in METHODS}
        comparisons={}
        for m in METHODS:
            if m=='adaptive_gcn': continue
            comparisons[m]={}
            for key in METRICS[:-1]:
                if key not in stats[m]: continue
                d=np.array([r['metrics']['adaptive_gcn'][key]-r['metrics'][m][key] for r in group])
                comparisons[m][key]={'mean_delta':float(d.mean()),'paired_deltas':d.tolist(),
                    'wins':int((d>1e-8).sum()),'ties':int((abs(d)<=1e-8).sum()),'losses':int((d< -1e-8).sum())}
        item={'target':target,'kind':kind,'level':float(level),'methods':stats,'comparisons':comparisons}
        summary.append(item)
        print(json.dumps({'target':target,'kind':kind,'level':level,
              'acc':{m:s.get('acc') for m,s in stats.items()},
              'mean_weights':np.mean([r['mean_weights'] for r in group],axis=0).tolist()}),flush=True)
    return {'n_samples':n,'clusters':clusters,'neighbors':k,'epochs':epochs,'device':dev,
            'seeds':list(seeds),'targets':list(targets),'kinds':list(kinds),'levels':list(levels),
            'trials':trials,'summary':summary}


def export(report,out):
    from html import escape
    out=Path(out); out.mkdir(parents=True,exist_ok=True)
    (out/'report.json').write_text(json.dumps(report,indent=2),encoding='utf-8')
    with (out/'summary.csv').open('w',newline='',encoding='utf-8') as f:
        w=csv.writer(f); w.writerow(['target','kind','level','method','metric','mean','std'])
        for r in report['summary']:
            for m,s in r['methods'].items():
                for key,v in s.items(): w.writerow([r['target'],r['kind'],r['level'],m,key,v['mean'],v['std']])
    # Static report: no Python or server needed to open it after downloading.
    metric='acc' if 'acc' in report['summary'][0]['methods']['adaptive_gcn'] else 'silhouette'
    lines=['<!doctype html><html lang="en"><meta charset="utf-8"><title>Adaptive GCN benchmark</title>',
           '<style>body{font:15px system-ui;margin:32px;color:#172033}table{border-collapse:collapse}th,td{padding:9px;border-bottom:1px solid #ddd;text-align:right}th{background:#eef2f6}caption{text-align:left;margin:12px 0}small{color:#555}</style>',
           '<h1>Adaptive multimodal GCN | benchmark</h1>',
           '<p>Measured '+escape(metric.upper())+' means over '+str(len(report['seeds']))+' seeds. No claim of superiority.</p>',
           '<p>'+escape(str(report.get('source','')))+'; device '+escape(report['device'])+'</p>',
           '<table><thead><tr><th>Target</th><th>Corruption</th><th>Level</th>'+''.join('<th>'+escape(m)+'</th>' for m in METHODS)+'</tr></thead><tbody>']
    for r in report['summary']:
        cells=[escape(str(r[k])) for k in ('target','kind','level')]
        for m in METHODS:
            val=r['methods'][m].get(metric)
            cells.append(f"{val['mean']:.4f}" if val else 'n/a')
        lines.append('<tr>'+''.join('<td>'+v+'</td>' for v in cells)+'</tr>')
    lines+=['</tbody></table><p><small>Silhouette scores across representations are not semantic accuracy. Both-missing rows are not identifiable. See JSON for paired comparisons and limitations.</small></p></html>']
    (out/'index.html').write_text('\n'.join(lines),encoding='utf-8')
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    clean=next((r for r in report['summary'] if r['kind']=='clean'),None)
    for target in report['targets']:
        for kind in report['kinds']:
            rows=[r for r in report['summary'] if r['target']==target and r['kind']==kind]
            if not rows: continue
            rows=([clean] if clean else [])+rows
            rows.sort(key=lambda r:r['level'])
            fig,ax=plt.subplots(figsize=(9,5))
            for m in METHODS:
                vals=[r['methods'][m].get(metric) for r in rows]
                if all(v is not None for v in vals):
                    ax.errorbar([r['level'] for r in rows],[v['mean'] for v in vals],
                                yerr=[v['std'] for v in vals],marker='o',capsize=2,label=m)
            ax.set(title=f'{target} / {kind}',xlabel='Corruption strength',ylabel=metric.upper())
            ax.legend(fontsize=7,ncol=2); fig.tight_layout(); fig.savefig(out/f'{target}_{kind}.png',dpi=140); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data',type=Path)
    p.add_argument('--clusters',type=int,default=3)
    p.add_argument('--neighbors',type=int,default=10)
    p.add_argument('--epochs',type=int,default=100)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,43,44])
    p.add_argument('--targets',nargs='+',choices=['image','text','both'],default=['image','text','both'])
    p.add_argument('--kinds',nargs='+',choices=['swap','gaussian','missing'],default=['swap','gaussian','missing'])
    p.add_argument('--levels',type=float,nargs='+',default=[0,.25,.5,.75])
    p.add_argument('--device',choices=['auto','cpu','cuda'],default='auto')
    p.add_argument('--out',type=Path,default=Path('outputs/adaptive'))
    a=p.parse_args()
    if a.data:
        with np.load(a.data,allow_pickle=False) as f:
            views=[f['x1'],f['x2']]; labels=f['y'] if 'y' in f else None
        meta=a.data.with_suffix('.metadata.json')
        source={'sha256':hashlib.sha256(a.data.read_bytes()).hexdigest(),
                'metadata':json.loads(meta.read_text(encoding='utf-8')) if meta.exists() else None}
    else:
        views,labels=synthetic(seed=42,clusters=a.clusters)
        source={'dataset':'synthetic','seed':42}
    report=run(views,labels,a.clusters,a.neighbors,a.epochs,a.seeds,a.targets,a.kinds,a.levels,a.device)
    report['source']=source
    report['versions']={'torch':str(torch.__version__),'numpy':np.__version__}
    export(report,a.out)


if __name__=='__main__':
    main()
