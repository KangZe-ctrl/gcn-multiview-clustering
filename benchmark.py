"""Evaluate fixed methods across seeds; labels are used only to score clusters."""
import argparse
import json
from pathlib import Path
import numpy as np
from sklearn.preprocessing import normalize as l2
from gcnlab.data import synthetic
from gcnlab.evaluation import evaluate
from gcnlab.improved import fit_residual


def run(views, labels, clusters, seeds, neighbors=10, epochs=100):
    if len(views) != 2 or any(x.ndim != 2 or not np.isfinite(x).all() or x.shape[1] == 0 for x in views):
        raise ValueError('Expected two finite 2D feature arrays.')
    n = len(views[0])
    if len(views[1]) != n or not 2 <= clusters < n or not 1 <= neighbors < n or epochs < 1 or not seeds:
        raise ValueError('Invalid aligned sample count or benchmark parameters.')
    if labels is not None and (labels.ndim != 1 or len(labels) != n):
        raise ValueError('Invalid labels.')
    views = [l2(x.astype(np.float32)) for x in views]
    raw = l2(np.concatenate(views, axis=1))
    runs = []
    for seed in seeds:
        learned, smooth, history = fit_residual(views, seed, neighbors, epochs)
        methods = {'image_only': views[0], 'text_only': views[1], 'raw_concat': raw,
                   'graph_smoothing': smooth, 'residual_gcn': learned}
        metrics, preds = {}, {}
        for name, x in methods.items():
            preds[name], metrics[name] = evaluate(x, clusters, seed, labels)
        runs.append({'seed': seed, 'metrics': metrics, 'loss_start': history[0], 'loss_end': history[-1]})
    summary = {m: {key: {'mean': float(np.mean(vals)), 'std': float(np.std(vals))}
                   for key in runs[0]['metrics'][m]
                   if len(vals := [r['metrics'][m][key] for r in runs if key in r['metrics'][m]]) == len(runs)}
               for m in runs[0]['metrics']}
    delta = {k: summary['residual_gcn'][k]['mean'] - summary['raw_concat'][k]['mean']
             for k in ('acc', 'nmi', 'ari', 'macro_f1') if k in summary['raw_concat']}
    return {'n_samples': n, 'clusters': clusters, 'neighbors': neighbors, 'epochs': epochs,
            'runs': runs, 'summary': summary, 'delta_vs_raw_concat': delta}, preds


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path)
    p.add_argument('--clusters', type=int, default=3)
    p.add_argument('--neighbors', type=int, default=10)
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--seeds', type=int, nargs='+', default=[42, 43, 44])
    p.add_argument('--out', type=Path, default=Path('outputs/benchmark'))
    a = p.parse_args()
    if a.data:
        with np.load(a.data, allow_pickle=False) as f:
            views = [f['x1'], f['x2']]
            labels = f['y'] if 'y' in f else None
            ids = f['ids'] if 'ids' in f else np.arange(len(views[0]))
    else:
        views, labels = synthetic(seed=42, clusters=a.clusters)
        ids = np.arange(len(labels))
    report, preds = run(views, labels, a.clusters, a.seeds, a.neighbors, a.epochs)
    report['dataset'] = str(a.data) if a.data else 'synthetic fixed seed 42'
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / 'report.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez(a.out / 'assignments.npz', ids=ids, **preds)
    print(json.dumps(report['summary'], indent=2))
    print('Delta vs raw concatenation:', report['delta_vs_raw_concat'])


if __name__ == '__main__':
    main()
