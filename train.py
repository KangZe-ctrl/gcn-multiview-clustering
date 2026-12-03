import argparse
import json
from pathlib import Path
import numpy as np
import torch
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from sklearn.decomposition import PCA
from gcnlab.data import load_data
from gcnlab.graph import knn_graph, normalize
from gcnlab.model import MultiViewGCN, contrastive_loss
from gcnlab.evaluation import evaluate


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--data', type=Path, help='Optional NPZ with aligned x1, x2, optional y')
    p.add_argument('--epochs', type=int, default=100)
    p.add_argument('--neighbors', type=int, default=10)
    p.add_argument('--clusters', type=int, default=3)
    p.add_argument('--seed', type=int, default=42)
    p.add_argument('--weighted', action='store_true')
    p.add_argument('--temperature', type=float, default=.2)
    p.add_argument('--lr', type=float, default=.005)
    p.add_argument('--out', type=Path, default=Path('outputs/demo'))
    args = p.parse_args()
    if min(args.epochs, args.neighbors, args.temperature, args.lr) <= 0:
        p.error('Epochs, neighbors, temperature and learning rate must be positive.')
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    torch.set_num_threads(2)
    views, labels = load_data(args.data, args.seed)
    if not 2 <= args.clusters < len(views[0]):
        p.error('Require 2 <= clusters < number of samples.')
    raw = [knn_graph(x, args.neighbors, args.weighted) for x in views]
    graphs = [normalize(a) for a in raw]
    joint = normalize((raw[0] + raw[1]) * .5)
    xs = [torch.from_numpy(x) for x in views]
    model = MultiViewGCN([x.shape[1] for x in xs])
    optim = torch.optim.Adam(model.parameters(), lr=args.lr, weight_decay=1e-4)
    history = []
    for epoch in range(args.epochs):
        model.train()
        optim.zero_grad()
        a, b, h = model(xs, graphs, joint)
        loss = contrastive_loss(a, b, args.temperature) + .25 * (contrastive_loss(h, a, args.temperature) + contrastive_loss(h, b, args.temperature))
        loss.backward()
        optim.step()
        history.append(float(loss.detach()))
    model.eval()
    with torch.no_grad():
        a, b, h = model(xs, graphs, joint)
    methods = {'raw_concat': np.concatenate(views, axis=1), 'gcn_mean': ((a+b)/2).numpy(), 'gcn_fusion': h.numpy()}
    args.out.mkdir(parents=True, exist_ok=True)
    metrics, predictions = {}, {}
    for name, values in methods.items():
        predictions[name], metrics[name] = evaluate(values, args.clusters, args.seed, labels)
    config = {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()}
    report = {'dataset': 'synthetic' if args.data is None else 'user_npz', 'n_samples': len(xs[0]), 'config': config, 'initial_loss': history[0], 'final_loss': history[-1], 'metrics': metrics}
    (args.out / 'metrics.json').write_text(json.dumps(report, indent=2), encoding='utf-8')
    np.savez(args.out / 'embeddings.npz', embedding=h.numpy(), **predictions)
    torch.save(model.state_dict(), args.out / 'model.pt')
    fig, ax = plt.subplots(figsize=(6, 4)); ax.plot(range(1, len(history)+1), history); ax.set(xlabel='Epoch', ylabel='Contrastive objective', title='Training loss'); fig.tight_layout(); fig.savefig(args.out/'loss.png', dpi=150); plt.close(fig)
    fig, axes = plt.subplots(1, 3, figsize=(12, 4))
    for ax, (name, values) in zip(axes, methods.items()):
        xy = PCA(n_components=2).fit_transform(values)
        ax.scatter(xy[:,0], xy[:,1], c=predictions[name], s=12, cmap='tab10'); ax.set_title(name); ax.set(xlabel='PC1', ylabel='PC2')
    fig.tight_layout(); fig.savefig(args.out/'clusters.png', dpi=150); plt.close(fig)
    print(json.dumps(report, indent=2))


if __name__ == '__main__':
    main()
