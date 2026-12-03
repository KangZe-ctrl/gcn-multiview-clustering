# GCN Multiview Contrastive Clustering

A reproducible PyTorch research prototype for unsupervised clustering of paired multiview features. Implements graph convolution directly using sparse matrix multiplication, without PyTorch Geometric.

## Architecture

```mermaid
flowchart TD
    X1[View 1 features] --> K1[KNN graph 1]
    X2[View 2 features] --> K2[KNN graph 2]
    K1 --> E1[Two-layer GCN encoder 1]
    K2 --> E2[Two-layer GCN encoder 2]
    E1 --> C[Cross-view InfoNCE]
    E2 --> C
    E1 --> F[Mean + residual GCN fusion]
    E2 --> F
    F --> L[Fusion alignment loss]
    F --> K[K-means]
```

The encoders and fusion head are optimized jointly; the two loss nodes represent training objectives rather than sequential transformations. The fusion head uses the mean of both adjacency matrices before self-loop normalization. Optional RBF edge weighting is a distance-based heuristic, not a learned confidence estimator.

The graph convolution is `H_next = A_norm @ H @ W + b`, with `A_norm = D^(-1/2)(A+I)D^(-1/2)`. The training objective is symmetric cross-view InfoNCE plus 0.25 times the sum of the two fusion-to-view InfoNCE losses. No class labels enter graph construction, training or K-means; labels, when available, are used only for post-hoc evaluation. Cluster count is supplied by the user.

## Quick start (Python 3.12 recommended)

```powershell
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe train.py
.\.venv\Scripts\python.exe train.py --weighted --out outputs/weighted
```

On Linux/macOS use `python3 -m venv .venv` and `.venv/bin/python` instead. The default run is CPU-only and generates data locally; no dataset download is necessary.

## Results: actual synthetic-data run

360 paired observations, three synthetic latent clusters, seed 42, 100 epochs, k=10, temperature 0.2. This is a toy benchmark, **not** a real multimodal dataset or a reproduction of a published method.

| Graph | Representation | ACC | NMI | ARI | Macro F1 |
|---|---|---:|---:|---:|---:|
| Binary | Raw concatenation | .8194 | .4787 | .5369 | .8188 |
| Binary | GCN mean | .7778 | .4391 | .4466 | .7795 |
| Binary | GCN fusion | .4028 | .0184 | .0151 | .4005 |
| RBF | GCN mean | .5500 | .1852 | .1757 | .5440 |
| RBF | GCN fusion | .4806 | .1414 | .1387 | .4765 |

The binary training objective decreased from 8.3752 to 4.9703. Lower contrastive loss did not imply better clustering. In this run, raw concatenation outperformed both learned representations. Instance-level InfoNCE can repel same-class observations, and graph propagation may smooth across cluster boundaries; these are hypotheses, not verified causal explanations. The mean representation is a readout of the same jointly trained model, not a separately trained ablation. Multiple seeds, independent ablations and real paired datasets are needed before claiming any performance benefit. Full-batch contrastive similarity is quadratic in sample count, so this prototype is intended for small datasets.

![Training curve](examples/loss.png)

![PCA visualization of predicted clusters](examples/clusters.png)

Full measured metrics: [binary](examples/metrics.json), [weighted](examples/weighted_metrics.json).

## Bring your own data

Create an NPZ file with finite numeric 2D arrays `x1` and `x2` (same rows in identical sample order; feature dimensions may differ). Optional `y` contains one class label per row. For example:

```python
import numpy as np
np.savez('paired.npz', x1=visual_features, x2=text_features, y=labels)
```

```bash
python train.py --data paired.npz --clusters 3 --neighbors 10 --epochs 100 --out outputs/custom
```

Set the number of clusters and neighbors appropriately. The data loader standardizes each view independently. Evaluation is transductive, on the same unlabeled samples used for training, not a held-out generalization test. ACC and macro F1 use Hungarian label alignment. NMI and ARI are permutation invariant. Silhouette scores compare internal structure but should not be interpreted as direct cross-space accuracy.

Outputs: `metrics.json`, `loss.png`, `clusters.png`, `embeddings.npz` and `model.pt`. The PCA plots use predicted clusters; colors are not aligned across panels. The `outputs/` directory is ignored by Git.

## Repository layout

- `gcnlab/data.py`: synthetic paired data and NPZ loading
- `gcnlab/graph.py`: symmetric KNN, RBF weights, normalized sparse adjacency
- `gcnlab/model.py`: GCN, encoders, contrastive objective and fusion head
- `gcnlab/evaluation.py`: K-means and clustering metrics
- `train.py`: command-line experiment pipeline
- `tests/`: graph, gradient and metric unit tests
- `examples/`: measured demonstration outputs
- `.github/workflows/ci.yml`: Python 3.12 smoke tests (configured, not yet run on GitHub)

## References

- T. N. Kipf and M. Welling, “Semi-Supervised Classification with Graph Convolutional Networks,” International Conference on Learning Representations, 2017. https://arxiv.org/abs/1609.02907
- Y. Tian, D. Krishnan, and P. Isola, “Contrastive Multiview Coding,” European Conference on Computer Vision, 2020. https://arxiv.org/abs/1906.05849

This is an original demonstration implementation inspired by these general methods, not an official implementation or a claim of novel research results.
