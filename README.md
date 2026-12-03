# GCN Multiview Contrastive Clustering

A PyTorch research prototype for clustering paired image/text or numeric feature data. Version 2 adds raw-image and text input, pretrained CLIP/BERT embeddings, residual graph representation learning, and a real-dataset benchmark workflow. The original v1 InfoNCE implementation remains available.

## v2: Raw images and text

Install the optional multimodal dependencies (Python 3.12 recommended):

```bash
python -m pip install -r requirements-multimodal.txt
```

Create a UTF-8 CSV containing paired image paths and descriptions. Paths are relative to the CSV; `id` and `label` are optional. If labels are provided, every row must have one. Example schema (supply your own actual images and captions):

```csv
id,image,text,label
001,images/a.jpg,A description of image A,category1
002,images/b.jpg,A description of image B,category2
003,images/c.jpg,A description of image C,category1
```

```bash
python multimodal.py --manifest paired.csv --clusters 2 --neighbors 2 --text-mode both --out outputs/custom.npz
```

Use more samples for a meaningful experiment. Set neighbors below the sample count and cluster count between 2 and n-1. For a larger dataset, use the default 10 neighbors or a predeclared value. Omit `--clusters` to extract features only, or omit the label column for completely unlabeled inputs.

- CLIP ViT-B/32 produces 512-dimensional visual features and optional 512-dimensional text features.
- BERT base uncased produces 768-dimensional masked-mean text features; `both` concatenates normalized CLIP text and BERT vectors.
- CPU/CUDA extraction is supported; the graph benchmark runs on CPU. Models are frozen, not fine-tuned.
- The first run downloads pretrained model weights. Cached models can be used with `--offline` in manifest mode. Hub model revisions are not pinned in this prototype.
- Outputs: paired NPZ, metadata JSON, optional aggregate report JSON and per-sample cluster CSV. The cluster CSV represents the last evaluation seed; cluster IDs are arbitrary, not class names. No labels are used to learn embeddings or fit clusters.

## Real-data benchmark

The provided adapter targets [Fashion Product Images Small](https://huggingface.co/datasets/ashraq/fashion-product-images-small), pairing the original product image with its productDisplayName and using articleType for balanced sampling and post-hoc scoring. It expects the indicated dataset schema; online availability, schema and terms must be checked at runtime. No raw third-party images or descriptions are redistributed in this repository. Product descriptions may explicitly contain category words, so this benchmark is a limited product grouping task, not a label-free description-generation task.

```bash
python multimodal.py --fashion --per-class 30 --text-mode both --device cpu --epochs 100 --out outputs/fashion.npz
```

This requests 150 items, 30 per category (Tshirts, Casual Shoes, Watches, Handbags, Sunglasses), with fixed sampling seed and three model/cluster seeds. Ground-truth categories define the subset and known K; they do not enter model training. Use `--dataset-revision` to pin a verified dataset revision. The real-data workflow also runs on relevant pushes and can be run manually via [Actions](../../actions/workflows/real-benchmark.yml). Only measured aggregate reports and metadata are uploaded as workflow artifacts.

**Validation status:** the local environment did not have the pretrained weights, transformers, datasets, or external download access. The dataset adapter and real CLIP/BERT inference are implemented but not yet verified against the live dataset. Six local tests passed, including image/CSV loading and end-to-end graph clustering with a test encoder; these do not establish pretrained inference success. A completed real benchmark artifact is required before reporting any real-data accuracy.

## Improved residual GCN and baseline comparison

```bash
python benchmark.py --epochs 100 --seeds 42 43 44 --out outputs/residual
```

The residual GCN uses weighted KNN graphs, a residual graph encoder, per-view feature reconstruction, same-sample cross-view alignment, graph smoothness, and a variance penalty. The final representation combines a residual-smoothed raw feature vector (80% squared-norm weight) with a learned embedding (20%). The model is evaluated against each single view, L2-normalized concatenated features, and graph smoothing without a learned GCN, on identical samples with identical K-means settings. It reports per-seed scores, mean, population standard deviation, and deltas against concatenation. There is no label-based checkpoint selection.

Measured local results on the original synthetic generator (360 samples, 100 epochs, three initialization seeds, fixed data seed 42):

| Method | ACC | NMI | ARI | Macro F1 |
|---|---:|---:|---:|---:|
| View 1 | .7833 | .4487 | .4828 | .7827 |
| View 2 | .5685 | .2009 | .2043 | .5406 |
| Normalized raw concat | .8380 | .5512 | .5829 | .8368 |
| Graph smoothing only | .8194 | .5231 | .5477 | .8171 |
| Residual GCN | .8176 | .5184 | .5440 | .8149 |

The synthetic views are not actual images/text. The residual variant substantially improves on the old fusion demonstration, but it is 2.04 percentage points below the stronger normalized concatenation baseline and slightly below graph smoothing alone. It does not establish a GCN advantage. An exploratory joint-feature KNN variant also underperformed (ACC .7972). See [measured summary](examples/v2-synthetic-summary.json). These are exploratory results on one synthetic data generation seed; do not claim generalization or benchmark superiority. No real benchmark numbers are populated before execution.

### New files

- `multimodal.py` — manifest and dataset adapter, frozen CLIP/BERT encoding, end-to-end CLI.
- `gcnlab/improved.py` — residual GCN and reconstruction/alignment objective.
- `benchmark.py` — fixed multi-seed comparison and export.
- `requirements-multimodal.txt` — optional model/data dependencies.
- `tests/test_multimodal.py` — local tests with mock feature extractor.
- `.github/workflows/real-benchmark.yml` — real-data benchmark automation.

## v1: Original contrastive GCN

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
