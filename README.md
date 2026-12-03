# Reliability-Aware Graph Neural Networks for Robust Multimodal Clustering

**V4/V5 experimental upgrade.** Modality-quality-aware fusion, optional CUDA graph training, broader corruption experiments and browser interfaces. Prior V1–V3 code and measured results are retained below.

## New method: adaptive quality-aware GCN

The V3 agreement gate can punish the clean modality when its partner is corrupted. The new model keeps independent within-view graphs; it uses a small shared quality head trained to distinguish extra synthetic Gaussian degradation from the observed features. Inputs to the head are local graph cohesion, background similarity, their contrast, weighted degree and presence. The learned logit plus a fixed local-contrast prior yields sample-level softmax weights; missing views receive exactly zero weight. The observed reference may itself be corrupted, so these scores are relative proxies, **not** calibrated reliability or evidence of which modality is semantically correct.

Each residual GCN reconstructs its own modality. Cross-view alignment is attenuated by graph-neighborhood overlap and the minimum modality weight. The final representation concatenates independently smoothed input features (80% squared-norm weight) and learned graph embeddings (20%), with each modality weighted by the square root of its quality weight. This prevents direct cross-view graph message propagation, but does not guarantee immunity to mismatched pairs. A row permutation preserves a view's marginal feature quality; identifying the wrong side without external evidence can be impossible.

## Run it on GitHub (no local installation)

Open [Adaptive multimodal benchmark](../../actions/workflows/adaptive-benchmark.yml), select Run workflow and main. The CPU workflow runs the original fashion subset, a harder five-category clothing subset, and a separate Flickr30k image-caption adapter (unlabeled). The external dataset schema/access is not yet verified. Each job uploads JSON, CSV, metric plots and a standalone HTML dashboard. Download the artifact and open index.html in a browser. No raw third-party images/captions are uploaded.

The fashion protocol uses 150 pairs per subset, 3 seeds, 100 epochs and swap/Gaussian/missing-view corruption of image, text or both, with levels 0/.25/.5/.75 (one shared clean condition). Nine methods include single views, concatenation, V2, V3, adaptive raw, adaptive smoothing, equal-weight readout of the same trained adaptive encoder, and adaptive GCN. The last comparison isolates the readout weight change only, not the effect of weights on training. Both-missing samples remain in the stress-test denominator and are fundamentally unidentifiable; the ordinary inference CLI rejects such inputs. The Flickr adapter uses first natural captions and no class labels; silhouette is exploratory and cannot establish semantic accuracy. A second labeled dataset (e.g. aligned BDGP feature NPZ) remains necessary. All comparisons are transductive, with fixed K and no label-based model selection. No V4/V5 scores are claimed until the workflow runs.

## Local use (optional)

```bash
python -m pip install -r requirements-multimodal.txt
python multimodal.py --manifest paired.csv --extract-only --device auto --out outputs/paired.npz
python cluster.py --data outputs/paired.npz --clusters 5 --device auto
python adaptive_benchmark.py --data outputs/paired.npz --clusters 5 --device auto
```

Set neighbors and cluster count below the batch size. `--device auto` selects CUDA if PyTorch supports it; `--device cpu` works on GitHub. Sparse graph encoder and quality-head training now support CUDA in the new CLI/benchmark; KNN, K-means, plotting and old V1 entry remain CPU. GPU runtime has not been validated on a CUDA runner. For the optional local visual app, `python -m pip install -r requirements-app.txt`, then `streamlit run app.py`. Upload a paired NPZ or images plus CSV with exact filenames; download cluster assignments and inspect quality weights and a PCA scatter plot. The app is a local prototype, not a deployed website; manual interactive testing is pending. Use trusted data only. Models and dataset revisions are still not fully pinned.

## Historical V3 documentation

**Research prototype (v3).** The project investigates whether cross-view agreement can reduce harmful graph propagation when paired image/text features are noisy or mismatched. This is an experimental heuristic, not a claim of originality, learned reliability, or superiority over prior work.

## v3: Cross-modal reliability

For each modality, build a symmetric RBF-weighted KNN graph. For every candidate edge (i,j) in view v, use the other view u to compute:

- s = (1 + cosine(x_i^u, x_j^u)) / 2
- q = 1 if the edge also occurs in the other view's symmetric KNN graph; otherwise 0
- r = floor + (1-floor) * sqrt(s) * (0.5 + 0.5*q)
- A_gated[i,j] = A_original[i,j] * r

The fixed floor defaults to 0.2, retaining some complementary evidence rather than deleting all disagreements. Each view is normalized separately with self-loops. The gated graphs enter the same residual GCN architecture and objective as v2, allowing matched ablations. Agreement is not equivalent to ground-truth correctness: a corrupted modality may wrongly suppress useful edges, and both views may agree on a wrong edge. The gate does not identify which modality is wrong.

### Controlled robustness benchmark

```bash
python -m pip install -r requirements-multimodal.txt
python multimodal.py --fashion --per-class 30 --text-mode both --device cpu --out outputs/fashion.npz
python robustness.py --data outputs/fashion.npz --clusters 5 --seeds 42 43 44 --levels 0 .25 .5 .75 --epochs 100
```

For an offline synthetic smoke run: `python robustness.py --epochs 2 --seeds 42 --levels 0 .5 --kinds swap`.

The default protocol applies two independent kinds of corruption to the text embeddings only, holding image features fixed:

- Swap: randomly select a fraction of sample rows and cyclically permute them (mismatched text). This tests correspondence failure; a swap can still happen within the same class.
- Gaussian: add isotropic feature noise with expected L2 norm approximately equal to the strength before renormalization. This is embedding corruption, not actual image blur or token corruption.

Use the same input perturbation, K-means settings, cluster count and seeds for every method. Seven methods: image only, text only, normalized concatenation, ordinary graph smoothing, gated graph smoothing, ordinary residual GCN, gated residual GCN. The last three comparisons isolate the effect of cross-view weighting versus the same encoder and the effect of learning versus gated smoothing. No label-based parameter selection is used; labels are only used for scoring after clustering (the fashion adapter uses labels for balanced subset selection and known K).

Outputs: `outputs/robustness/report.json` (all trials, mean/std, paired differences and wins/ties/losses), `summary.csv`, and metric curves with standard-deviation error bars. Standard deviations over three seeds are not confidence intervals. The fixed dataset subset, small sample count, and simulated corruptions limit generalization. Do not select only successful noise levels or claim a universal advantage. Future experiments should test harder categories, another dataset, more independent sampling seeds, and image corruption as well.

The updated [GitHub Actions workflow](../../actions/workflows/real-benchmark.yml) runs the clean and corrupted real-data benchmarks on CPU and uploads the report and curves as an artifact. It can also be triggered manually. Actions runtime dependencies are updated to checkout v5, setup-python v6 and upload-artifact v5. The v3 workflow has completed; measured results are below.

### Verified v3 results (2026-12-03)

[Real-data workflow #2](../../actions/runs/47081153204) and [test workflow #3](../../actions/runs/47081153309) completed successfully on the v3 commit `e885790`. The full [experiment artifact](../../actions/runs/47081153204/artifacts/15706971337) contains the JSON report, CSV and plots (subject to GitHub artifact retention). The following ACC means are transcribed from the actual job log, across seeds 42, 43 and 44, with 150 real product pairs, five categories, 100 epochs, and fixed K=5. Corruption was applied only to the text embeddings.

| Corruption | Level | Image only | Text only | Raw concat | Ordinary smoothing | Gated smoothing | Ordinary residual GCN | Reliability GCN |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| swap | 0 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| swap | 0.25 | 100.00% | 79.11% | 80.67% | 84.89% | 83.56% | 85.56% | 84.67% |
| swap | 0.5 | 100.00% | 59.11% | 61.33% | 65.33% | 64.44% | 69.78% | 65.33% |
| swap | 0.75 | 100.00% | 40.22% | 40.89% | 41.33% | 41.56% | 42.89% | 41.33% |
| gaussian | 0 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| gaussian | 0.25 | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| gaussian | 0.5 | 100.00% | 99.78% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |
| gaussian | 0.75 | 100.00% | 99.56% | 100.00% | 100.00% | 100.00% | 100.00% | 100.00% |

At 25%, 50% and 75% row swaps, the proposed method improves over raw concatenation by 4.00, 4.00 and 0.44 percentage points, respectively (8 wins, 1 tie across the nine corrupted swap trials). However, it underperforms ordinary residual GCN by 0.89, 4.44 and 1.56 points (0 wins, 2 ties, 7 losses). The image-only baseline remains at 100% because the image embeddings are left uncorrupted. Gaussian perturbations in the tested range do not distinguish the fusion methods by ACC. These findings do not establish a benefit from the proposed reliability gate or superiority over the strongest baseline. They motivate the next research question rather than a success claim.

### Known limitations and intended use

- Working research prototype and batch clustering CLI, not a production classifier or a validated novel algorithm. Cluster IDs are arbitrary; users must supply K. The current standard manifest clustering command uses the v2 residual benchmark; v3 reliability experiments run through `robustness.py` on the extracted NPZ.
- Cross-view agreement is a fixed heuristic; it may suppress the clean view when the other view is corrupted. Neither the graph gate nor the fixed 80:20 residual readout learns which modality to trust.
- One small, balanced real-data subset with easily separable categories; class words may occur in descriptions. Image-only ACC saturates. Three seeds are not evidence of generalization or statistical significance. Additional harder datasets and sampling seeds are required.
- Synthetic corruption of text embeddings is not equivalent to real-world image degradation, missing modalities or natural caption errors. The reported results do not validate those cases.
- The benchmark is transductive; graph construction and clustering use the full batch. No held-out or incremental inference evaluation. KNN construction and v1 full-batch contrastive training can become costly for large datasets. Current GCN training runs on CPU; CUDA acceleration applies to pretrained feature extraction only.
- Model/data revisions and dependency versions are not fully pinned; online availability and dataset terms need checking. No external accuracy or novelty claim is made.
- Workflow succeeded despite a remaining Node.js 20 deprecation annotation for `actions/upload-artifact@v5`. The checkout and setup-python upgrades executed successfully; the annotation does not invalidate measured results.

### Verified v2 real-data run

The [original fashion workflow](../../actions/runs/47077966776) completed on Python 3.12. The five selected categories (150 items total) gave ACC/NMI/ARI/macro-F1 of 1.0 for every method across three seeds. This demonstrates end-to-end execution but **not** superiority: the easy subset has a ceiling effect. The original report is available via [run artifacts](../../actions/runs/47077966776/artifacts/15704712384) while retained. V3 adds corruption experiments specifically to test a more difficult condition.

---

## Earlier v2/v1 documentation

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

**Historical validation:** the local environment did not have model weights or external download access. The real-data GitHub Actions run subsequently succeeded; see the verified v2 run above.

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
