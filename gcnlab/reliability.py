"""Cross-view agreement gating for paired, nonnegative weighted KNN graphs.

The gate is a fixed unsupervised heuristic, not learned/calibrated reliability.
"""
import numpy as np
from scipy import sparse
from sklearn.preprocessing import normalize as l2
from gcnlab.graph import knn_graph


def agreement_graphs(views, k=10, floor=.2):
    """Return ordinary and gated graphs with identical candidate edges.

    For an edge in view v, compute cosine similarity and KNN support in
    the other view. Gate = floor + (1-floor)*sqrt(s)*(0.5+0.5*support).
    s = (1+cosine)/2; support is 1 if the edge also occurs in the
    other symmetric KNN graph. Floor preserves complementary evidence.
    """
    if len(views) != 2 or not 0 <= floor <= 1:
        raise ValueError('Expected two paired views and floor in [0,1].')
    x = [l2(np.asarray(v, dtype=np.float32)) for v in views]
    if len(x[0]) != len(x[1]):
        raise ValueError('Views must be aligned.')
    raw = [knn_graph(v, k, weighted=True) for v in x]
    gated = []
    for v in range(2):
        a = raw[v].tocoo()
        other = x[1-v]
        cos = np.einsum('ij,ij->i', other[a.row], other[a.col])
        s = np.clip((1+cos)/2, 0, 1)
        support = np.asarray(raw[1-v][a.row, a.col]).ravel() > 0
        gate = floor + (1-floor) * np.sqrt(s) * (.5+.5*support)
        g = sparse.csr_matrix((a.data * gate, (a.row,a.col)), shape=a.shape, dtype=np.float32)
        gated.append(g.maximum(g.T).tocsr())
    return raw, gated


def corrupt_text(views, kind, level, seed):
    """Corrupt the text feature view only; do not read labels.

    swap: permute a random fraction of rows by a nonzero cyclic shift.
    gaussian: add isotropic feature noise of expected L2 magnitude level.
    This simulates mismatched/noisy embeddings, not pixel or token noise.
    """
    if kind not in ('swap','gaussian') or not 0 <= level <= 1:
        raise ValueError('Invalid corruption or strength.')
    image, text = [l2(np.asarray(v, dtype=np.float32)) for v in views]
    rng = np.random.default_rng(seed)
    text = text.copy()
    if kind == 'swap':
        n = int(round(level * len(text)))
        if n == 1:
            n = 2
        if n >= 2:
            ids = rng.permutation(len(text))[:n]
            text[ids] = text[np.roll(ids, 1)].copy()
    elif level > 0:
        noise = rng.standard_normal(text.shape).astype(np.float32)
        text += noise * (level / np.sqrt(text.shape[1]))
    return [image, l2(text)]
