import numpy as np
import torch
from scipy import sparse
from sklearn.neighbors import NearestNeighbors


def knn_graph(x, k=10, weighted=False):
    """Symmetric union-KNN graph, without self-loops. Optional RBF weights."""
    n = len(x)
    if not 1 <= k < n:
        raise ValueError('Require 1 <= k < number of samples.')
    nn = NearestNeighbors(n_neighbors=k + 1).fit(x)
    distances, indices = nn.kneighbors(x)
    rows, cols, ds = [], [], []
    for i, (di, ii) in enumerate(zip(distances, indices)):
        keep = ii != i
        rows.extend([i] * k)
        cols.extend(ii[keep][:k])
        ds.extend(di[keep][:k])
    ds = np.asarray(ds)
    scale = max(float(np.median(ds)), 1e-8)
    values = np.exp(-0.5 * (ds / scale)**2) if weighted else np.ones(len(ds))
    a = sparse.csr_matrix((values, (rows, cols)), shape=(n, n), dtype=np.float32)
    return a.maximum(a.T).tocsr()


def normalize(a):
    """D^-1/2 (A+I) D^-1/2, returned as a sparse PyTorch tensor."""
    a = a + sparse.eye(a.shape[0], dtype=np.float32, format='csr')
    d = np.asarray(a.sum(axis=1)).ravel() ** -0.5
    a = (sparse.diags(d) @ a @ sparse.diags(d)).tocoo()
    indices = torch.from_numpy(np.stack([a.row, a.col]).astype(np.int64))
    return torch.sparse_coo_tensor(indices, torch.from_numpy(a.data.astype(np.float32)), a.shape).coalesce()
