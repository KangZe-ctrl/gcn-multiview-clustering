import numpy as np
import torch
from gcnlab.graph import knn_graph, normalize
from gcnlab.model import MultiViewGCN, contrastive_loss
from gcnlab.evaluation import evaluate


def test_graph():
    x = np.arange(10, dtype=np.float32).reshape(-1, 1)
    a = knn_graph(x, 2, weighted=True)
    assert (a != a.T).nnz == 0
    assert np.all(a.diagonal() == 0)
    z = normalize(a).to_dense()
    assert torch.allclose(z, z.T) and torch.all(z.diag() > 0)


def test_model_and_gradient():
    x = torch.randn(8, 4)
    a = normalize(knn_graph(x.numpy(), 2))
    m = MultiViewGCN([4,4], 8, 3)
    u,v,h = m([x,x], [a,a], a)
    assert h.shape == (8,3)
    loss = contrastive_loss(u,v) + contrastive_loss(h,u)
    loss.backward()
    assert all(p.grad is not None and torch.isfinite(p.grad).all() for p in m.parameters())


def test_permutation_invariant_metrics():
    x = np.array([[0.,0.],[0.,.1],[10.,10.],[10.,10.1]])
    _, scores = evaluate(x, 2, 42, np.array([9,9,2,2]))
    assert scores['acc'] == scores['macro_f1'] == scores['ari'] == 1.0
