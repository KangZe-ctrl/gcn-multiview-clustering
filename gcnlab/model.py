import torch
from torch import nn
from torch.nn import functional as F


class GCNLayer(nn.Module):
    def __init__(self, in_dim, out_dim):
        super().__init__()
        self.linear = nn.Linear(in_dim, out_dim, bias=False)
        self.bias = nn.Parameter(torch.zeros(out_dim))

    def forward(self, x, adj):
        return torch.sparse.mm(adj, self.linear(x)) + self.bias


class Encoder(nn.Module):
    def __init__(self, in_dim, hidden, out_dim):
        super().__init__()
        self.first = GCNLayer(in_dim, hidden)
        self.second = GCNLayer(hidden, out_dim)

    def forward(self, x, adj):
        return self.second(F.relu(self.first(x, adj)), adj)


def contrastive_loss(a, b, tau=0.2):
    """Symmetric cross-view InfoNCE: same row is the positive pair."""
    scores = F.normalize(a, dim=1) @ F.normalize(b, dim=1).T / tau
    target = torch.arange(len(a), device=a.device)
    return (F.cross_entropy(scores, target) + F.cross_entropy(scores.T, target)) / 2


class MultiViewGCN(nn.Module):
    def __init__(self, dims, hidden=64, embedding=16):
        super().__init__()
        self.encoders = nn.ModuleList(Encoder(d, hidden, embedding) for d in dims)
        self.fusion = GCNLayer(embedding, embedding)

    def forward(self, views, graphs, joint_graph):
        z1, z2 = [F.normalize(m(x, a), dim=1) for m, x, a in zip(self.encoders, views, graphs)]
        mean = (z1 + z2) / 2
        # Shared fusion head stays in the computational graph during training.
        h = F.normalize(mean + self.fusion(mean, joint_graph), dim=1)
        return z1, z2, h
