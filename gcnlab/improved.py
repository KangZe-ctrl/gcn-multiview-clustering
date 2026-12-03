"""Residual graph representation learning with neighborhood consistency."""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from sklearn.preprocessing import normalize as l2
from gcnlab.graph import knn_graph, normalize
from gcnlab.model import GCNLayer
from gcnlab.device import resolve_device


class ResidualEncoder(nn.Module):
    def __init__(self, d, hidden=128, dim=32):
        super().__init__()
        self.input = nn.Linear(d, hidden)
        self.gcn = GCNLayer(hidden, hidden)
        self.output = nn.Linear(hidden, dim)
        self.decoder = nn.Linear(dim, d)

    def forward(self, x, graph):
        h = F.gelu(self.input(x))
        z = self.output(h + .5 * F.gelu(self.gcn(h, graph)))
        return F.normalize(z, dim=1), self.decoder(z)


def fit_residual(views, seed=42, k=10, epochs=100, raw_graphs=None, device='cpu'):
    """No labels or cluster assignments are used during representation training."""
    device = resolve_device(device)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    views = [l2(np.asarray(x, dtype=np.float32)) for x in views]
    xs = [torch.from_numpy(x).to(device) for x in views]
    raw = [knn_graph(x, k, weighted=True) for x in views] if raw_graphs is None else raw_graphs
    graphs = [normalize(a).to(device) for a in raw]
    joint = normalize((raw[0] + raw[1]) * .5).to(device)
    models = nn.ModuleList([ResidualEncoder(x.shape[1]) for x in xs]).to(device)
    opt = torch.optim.AdamW(models.parameters(), lr=.003, weight_decay=1e-4)
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        (a, ra), (b, rb) = [m(x, g) for m, x, g in zip(models, xs, graphs)]
        reconstruction = sum(F.mse_loss(r, x) * x.shape[1] for r, x in zip((ra, rb), xs))
        alignment = (1 - (a * b).sum(1)).mean()
        z = F.normalize((a + b) / 2, dim=1)
        smooth = F.mse_loss(z, torch.sparse.mm(joint, z)) * z.shape[1]
        variance = F.relu(.1 - z.std(dim=0, unbiased=False)).mean()
        loss = reconstruction + .5 * alignment + .1 * smooth + variance
        loss.backward()
        opt.step()
        history.append(float(loss.detach()))
    with torch.no_grad():
        a, b = [m(x, g)[0] for m, x, g in zip(models, xs, graphs)]
        raw_x = F.normalize(torch.cat(xs, dim=1), dim=1)
        # Retain original feature directions; graph propagation can denoise them.
        smoothed = F.normalize(.5 * raw_x + .5 * torch.sparse.mm(joint, raw_x), dim=1)
        learned = F.normalize((a + b) / 2, dim=1)
        fused = torch.cat([smoothed * np.sqrt(.8), learned * np.sqrt(.2)], dim=1)
    return fused.cpu().numpy(), smoothed.cpu().numpy(), history
