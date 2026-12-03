"""Quality-aware independent graph encoders and learned fusion weights.

Self-supervised quality scores distinguish extra synthetic corruption from the
observed input. They are relative proxies, not calibrated probabilities.
"""
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from scipy import sparse
from sklearn.preprocessing import normalize as l2
from gcnlab.graph import knn_graph, normalize
from gcnlab.improved import ResidualEncoder
from gcnlab.device import resolve_device


def view_info(x, k):
    x = l2(np.asarray(x, dtype=np.float32))
    present = np.linalg.norm(x, axis=1) > 1e-8
    a = knn_graph(x, k, weighted=True)
    mask = sparse.diags(present.astype(np.float32))
    a = (mask @ a @ mask).tocsr()
    a.eliminate_zeros()
    degree = np.asarray(a.sum(axis=1)).ravel()
    avg = a @ x / np.maximum(degree[:, None], 1e-8)
    cohesion = np.einsum('ij,ij->i', x, avg)
    center = x[present].mean(axis=0) if present.any() else np.zeros(x.shape[1], dtype=np.float32)
    background = x @ center
    features = np.column_stack([cohesion, background, cohesion-background,
                                np.minimum(degree/k, 2), present.astype(np.float32)]).astype(np.float32)
    return x, a, features, present


def graph_agreement(a, b):
    aa, bb = a.sign(), b.sign()
    intersection = np.asarray(aa.multiply(bb).sum(1)).ravel()
    union = np.asarray((aa+bb).sign().sum(1)).ravel()
    return (intersection / np.maximum(union, 1)).astype(np.float32)


def mask_weights(logits, present):
    # A missing view never contributes; when both are missing return zeros.
    weights = torch.softmax(logits.masked_fill(~present, -1e4), dim=1) * present
    return weights / weights.sum(1, keepdim=True).clamp_min(1e-8)


def weighted_concat(parts, weights):
    return torch.cat([F.normalize(p, dim=1) * weights[:,i:i+1].clamp_min(0).sqrt()
                      for i,p in enumerate(parts)], dim=1)


def fit_adaptive(views, k=10, epochs=100, seed=42, device='auto'):
    if len(views) != 2 or any(v.ndim != 2 or not v.shape[1] or not np.isfinite(v).all() for v in views):
        raise ValueError('Two finite feature matrices required.')
    n = len(views[0])
    if len(views[1]) != n or not 1 <= k < n or epochs < 1:
        raise ValueError('Invalid sample count, k or epochs.')
    dev = resolve_device(device)
    torch.manual_seed(seed)
    torch.set_num_threads(2)
    rng = np.random.default_rng(seed)
    info = [view_info(x,k) for x in views]
    x = [torch.from_numpy(i[0]).to(dev) for i in info]
    graphs = [normalize(i[1]).to(dev) for i in info]
    quality = torch.from_numpy(np.stack([i[2] for i in info],axis=1)).to(dev)
    present = torch.from_numpy(np.stack([i[3] for i in info],axis=1)).to(dev)
    agreement = torch.from_numpy(graph_agreement(info[0][1],info[1][1])).to(dev)

    # Train a shared quality head against artificially degraded inputs.
    # The observed data are only a relative reference, not verified clean labels.
    features, targets = [], []
    for observed, _, feat, valid in info:
        if not valid.any():
            continue
        features.append(feat[valid]); targets.append(np.ones(valid.sum(),dtype=np.float32))
        for strength in (.5,1.5):
            noisy = observed + rng.standard_normal(observed.shape).astype(np.float32)*(strength/np.sqrt(observed.shape[1]))
            noisy[~valid] = 0
            _,_,nf,_ = view_info(noisy,k)
            features.append(nf[valid]); targets.append(np.zeros(valid.sum(),dtype=np.float32))
    head = nn.Sequential(nn.Linear(5,16),nn.GELU(),nn.Linear(16,1)).to(dev)
    if features:
        qx = torch.from_numpy(np.concatenate(features)).to(dev)
        qy = torch.from_numpy(np.concatenate(targets)).to(dev)
        opt = torch.optim.AdamW(head.parameters(),lr=.01)
        for _ in range(max(10,min(epochs,60))):
            opt.zero_grad()
            qloss = F.binary_cross_entropy_with_logits(head(qx).squeeze(-1), qy)
            qloss.backward(); opt.step()
    with torch.no_grad():
        learned_score = head(quality).squeeze(-1) if features else torch.zeros_like(quality[:,:,0])
        # Local contrast prior helps avoid equating high global similarity with quality.
        prior = quality[:,:,2]
        logits = (learned_score + 2*prior).clamp(-5,5)
        weights = mask_weights(logits,present)
        equal = mask_weights(torch.zeros_like(logits),present)
    models = nn.ModuleList([ResidualEncoder(t.shape[1]) for t in x]).to(dev)
    opt = torch.optim.AdamW(models.parameters(),lr=.003,weight_decay=1e-4)
    history = []
    for _ in range(epochs):
        opt.zero_grad()
        enc = [m(t,g) for m,t,g in zip(models,x,graphs)]
        z = [e[0] for e in enc]
        rec = sum(((e[1]-t).square().sum(1)*present[:,i]).sum()/present[:,i].sum().clamp_min(1)
                  for i,(e,t) in enumerate(zip(enc,x)))
        both = present.all(1)
        confidence = agreement * both * (2*weights.min(1).values)
        alignment = ((1-(z[0]*z[1]).sum(1))*confidence).sum()/both.sum().clamp_min(1)
        smooth = sum(((v-torch.sparse.mm(g,v)).square().sum(1)*present[:,i]).sum()/present[:,i].sum().clamp_min(1)
                     for i,(v,g) in enumerate(zip(z,graphs)))
        variance = sum(F.relu(.1-v.std(0,unbiased=False)).mean() for v in z)
        loss = rec + .5*alignment + .1*smooth + variance
        loss.backward(); opt.step()
        history.append(float(loss.detach()))
    with torch.no_grad():
        z = [m(t,g)[0] for m,t,g in zip(models,x,graphs)]
        smooth = [F.normalize(.5*t+.5*torch.sparse.mm(g,t),dim=1) for t,g in zip(x,graphs)]
        def fused(w):
            return torch.cat([weighted_concat(smooth,w)*np.sqrt(.8),
                              weighted_concat(z,w)*np.sqrt(.2)],dim=1)
        result = {'adaptive_gcn':fused(weights), 'equal_readout':fused(equal),
                  'adaptive_smoothing':weighted_concat(smooth,weights),
                  'adaptive_raw':weighted_concat(x,weights),
                  'weights':weights, 'agreement':agreement}
    return {name:t.cpu().numpy() for name,t in result.items()},history
