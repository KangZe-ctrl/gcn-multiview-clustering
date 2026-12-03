import numpy as np
from sklearn.preprocessing import StandardScaler


def synthetic(seed=42, n=360, clusters=3):
    """Paired noisy views of shared latent Gaussian clusters."""
    rng = np.random.default_rng(seed)
    y = np.arange(n) % clusters
    rng.shuffle(y)
    centers = rng.normal(size=(clusters, 5)) * 1.4
    latent = centers[y] + rng.normal(size=(n, 5)) * 1.0
    views = [latent @ rng.normal(size=(5, d)) + rng.normal(size=(n, d)) * 2.0
             for d in (16, 12)]
    return views, y


def load_data(path=None, seed=42):
    if path is None:
        views, y = synthetic(seed=seed)
    else:
        with np.load(path, allow_pickle=False) as f:
            views = [f['x1'], f['x2']]
            y = f['y'] if 'y' in f else None
    if any(x.ndim != 2 or not np.isfinite(x).all() or x.shape[1] == 0 for x in views):
        raise ValueError('Views must be finite, nonempty 2D feature matrices.')
    if len(views[0]) != len(views[1]) or len(views[0]) < 3:
        raise ValueError('Views must have identical sample order and at least three rows.')
    if y is not None and (y.ndim != 1 or len(y) != len(views[0])):
        raise ValueError('Labels must be a one-dimensional array aligned with views.')
    return [StandardScaler().fit_transform(x).astype(np.float32) for x in views], y
