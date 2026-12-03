import numpy as np
from scipy.optimize import linear_sum_assignment
from sklearn.cluster import KMeans
from sklearn.metrics import normalized_mutual_info_score, adjusted_rand_score, f1_score, silhouette_score


def evaluate(x, k, seed, y=None):
    pred = KMeans(n_clusters=k, n_init=20, random_state=seed).fit_predict(x)
    scores = {}
    if 1 < len(np.unique(pred)) < len(pred):
        scores['silhouette'] = float(silhouette_score(x, pred))
    if y is not None:
        labels, true = np.unique(y, return_inverse=True)
        _, p = np.unique(pred, return_inverse=True)
        table = np.zeros((len(labels), len(np.unique(p))), dtype=int)
        np.add.at(table, (true, p), 1)
        r, c = linear_sum_assignment(-table)
        mapped = np.full(len(p), -1, dtype=int)
        for i, j in zip(r, c):
            mapped[p == j] = i
        scores.update(acc=float(table[r, c].sum() / len(y)),
                      nmi=float(normalized_mutual_info_score(true, p)),
                      ari=float(adjusted_rand_score(true, p)),
                      macro_f1=float(f1_score(true, mapped, labels=np.arange(len(labels)), average='macro', zero_division=0)))
    return pred, scores
