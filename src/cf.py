"""Phase 5d: collaborative filtering (item-item neighbourhood and SVD latent factors)."""
import numpy as np
import scipy.sparse as sp
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize

import config as C


def item_neighbours(R: sp.csr_matrix, n_neighbours=50, batch=2000):
    """Cosine similarity between item columns of the user-item matrix R.

    Returns (idx, sim): for each item, its n_neighbours most similar other items.
    Computed in batches so the full item x item matrix is never held at once.
    """
    Xn = normalize(R.T.tocsr().astype(np.float32), axis=1)     # items x users, unit rows
    n = Xn.shape[0]
    idx = np.zeros((n, n_neighbours), dtype=np.int32)
    sim = np.zeros((n, n_neighbours), dtype=np.float32)
    for s in range(0, n, batch):
        block = (Xn[s:s + batch] @ Xn.T).toarray()
        for r in range(block.shape[0]):
            block[r, s + r] = -1.0                              # drop the item itself
        top = np.argpartition(-block, n_neighbours, axis=1)[:, :n_neighbours]
        vals = np.take_along_axis(block, top, axis=1)
        order = np.argsort(-vals, axis=1)
        idx[s:s + batch] = np.take_along_axis(top, order, axis=1)
        sim[s:s + batch] = np.take_along_axis(vals, order, axis=1)
    return idx, sim


def recommend_item_item(history: dict, idx, sim, k=12, exclude_seen=False):
    """Score candidates by summed similarity to the items a customer bought.

    history: customer -> list of item_idx (most recent first); recent items weigh more.
    """
    out = {}
    for u, items in history.items():
        scores = {}
        for rank, i in enumerate(items[:20]):
            w = 1.0 / (1 + 0.1 * rank)                          # gentle recency weight
            for j, s in zip(idx[i], sim[i]):
                if s > 0:
                    scores[j] = scores.get(j, 0.0) + w * s
        if exclude_seen:
            for i in items:
                scores.pop(i, None)
        out[u] = [int(j) for j, _ in sorted(scores.items(), key=lambda x: -x[1])[:k]]
    return out


def fit_svd(R: sp.csr_matrix, n_components=50):
    """Truncated SVD of the user-item matrix: R ~ U S V^T (Unit 3 + Unit 4 together)."""
    svd = TruncatedSVD(n_components=n_components, random_state=C.SEED)
    U = svd.fit_transform(R)               # users x f  (already multiplied by S)
    V = svd.components_                    # f x items
    return svd, U.astype(np.float32), V.astype(np.float32)


def recommend_svd(users, U, V, k=12, batch=2000):
    """Rank every item by the reconstructed score U[u] . V for each customer."""
    users = list(users)
    out = {}
    for s in range(0, len(users), batch):
        ub = users[s:s + batch]
        scores = U[ub] @ V
        top = np.argpartition(-scores, k, axis=1)[:, :k]
        order = np.argsort(-np.take_along_axis(scores, top, axis=1), axis=1)
        top = np.take_along_axis(top, order, axis=1)
        out.update({u: t.tolist() for u, t in zip(ub, top)})
    return out
