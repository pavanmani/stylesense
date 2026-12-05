"""Phase 4 helpers: clustering sweeps, k-distance knee, cluster naming."""
import time

import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score

import config as C


def kmeans_sweep(X, ks, sample=4000, n_init=4):
    """WCSS (inertia) and silhouette for each k. Silhouette uses a fixed random sample
    because the exact score needs all pairwise distances (8,000^2)."""
    rng = np.random.default_rng(C.SEED)
    idx = rng.choice(len(X), min(sample, len(X)), replace=False)
    rows = []
    for k in ks:
        t = time.time()
        km = KMeans(k, n_init=n_init, random_state=C.SEED).fit(X)
        rows.append({"k": k, "wcss": km.inertia_, "silhouette": silhouette_score(X[idx], km.labels_[idx]),
                     "fit_s": time.time() - t})
    return pd.DataFrame(rows)


def knee(y):
    """Index of the point furthest from the straight line joining the first and last
    points of a sorted curve (a simple, assumption-free elbow/knee rule)."""
    y = np.asarray(y, dtype=float)
    x = np.linspace(0, 1, len(y))
    yn = (y - y.min()) / (y.max() - y.min() + 1e-12)
    # distance of each point to the chord from (0, yn0) to (1, yn_end)
    d = np.abs((yn[-1] - yn[0]) * x - (yn - yn[0]))
    return int(np.argmax(d))


def name_clusters(labels, articles: pd.DataFrame):
    """Short readable name per cluster: dominant look (print or colour) + dominant product type."""
    df = articles.assign(cluster=labels)
    rows = []
    for c, g in df.groupby("cluster"):
        if c == -1:
            rows.append({"cluster": c, "name": "noise / unusual", "size": len(g)})
            continue
        pt = g["product_type_name"].value_counts(normalize=True)
        col = g["perceived_colour_master_name"].value_counts(normalize=True)
        look = g["graphical_appearance_name"].value_counts(normalize=True)
        not_solid = 1 - look.get("Solid", 0.0)
        if col.iloc[0] >= 0.4:              # 40%+ share one colour: say "mostly", it is not all of them
            colour = f"Mostly {col.index[0].lower()}"
        elif not_solid >= 0.6:
            colour = "Patterned"            # prints, stripes, checks etc. dominate
        else:
            colour = "Mixed colours"
        ptype = pt.index[0] if pt.iloc[0] >= 0.4 else f"{pt.index[0]} / {pt.index[1]}"
        rows.append({"cluster": c, "name": f"{colour} · {ptype}", "size": len(g),
                     "top_type_share": round(pt.iloc[0], 2), "top_colour_share": round(col.iloc[0], 2)})
    return pd.DataFrame(rows)
