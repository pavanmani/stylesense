"""Phase 6: the combined recommender used by the app and by the evaluation.

Two questions for one query product:
    similar_items(query)  -> "Looks like this": nearest neighbours of the CNN embedding
    goes_with(article_id) -> "Goes with this": bought together (rules) + collaborative filtering

`query` may be an article_id from the catalogue or a PIL image (an uploaded photo).
Everything heavy is precomputed in artifacts/; per query we do one CNN pass (uploads only),
one nearest-neighbour search and two table lookups.
"""
from functools import cached_property

import numpy as np
import pandas as pd
import joblib
from sklearn.preprocessing import normalize

import config as C
import data as D


def neighbour_table(E: np.ndarray, n=50, batch=2000):
    """Top-n cosine neighbours of every row of E (the row itself excluded)."""
    En = normalize(E).astype(np.float32)
    idx = np.zeros((len(En), n), np.int32)
    sim = np.zeros((len(En), n), np.float32)
    for s in range(0, len(En), batch):
        S = En[s:s + batch] @ En.T
        for r in range(S.shape[0]):
            S[r, s + r] = -1
        top = np.argpartition(-S, n, axis=1)[:, :n]
        vals = np.take_along_axis(S, top, axis=1)
        order = np.argsort(-vals, axis=1)
        idx[s:s + batch] = np.take_along_axis(top, order, axis=1)
        sim[s:s + batch] = np.take_along_axis(vals, order, axis=1)
    return idx, sim


def padded_table(co: pd.DataFrame, n_items: int, value="confidence", width=20):
    """Turn the long 'bought together' table into fixed-width (idx, score) arrays."""
    idx = np.full((n_items, width), -1, np.int32)
    val = np.zeros((n_items, width), np.float32)
    for item, g in co.groupby("item"):
        g = g.head(width)
        idx[item, :len(g)] = g["other"].to_numpy()
        val[item, :len(g)] = g[value].to_numpy()
    return idx, val


def score_from_neighbours(items, idx, sim, last_n=5, decay=0.1):
    """Sum of neighbour scores over a customer's recent items (most recent first)."""
    scores = {}
    for rank, i in enumerate(items[:last_n]):
        w = 1.0 / (1 + decay * rank)
        for j, s in zip(idx[i], sim[i]):
            if j >= 0 and s > 0:
                scores[int(j)] = scores.get(int(j), 0.0) + w * float(s)
    return scores


def top_k(scores: dict, k, fallback=(), exclude=()):
    ranked = [j for j, _ in sorted(scores.items(), key=lambda x: -x[1]) if j not in exclude][:k]
    return ranked + [j for j in fallback if j not in ranked and j not in exclude][: k - len(ranked)]


def blend(a: dict, b: dict, alpha: float):
    """alpha * a + (1 - alpha) * b after scaling each to a maximum of 1."""
    ma, mb = max(a.values(), default=1) or 1, max(b.values(), default=1) or 1
    keys = set(a) | set(b)
    return {k: alpha * a.get(k, 0) / ma + (1 - alpha) * b.get(k, 0) / mb for k in keys}


VISUAL_FILES = {"pretrained": ("embeddings_pca.npy", "pca_model.joblib"),
                "finetuned": ("embeddings_pca_ft.npy", "pca_model_ft.joblib")}


def available_variants():
    """Image models whose artifacts exist ('finetuned' only after src/finetune.py + notebook 08)."""
    return [v for v, (e, m) in VISUAL_FILES.items() if (C.ARTIFACTS / e).exists() and (C.ARTIFACTS / m).exists()]


class StyleSense:
    """Loads the saved artifacts once and answers queries.

    variant: which image model powers "looks like this": 'pretrained' (ImageNet ResNet-50)
    or 'finetuned' (layer4 re-trained on H&M photos). Everything else is shared."""

    def __init__(self, variant="pretrained"):
        self.variant = variant
        self.arts = D.articles()
        self.ids = D.article_index()

    # ---------------------------------------------------------------- artifacts
    @cached_property
    def emb(self):
        return normalize(np.load(C.ARTIFACTS / VISUAL_FILES[self.variant][0])).astype(np.float32)

    @cached_property
    def pca_model(self):
        return joblib.load(C.ARTIFACTS / VISUAL_FILES[self.variant][1])

    @cached_property
    def bought_together(self):
        return pd.read_parquet(C.ARTIFACTS / "bought_together.parquet")

    @cached_property
    def cf_table(self):
        return (np.load(C.ARTIFACTS / "cf_item_neighbours_idx.npy"),
                np.load(C.ARTIFACTS / "cf_item_neighbours_sim.npy").astype(np.float32))

    @cached_property
    def clusters(self):
        lab = pd.read_csv(C.ARTIFACTS / "visual_clusters.csv", dtype={"article_id": str})
        names = pd.read_csv(C.ARTIFACTS / "visual_cluster_names.csv").set_index("cluster")["name"]
        return lab["kmeans"].to_numpy(), names

    @cached_property
    def tsne(self):
        return np.load(C.ARTIFACTS / "tsne_2d.npy")

    # ---------------------------------------------------------------- helpers
    def embed_query(self, query):
        """Catalogue article -> stored vector; PIL image -> CNN -> the same PCA."""
        if isinstance(query, str):
            return self.emb[self.ids.get_loc(query)]
        import features  # torch is only needed for uploaded photos
        f = features.embed_images([query], self.variant)
        z = self.pca_model["pca"].transform(f)
        return normalize(z)[0].astype(np.float32)

    def _frame(self, items, scores, label):
        df = self.arts.loc[items, ["article_id", "prod_name", "product_type_name", "colour_group_name", "section"]].copy()
        df[label] = np.round(scores, 3)
        return df.reset_index(drop=True)

    # ---------------------------------------------------------------- the two rows
    def _section_mask(self, sims, section):
        """Set the score of every article outside `section` ('Men' / 'Women') to -inf; None keeps all."""
        if section in ("Men", "Women"):
            sims = np.where(self.arts["section"].to_numpy() == section, sims, -np.inf)
        return sims

    def similar_items(self, query, k=8, section=None):
        """'Looks like this': cosine nearest neighbours of the image embedding.
        section: 'Men' / 'Women' keeps only that side of the catalogue (default: both)."""
        q = self.embed_query(query)
        sims = self._section_mask(self.emb @ q, section)
        if isinstance(query, str):
            sims[self.ids.get_loc(query)] = -np.inf          # don't return the query itself
        top = np.argsort(-sims)[:k]
        return self._frame(top, sims[top], "visual_similarity")

    def goes_with(self, article_id, k=8, exclude=(), prefer_complements=True):
        """'Goes with this': items bought in the same baskets (ranked by lift), then
        customers-who-bought-this-also-bought (item-item CF) to fill the list.

        prefer_complements: list items of a different product type first (a bikini top
        suggests bottoms before other tops), keeping the lift order within each group."""
        i = self.ids.get_loc(article_id)
        code = self.arts.loc[i, "product_code"]
        skip = set(exclude) | {i} | set(np.where(self.arts["product_code"].to_numpy() == code)[0])
        rows = []
        bt = self.bought_together
        for r in bt[bt["item"] == i].itertuples():
            if r.other not in skip:
                rows.append((r.other, "bought together", r.lift, r.confidence)); skip.add(r.other)
        idx, sim = self.cf_table
        for j, s in zip(idx[i], sim[i]):
            if len(rows) >= 2 * k:
                break
            if j not in skip and s > 0:
                rows.append((int(j), "also bought (CF)", np.nan, float(s))); skip.add(int(j))
        if prefer_complements:
            types = self.arts["product_type_name"].to_numpy()
            rows = sorted(rows, key=lambda r: types[r[0]] == types[i])     # stable sort
        rows = rows[:k]
        if not rows:
            return self._frame([], [], "score").assign(source=[])
        items = [r[0] for r in rows]
        df = self.arts.loc[items, ["article_id", "prod_name", "product_type_name", "colour_group_name", "section"]].reset_index(drop=True)
        df["source"] = [r[1] for r in rows]
        df["lift"] = np.round([r[2] for r in rows], 1)
        df["score"] = np.round([r[3] for r in rows], 3)
        return df

    def hybrid(self, article_id, alpha=0.5, k=8, section=None):
        """Weighted blend: alpha * visual similarity + (1 - alpha) * co-purchase (CF) similarity."""
        i = self.ids.get_loc(article_id)
        vis = self._section_mask(self.emb @ self.emb[i], section)
        vis_top = [j for j in np.argsort(-vis)[:101] if j != i and np.isfinite(vis[j])][:100]
        a = {int(j): float(vis[j]) for j in vis_top}
        idx, sim = self.cf_table
        keep = (self.arts["section"].to_numpy() == section) if section in ("Men", "Women") else None
        b = {int(j): float(s) for j, s in zip(idx[i], sim[i]) if s > 0 and (keep is None or keep[j])}
        sc = blend(a, b, alpha)
        sc.pop(i, None)
        items = top_k(sc, k)
        return self._frame(items, [sc[j] for j in items], "hybrid_score")

    def cluster_of(self, article_id):
        labels, names = self.clusters
        c = int(labels[self.ids.get_loc(article_id)])
        return c, names.get(c, str(c))

    def nearest_cluster(self, vec):
        """For an uploaded photo: the cluster of its nearest catalogue article."""
        j = int(np.argmax(self.emb @ vec))
        return self.cluster_of(self.arts.loc[j, "article_id"])
