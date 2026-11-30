"""Phase 8: score every recommender on the same held-out test weeks.

All models are fitted on the training period only (tuned earlier on the validation week),
then each recommends 12 articles to every customer who bought something in the test period.
Lists shorter than 12 are filled with recent best sellers, so every model is judged on 12 items.

Writes outputs/results/recommender_comparison.csv and outputs/plots/recommender_comparison.png.
Usage:  python src/run_eval.py
"""
import json
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import config as C  # noqa: E402
import data as D  # noqa: E402
import metrics as M  # noqa: E402
import popularity as P  # noqa: E402
import segments as S  # noqa: E402
import cf  # noqa: E402
import recommend as RC  # noqa: E402


def history(tx):
    return (tx.sort_values("t_dat", ascending=False).drop_duplicates(["customer_idx", "item_idx"])
              .groupby("customer_idx")["item_idx"].apply(list).to_dict())


def from_tables(hist, users, tables, fallback, k):
    """tables: list of (idx, sim, weight) neighbour tables blended per customer."""
    out = {}
    for u in users:
        items = hist.get(u, [])
        total = {}
        for idx, sim, w in tables:
            sc = RC.score_from_neighbours(items, idx, sim)
            m = max(sc.values(), default=1) or 1
            for j, s in sc.items():
                total[j] = total.get(j, 0) + w * s / m
        out[u] = RC.top_k(total, k, fallback)
    return out


def tune_hybrid(vis_tab, k):
    """Choose the visual/CF blend weight on the validation week (fit period only)."""
    fit, valid = D.fit_valid()
    truth = D.ground_truth(valid)
    hist = history(fit)
    users = [u for u in truth if u in hist]
    idx, sim = cf.item_neighbours(D.user_item_matrix(fit), n_neighbours=50)
    fb = P.top_items(fit, k, last_days=7)
    rows = []
    for a in [0.0, 0.1, 0.25, 0.5, 0.75, 1.0]:
        recs = from_tables(hist, users, [(vis_tab[0], vis_tab[1], a), (idx, sim, 1 - a)], fb, k)
        rows.append({"alpha_visual": a, "map@12": M.map_at_k(recs, {u: truth[u] for u in users}, k)})
    df = pd.DataFrame(rows)
    df.to_csv(C.RESULTS / "hybrid_alpha_tuning.csv", index=False)
    return float(df.loc[df["map@12"].idxmax(), "alpha_visual"]), df


def main():
    k = C.TOP_K
    t0 = time.time()
    arts, tr = D.articles(), D.train()
    truth = D.ground_truth(D.test())
    users = list(truth)
    hist = history(tr)
    n_items = len(arts)
    log = lambda m: print(f"[{time.time() - t0:5.0f}s] {m}", flush=True)  # noqa: E731
    log(f"{len(users):,} test customers, {n_items:,} articles")

    pop_cfg = json.loads((C.ARTIFACTS / "popularity_config.json").read_text())
    cf_cfg = json.loads((C.ARTIFACTS / "cf_config.json").read_text())
    days = pop_cfg.get("best_window_days")
    fallback = P.top_items(tr, k, last_days=7)

    vis_tab = RC.neighbour_table(np.load(C.ARTIFACTS / "embeddings_pca.npy"), n=50)
    np.save(C.ARTIFACTS / "visual_neighbours_idx.npy", vis_tab[0])
    np.save(C.ARTIFACTS / "visual_neighbours_sim.npy", vis_tab[1].astype(np.float16))
    alpha, _ = tune_hybrid(vis_tab, k)
    log(f"hybrid weight on visual similarity (validation-tuned): {alpha}")

    recs = {}
    recs["Popularity (all training weeks)"] = P.recommend_same(users, P.top_items(tr, k))
    recs[f"Popularity (last {days} days)" if days else "Popularity (tuned window)"] = \
        P.recommend_same(users, P.top_items(tr, k, last_days=days))
    recs["Repurchase (own recent items)"] = P.recommend_repurchase(tr, users, fallback, k)

    # fair baseline: each customer gets the recent best sellers of their own side of the catalogue
    art_sec = arts["section"].to_numpy()
    own = {sec: P.top_items(tr[art_sec[tr["item_idx"].to_numpy()] == sec], k, last_days=days or 7)
           for sec in ("Men", "Women")}
    cust_sec = D.customer_section()
    recs["Popularity (own section)"] = {u: own[cust_sec.get(u, "Women")] for u in users}

    seg = pd.read_csv(C.ARTIFACTS / "customer_segments.csv", index_col=0)["segment"]
    seg_items = S.segment_popularity(tr, seg, k, last_days=7)
    recs["Segment popularity (K-Means)"] = {u: seg_items[seg.get(u, 0)] for u in users}
    log("baselines done")

    R = D.user_item_matrix(tr)
    idx, sim = cf.item_neighbours(R, n_neighbours=int(cf_cfg["neighbours"]))
    recs["Item-item CF"] = {u: RC.top_k(s, k, fallback) for u, s in
                            ((u, RC.score_from_neighbours(hist.get(u, []), idx, sim, last_n=20)) for u in users)}
    _, U, V = cf.fit_svd(R, n_components=int(cf_cfg["factors"]))
    recs["SVD CF (latent factors)"] = cf.recommend_svd(users, U, V, k)
    log("collaborative filtering done")

    co = pd.read_parquet(C.ARTIFACTS / "bought_together.parquet")
    bt = RC.padded_table(co, n_items, "confidence")
    recs["Bought together (rules)"] = from_tables(hist, users, [(bt[0], bt[1], 1.0)], fallback, k)
    recs["Visual similarity (CNN)"] = from_tables(hist, users, [(vis_tab[0], vis_tab[1], 1.0)], fallback, k)
    ft = C.ARTIFACTS / "embeddings_pca_ft.npy"
    if ft.exists() and np.load(ft, mmap_mode="r").shape[0] == n_items:   # extension: fine-tuned image model (skipped if from an older sample)
        ft_tab = RC.neighbour_table(np.load(ft), n=50)
        recs["Visual similarity (fine-tuned CNN)"] = from_tables(hist, users, [(ft_tab[0], ft_tab[1], 1.0)], fallback, k)
    cf50 = cf.item_neighbours(R, n_neighbours=50)
    recs[f"Hybrid (visual {alpha:g} + CF {1 - alpha:g})"] = from_tables(
        hist, users, [(vis_tab[0], vis_tab[1], alpha), (cf50[0], cf50[1], 1 - alpha)], fallback, k)
    log("content and hybrid done")

    i2v = C.ARTIFACTS / "item2vec.npy"
    if i2v.exists():
        vecs = np.load(i2v).astype(np.float32)
        out = {}
        for u in users:
            items = hist.get(u, [])
            if not items:
                out[u] = fallback
                continue
            sc = vecs @ vecs[items[:5]].mean(axis=0)
            out[u] = np.argsort(-sc)[:k].tolist()
        recs["item2vec (stretch)"] = out

    rows = [M.evaluate(name, r, truth, n_items, k) for name, r in recs.items()]
    df = pd.DataFrame(rows).sort_values(f"map@{k}", ascending=False)
    df.to_csv(C.RESULTS / "recommender_comparison.csv", index=False)

    # the same scores for men's shoppers and women's shoppers separately, so neither side hides behind the other
    by = []
    for sec in ("Men", "Women"):
        group = [u for u in users if cust_sec.get(u) == sec]
        gt = {u: truth[u] for u in group}
        for name, r in recs.items():
            by.append({"shoppers": sec, "n_customers": len(group),
                       **M.evaluate(name, {u: r[u] for u in group}, gt, n_items, k)})
    by = pd.DataFrame(by).sort_values(["shoppers", f"map@{k}"], ascending=[True, False])
    by.to_csv(C.RESULTS / "recommender_comparison_by_section.csv", index=False)
    log("metrics written")
    print(df.round(4).to_string(index=False))

    import matplotlib
    matplotlib.use("Agg")
    import viz
    import matplotlib.pyplot as plt
    fig, ax = plt.subplots(1, 2, figsize=(13, 4.8), sharey=True)
    d = df.iloc[::-1]
    ax[0].barh(d["model"], d[f"map@{k}"], color="#4C72B0"); ax[0].set_title(f"MAP@{k} (test weeks)")
    ax[1].barh(d["model"], d["coverage"], color="#55A868"); ax[1].set_title("Catalogue coverage")
    fig.tight_layout(); viz.save(fig, "recommender_comparison")

    piv = by.pivot(index="model", columns="shoppers", values=f"map@{k}").loc[d["model"]]
    fig, ax = plt.subplots(figsize=(8, 5.5))
    y = np.arange(len(piv))
    ax.barh(y - 0.2, piv["Men"], 0.4, label="Men's shoppers", color="#4C72B0")
    ax.barh(y + 0.2, piv["Women"], 0.4, label="Women's shoppers", color="#DD8452")
    ax.set_yticks(y); ax.set_yticklabels(piv.index); ax.set_title(f"MAP@{k} by shopper group (test weeks)")
    ax.legend(); fig.tight_layout(); viz.save(fig, "recommender_comparison_by_section")


if __name__ == "__main__":
    main()
