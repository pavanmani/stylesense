"""Phase 5b: customer segmentation with K-Means on behaviour features."""
import numpy as np
import pandas as pd
from sklearn.cluster import KMeans
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler

import config as C


def customer_features(tx: pd.DataFrame, customers: pd.DataFrame, articles: pd.DataFrame) -> pd.DataFrame:
    """One row per customer: recency, frequency, monetary (RFM) plus basket and mix features."""
    end = tx["t_dat"].max()
    g = tx.groupby("customer_idx")
    feats = pd.DataFrame({
        "recency_days": (end - g["t_dat"].max()).dt.days,
        "frequency_baskets": g["t_dat"].nunique(),
        "items_bought": g.size(),
        "monetary": g["price"].sum(),
        "avg_price": g["price"].mean(),
        "online_share": g["sales_channel_id"].apply(lambda s: (s == 2).mean()),
    })
    feats["avg_basket_size"] = feats["items_bought"] / feats["frequency_baskets"]
    # which side of the catalogue they shop (1 = only men's items, 0 = only women's)
    is_men = (articles["section"].to_numpy()[tx["item_idx"].to_numpy()] == "Men")
    feats["share_menswear"] = pd.Series(is_men, index=tx.index).groupby(tx["customer_idx"]).mean()

    # share of items per product group (what they buy, not just how much)
    grp = articles["product_group_name"].to_numpy()[tx["item_idx"].to_numpy()]
    mix = pd.crosstab(tx["customer_idx"], grp, normalize="index")
    mix.columns = [f"share_{c.lower().replace(' ', '_').replace('/', '_')}" for c in mix.columns]
    # keep the groups that matter; tiny groups add noise
    mix = mix.loc[:, mix.mean() > 0.02]

    feats = feats.join(mix).join(customers.set_index("customer_idx")[["age"]])
    feats["age"] = feats["age"].fillna(feats["age"].median())
    return feats


def scale(feats: pd.DataFrame):
    X = feats.copy()
    for col in ["monetary", "items_bought", "frequency_baskets"]:
        X[col] = np.log1p(X[col])          # heavy right tails
    scaler = StandardScaler().fit(X)
    return scaler.transform(X), scaler


def sweep_k(X, ks=range(2, 13), sample=10_000):
    rows = []
    rng = np.random.default_rng(C.SEED)
    idx = rng.choice(len(X), min(sample, len(X)), replace=False)
    for k in ks:
        km = KMeans(k, n_init=10, random_state=C.SEED).fit(X)
        rows.append({"k": k, "wcss": km.inertia_,
                     "silhouette": silhouette_score(X[idx], km.labels_[idx])})
    return pd.DataFrame(rows)


def segment_popularity(tx: pd.DataFrame, labels: pd.Series, k=12, last_days=7):
    """Top items within each segment over the last `last_days` days of tx."""
    recent = tx[tx["t_dat"] > tx["t_dat"].max() - pd.Timedelta(days=last_days)]
    recent = recent.assign(segment=recent["customer_idx"].map(labels))
    return (recent.groupby("segment")["item_idx"]
            .apply(lambda s: s.value_counts().head(k).index.tolist()).to_dict())


# ---------------------------------------------------------------- readable names (used by the app)
CATEGORY_LABELS = {
    "share_accessories": "Accessories",
    "share_garment_lower_body": "Bottoms",
    "share_garment_upper_body": "Tops",
    "share_socks_&_tights": "Socks & tights",
    "share_swimwear": "Swimwear",
    "share_underwear": "Underwear",
    "share_garment_full_body": "Dresses & full-body",
    "share_menswear": "Men's items",
}


def _category(col: str) -> str:
    return CATEGORY_LABELS.get(col, col.removeprefix("share_").replace("_", " ").capitalize())


def segment_names(profiles: pd.DataFrame) -> dict:
    """Name each segment from its profile (one row per segment, as in segment_profiles.csv).

    Rules, in order: a segment buying at least twice the median number of items is
    'Frequent big-basket shoppers'; otherwise a product category with >= 40 % of its
    items names it ('Tops buyers'); otherwise 'Mixed-basket shoppers'."""
    prof = profiles.set_index("segment") if "segment" in profiles else profiles
    shares = prof[[c for c in prof.columns if c.startswith("share_")]]
    heavy = prof["items_bought"] >= 2 * prof["items_bought"].median()
    names = {}
    for s in prof.index:
        cats = shares.drop(columns=["share_menswear"], errors="ignore")
        top = cats.loc[s].idxmax()
        men = prof.loc[s, "share_menswear"] if "share_menswear" in prof else None
        side = "" if men is None else "Men's " if men >= 0.7 else "Women's " if men <= 0.3 else ""   # in between: both
        if heavy[s]:
            name = f"{side}frequent big-basket shoppers"
        elif cats.loc[s, top] >= 0.4:
            name = f"{side}{_category(top).lower()} buyers"
        else:
            name = f"{side}mixed-basket shoppers"
        name = name[0].upper() + name[1:]
        names[int(s)] = name if name not in names.values() else f"{name} ({s})"
    return names


def segment_blurb(profiles: pd.DataFrame, segment: int) -> str:
    """One plain-language line describing a segment."""
    prof = profiles.set_index("segment") if "segment" in profiles else profiles
    r = prof.loc[segment]
    shares = r[[c for c in prof.columns if c.startswith("share_") and c != "share_menswear"]]
    top = shares.idxmax()
    side = f"{r['share_menswear']:.0%} men's items · " if "share_menswear" in r else ""
    return (f"{side}{shares[top]:.0%} of their items are {_category(top).lower()} · "
            f"{r['items_bought']:.1f} items over {r['frequency_baskets']:.1f} shopping trips · "
            f"{r['online_share']:.0%} online · average age {r['age']:.0f}")
