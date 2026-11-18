"""Phase 5a: popularity baselines. Every other recommender has to beat these."""
import pandas as pd


def top_items(tx: pd.DataFrame, k=12, last_days=None):
    """Most-bought item_idx values, optionally only over the last `last_days` days of tx."""
    if last_days:
        tx = tx[tx["t_dat"] > tx["t_dat"].max() - pd.Timedelta(days=last_days)]
    return tx["item_idx"].value_counts().head(k).index.tolist()


def top_per_group(tx: pd.DataFrame, articles: pd.DataFrame, group_col="product_group_name", k=5):
    """Best sellers within each product group, as a tidy table for reports."""
    counts = tx["item_idx"].value_counts().rename("purchases").to_frame()
    counts = counts.join(articles[[group_col, "prod_name", "article_id"]], how="left")
    return (counts.sort_values("purchases", ascending=False)
            .groupby(group_col, group_keys=False).head(k)
            .sort_values([group_col, "purchases"], ascending=[True, False]))


def recommend_same(customers, items):
    """Give every customer the same list."""
    return {u: list(items) for u in customers}


def recommend_repurchase(tx: pd.DataFrame, customers, fallback, k=12):
    """Customer's own most recent purchases first, padded with `fallback`.

    Not a learning method, but H&M customers often re-buy (other sizes, colours),
    so it is an honest extra baseline.
    """
    recent = (tx.sort_values("t_dat", ascending=False)
                .drop_duplicates(["customer_idx", "item_idx"])
                .groupby("customer_idx")["item_idx"].apply(list).to_dict())
    out = {}
    for u in customers:
        lst = recent.get(u, [])[:k]
        out[u] = lst + [i for i in fallback if i not in lst][: k - len(lst)]
    return out
