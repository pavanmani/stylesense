"""Phase 5c: market basket analysis (Apriori, FP-Growth) and "bought together" lookups."""
import time

import numpy as np
import pandas as pd
import scipy.sparse as sp
from mlxtend.frequent_patterns import apriori, association_rules, fpgrowth


def basket_matrix(baskets: pd.Series, n_items: int) -> sp.csr_matrix:
    """Baskets x items 0/1 matrix from a Series of item lists."""
    rows = np.repeat(np.arange(len(baskets)), baskets.map(len).to_numpy())
    cols = np.concatenate(baskets.to_numpy())
    m = sp.csr_matrix((np.ones(len(cols), dtype=np.float32), (rows, cols)), shape=(len(baskets), n_items))
    m.data[:] = 1.0
    return m


def one_hot(baskets: pd.Series, names) -> pd.DataFrame:
    """Sparse boolean DataFrame (the input mlxtend expects), columns = names."""
    m = basket_matrix(baskets, len(names)).astype(bool)
    return pd.DataFrame.sparse.from_spmatrix(m, columns=list(names))


def type_baskets(baskets: pd.Series, articles: pd.DataFrame):
    """Same baskets with each article replaced by its product type (a denser problem)."""
    types = articles["product_type_name"].to_numpy()
    names = sorted(set(types))
    code = {n: i for i, n in enumerate(names)}
    tb = baskets.map(lambda items: sorted({code[types[i]] for i in items}))
    tb = tb[tb.map(len) > 1]                 # single-type baskets carry no rule
    return tb, names


def run_both(df: pd.DataFrame, min_support: float, max_len=3):
    """Run Apriori and FP-Growth on the same data; return itemsets and timings."""
    t = time.perf_counter()
    ap = apriori(df, min_support=min_support, use_colnames=True, max_len=max_len, low_memory=True)
    t_ap = time.perf_counter() - t
    t = time.perf_counter()
    fp = fpgrowth(df, min_support=min_support, use_colnames=True, max_len=max_len)
    t_fp = time.perf_counter() - t
    same = set(map(frozenset, ap["itemsets"])) == set(map(frozenset, fp["itemsets"]))
    return ap, fp, {"min_support": min_support, "itemsets": len(fp), "apriori_s": t_ap,
                    "fpgrowth_s": t_fp, "same_itemsets": same}


def rules(itemsets: pd.DataFrame, n_transactions: int, min_confidence=0.05, min_lift=1.0):
    r = association_rules(itemsets, num_itemsets=n_transactions,
                          metric="confidence", min_threshold=min_confidence)
    r = r[r["lift"] > min_lift]
    return r.sort_values("lift", ascending=False).reset_index(drop=True)


def co_purchase_table(B: sp.csr_matrix, min_count=3, top_n=20):
    """For every item, the items most often in the same basket, ranked by lift.

    This is the pairwise (itemset size 2) version of association rules, computed
    for all 12,000 articles at once with a sparse matrix product.
    Returns a DataFrame: item, other, count, support, confidence, lift.
    """
    n = B.shape[0]
    co = (B.T @ B).tocoo()
    item_count = np.asarray(B.sum(axis=0)).ravel()
    mask = (co.row != co.col) & (co.data >= min_count)
    a, b, c = co.row[mask], co.col[mask], co.data[mask]
    df = pd.DataFrame({"item": a, "other": b, "count": c.astype(int)})
    df["support"] = c / n
    df["confidence"] = c / item_count[a]                     # P(other | item)
    df["lift"] = df["confidence"] / (item_count[b] / n)       # vs. other's base rate
    df = df.sort_values(["item", "lift"], ascending=[True, False])
    return df.groupby("item").head(top_n).reset_index(drop=True)
