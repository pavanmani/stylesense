"""Loading helpers for the sampled H&M data.

Every notebook and script loads data through these functions, so the same
train/test split and id mappings are used everywhere.
"""
from functools import lru_cache

import numpy as np
import pandas as pd
import scipy.sparse as sp

import config as C


@lru_cache(maxsize=1)
def articles() -> pd.DataFrame:
    """One row per sampled article; row order = the order used by every embedding file."""
    df = pd.read_csv(C.SAMPLE_DIR / "articles_s.csv", dtype={"article_id": str})
    df["article_id"] = df["article_id"].str.zfill(10)
    df["section"] = df["index_group_name"].map(C.SECTION_LABELS)     # "Men" / "Women"
    return df.sort_values("article_id").reset_index(drop=True)


def fingerprint(article_ids, product_codes=()) -> str:
    """Short hash of a list of articles (and their product codes): changes whenever the catalogue does,
    even when the number of articles stays the same."""
    import hashlib
    key = "|".join(map(str, article_ids)) + "#" + "|".join(map(str, product_codes))
    return hashlib.sha1(key.encode()).hexdigest()[:16]


def sample_fingerprint() -> str:
    a = articles()
    return fingerprint(a["article_id"], a["product_code"])


@lru_cache(maxsize=1)
def customers() -> pd.DataFrame:
    return pd.read_csv(C.SAMPLE_DIR / "customers_s.csv")


def customer_section() -> pd.Series:
    """customer_idx -> 'Men' / 'Women': the side holding most of the customer's training purchases."""
    c = customers()
    return c.set_index("customer_idx")["main_section"]


@lru_cache(maxsize=1)
def transactions() -> pd.DataFrame:
    df = pd.read_csv(C.SAMPLE_DIR / "transactions_s.csv", dtype={"article_id": str})
    df["article_id"] = df["article_id"].str.zfill(10)
    df["t_dat"] = pd.to_datetime(df["t_dat"])
    df["item_idx"] = article_index().get_indexer(df["article_id"])
    return df


@lru_cache(maxsize=1)
def article_index() -> pd.Index:
    """Maps article_id -> row number in articles() and in every embedding matrix."""
    return pd.Index(articles()["article_id"])


def train() -> pd.DataFrame:
    tx = transactions()
    return tx[tx["split"] == "train"]


def test() -> pd.DataFrame:
    tx = transactions()
    return tx[tx["split"] == "test"]


def fit_valid():
    """Training data split once more: everything before VALID_START to fit, the last
    training week to tune hyper-parameters. The test weeks are never touched."""
    tr = train()
    cut = pd.Timestamp(C.VALID_START)
    return tr[tr["t_dat"] < cut], tr[tr["t_dat"] >= cut]


def user_item_matrix(tx: pd.DataFrame, binary: bool = True) -> sp.csr_matrix:
    """Customer x article matrix (rows = customer_idx, cols = item_idx)."""
    n_users = int(customers()["customer_idx"].max()) + 1
    n_items = len(articles())
    vals = np.ones(len(tx), dtype=np.float32)
    m = sp.csr_matrix((vals, (tx["customer_idx"].to_numpy(), tx["item_idx"].to_numpy())),
                      shape=(n_users, n_items))
    if binary:
        m.data[:] = 1.0
    return m


def baskets(tx: pd.DataFrame) -> pd.Series:
    """A basket = every article one customer bought on one date."""
    return tx.groupby(["customer_idx", "t_dat"])["item_idx"].apply(lambda s: sorted(set(s)))


def ground_truth(tx: pd.DataFrame) -> dict:
    """customer_idx -> set of item_idx bought in tx (used for evaluation)."""
    return tx.groupby("customer_idx")["item_idx"].apply(set).to_dict()


def image_path(article_id: str):
    return C.IMAGE_DIR / f"{article_id}.jpg"
