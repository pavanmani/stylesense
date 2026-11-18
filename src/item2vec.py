"""Stretch: item2vec. Word2Vec trained on purchase sequences, so items bought by the
same people in similar contexts get similar vectors (a neural cousin of association rules)."""
import numpy as np
import pandas as pd
from gensim.models import Word2Vec
from sklearn.preprocessing import normalize

import config as C


def sequences(tx: pd.DataFrame):
    """One 'sentence' per customer: their purchases in time order, as string tokens."""
    seq = tx.sort_values("t_dat").groupby("customer_idx")["item_idx"].apply(list)
    return [[str(i) for i in s] for s in seq if len(s) > 1]


def train(tx: pd.DataFrame, n_items: int, dim=64, window=5, epochs=10):
    model = Word2Vec(sentences=sequences(tx), vector_size=dim, window=window, min_count=1,
                     sg=1, negative=10, epochs=epochs, workers=2, seed=C.SEED)
    vecs = np.zeros((n_items, dim), dtype=np.float32)
    for i in range(n_items):
        if str(i) in model.wv:
            vecs[i] = model.wv[str(i)]
    return model, normalize(vecs)


def recommend(history: dict, vecs, k=12, last_n=5):
    """Average the vectors of a customer's last few purchases; return nearest items."""
    out = {}
    for u, items in history.items():
        q = vecs[items[:last_n]].mean(axis=0)
        scores = vecs @ q
        out[u] = np.argsort(-scores)[:k].tolist()
    return out
