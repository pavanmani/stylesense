"""Redraw example-product figures with a balanced, presentable set of products.

Notebook 07 picked its 8 example products at random, so the figure showed mostly women's items
and some swimwear and nightwear. This script redraws only the picture, with:
  - half men's and half women's products, alternating Men, Women, Men, Women ...
  - ordinary clothes only (upper body, lower body and full body garments)
  - one product from each of the most common product types in each section (seeded).

It uses the saved autoencoder and the same PCA as notebook 07, so no model or results table
changes. Writes outputs/plots/autoencoder_reconstructions.png.
Usage:  python src/redraw_example_figures.py
"""
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import torch  # noqa: E402
from sklearn.decomposition import PCA  # noqa: E402

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import config as C  # noqa: E402
import data as D  # noqa: E402
import autoencoder as AE  # noqa: E402
import viz  # noqa: E402

GARMENTS = {"Garment Upper body", "Garment Lower body", "Garment Full body"}


def balanced_examples(arts, n=8):
    """Row positions of n products: n/2 per section, one per most common garment type, alternating Men/Women."""
    rng = np.random.default_rng(C.SEED)
    ok = arts[arts["product_group_name"].isin(GARMENTS)]
    picks = {}
    for section in ("Men", "Women"):
        side = ok[ok["section"] == section]
        types = side["product_type_name"].value_counts().index[:n // 2]
        picks[section] = [int(rng.choice(side.index[side["product_type_name"] == t])) for t in types]
    return [i for pair in zip(picks["Men"], picks["Women"]) for i in pair]


def autoencoder_reconstructions(arts):
    pix = AE.load_pixels(arts["article_id"])
    flat = pix.reshape(len(pix), -1)
    pca = PCA(128, random_state=C.SEED).fit(flat)          # fitted on all 8,000 images, as in notebook 07

    model = AE.ConvAE()
    model.load_state_dict(torch.load(C.ARTIFACTS / "autoencoder.pt", map_location="cpu"))
    model.eval()

    show = balanced_examples(arts)
    sub = pix[show]
    rec_pca = pca.inverse_transform(pca.transform(sub.reshape(len(sub), -1))).reshape(sub.shape).clip(0, 1)
    rec_ae = AE.reconstruct(model, sub)

    fig, ax = plt.subplots(3, 8, figsize=(13, 5.2))
    for j in range(len(show)):
        for r, (img, lab) in enumerate([(sub[j], "original"), (rec_ae[j], "autoencoder"), (rec_pca[j], "PCA")]):
            ax[r, j].imshow(img.transpose(1, 2, 0)); ax[r, j].axis("off")
            if j == 0:
                ax[r, j].set_title(lab, fontsize=9, loc="left")
    fig.suptitle("Rebuilding 64×64 images from 128 numbers"); fig.tight_layout()
    path = viz.save(fig, "autoencoder_reconstructions")
    print(arts.loc[show, ["article_id", "prod_name", "product_type_name", "product_group_name", "section"]]
          .to_string(index=False))
    return path


if __name__ == "__main__":
    print("wrote", autoencoder_reconstructions(D.articles()))
