"""Plot helpers shared by the notebooks: consistent style, saving, image grids."""
import matplotlib.pyplot as plt
from PIL import Image

import config as C
import data as D

plt.rcParams.update({
    "figure.dpi": 110, "savefig.dpi": 150, "axes.spines.top": False,
    "axes.spines.right": False, "axes.grid": True, "grid.alpha": 0.3, "font.size": 10,
})


def save(fig, name):
    """Save a figure to outputs/plots/<name>.png (used in the report and slides)."""
    path = C.PLOTS / f"{name}.png"
    fig.savefig(path, bbox_inches="tight")
    return path


def image_grid(article_ids, titles=None, ncols=6, size=1.9, suptitle=None):
    """Show product images in a grid. Missing images show as blank tiles."""
    n = len(article_ids)
    nrows = (n + ncols - 1) // ncols
    fig, axes = plt.subplots(nrows, ncols, figsize=(ncols * size, nrows * (size + 0.35)))
    axes = axes.ravel() if n > 1 else [axes]
    for ax in axes:
        ax.axis("off")
    for k, a in enumerate(article_ids):
        p = D.image_path(a)
        if p.exists():
            axes[k].imshow(Image.open(p))
        if titles is not None:
            axes[k].set_title(str(titles[k])[:22], fontsize=7.5)
    if suptitle:
        fig.suptitle(suptitle, fontsize=11, y=1.0)
    fig.tight_layout()
    return fig
