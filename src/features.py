"""Phase 2: image features.

Deep learning features: a ResNet-50 pretrained on ImageNet with its final
classification layer removed. Each image becomes the 2,048 numbers produced by
the global average pool, i.e. what the network "sees" before it names a class.
No H&M labels are used: this is transfer learning used as a feature extractor.

Baseline features: an 8x8x8 HSV colour histogram (512 numbers), hand-crafted.

Usage (resumable, saves to artifacts/):
    python src/features.py                # both feature sets
    python src/features.py --time-limit 500
"""
import argparse
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import config as C  # noqa: E402
import data as D  # noqa: E402

_MODEL = None
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)


def cnn():
    """ResNet-50 with ImageNet weights, classification head replaced by identity."""
    global _MODEL
    if _MODEL is None:
        import torch
        import torchvision
        model = torchvision.models.resnet50(weights=None)
        state = torch.hub.load_state_dict_from_url(C.CNN_WEIGHTS_URL, map_location="cpu",
                                                   progress=False)
        model.load_state_dict(state)          # timm's ResNet-50 uses torchvision's layer names
        model.fc = torch.nn.Identity()        # keep the 2,048-d pooled features
        model.eval()
        _MODEL = model
    return _MODEL


def preprocess(img: Image.Image) -> np.ndarray:
    """Pad to square on white, resize to 224, scale with ImageNet mean/std. Returns CHW."""
    img = img.convert("RGB")
    w, h = img.size
    if w != h:
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        img = canvas
    img = img.resize((224, 224), Image.BICUBIC)
    x = (np.asarray(img, dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def embed_images(images) -> np.ndarray:
    """PIL images -> (n, 2048) L2-normalised CNN features."""
    import torch
    x = torch.from_numpy(np.stack([preprocess(im) for im in images]))
    with torch.inference_mode():
        f = cnn()(x).numpy()
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def colour_histogram(img: Image.Image, bins=8) -> np.ndarray:
    """8x8x8 histogram over hue, saturation, value; near-white background pixels ignored."""
    hsv = np.asarray(img.convert("RGB").convert("HSV")).reshape(-1, 3)
    rgb = np.asarray(img.convert("RGB")).reshape(-1, 3)
    keep = ~(rgb.min(axis=1) > 235)                 # drop the white padding / background
    h, _ = np.histogramdd(hsv[keep], bins=bins, range=[(0, 256)] * 3)
    h = h.ravel().astype(np.float32)
    return h / max(h.sum(), 1)


def run(time_limit=None, batch=32):
    ids = D.articles()["article_id"].tolist()
    out_cnn = C.ARTIFACTS / "embeddings_resnet.npy"
    out_col = C.ARTIFACTS / "embeddings_color.npy"
    part = C.ARTIFACTS / "embeddings_resnet.partial.npy"

    if not out_col.exists():
        col = np.stack([colour_histogram(Image.open(D.image_path(a))) for a in ids])
        np.save(out_col, col)
        print(f"colour histograms: {col.shape}", flush=True)

    if out_cnn.exists():
        print("CNN embeddings already done")
        return True
    feats = np.load(part) if part.exists() else np.zeros((0, 2048), np.float32)
    start = time.time()
    import torch
    torch.set_num_threads(max(1, torch.get_num_threads()))
    for s in range(len(feats), len(ids), batch):
        if time_limit and time.time() - start > time_limit:
            np.save(part, feats)
            print(f"stopped at {len(feats)} / {len(ids)}; run again to continue", flush=True)
            return False
        imgs = [Image.open(D.image_path(a)) for a in ids[s:s + batch]]
        feats = np.vstack([feats, embed_images(imgs).astype(np.float32)])
        if (s // batch) % 20 == 0:
            rate = (len(feats) - s + s) / max(time.time() - start, 1e-6)
            print(f"{len(feats)} / {len(ids)} images", flush=True)
            np.save(part, feats)
    np.save(out_cnn, feats)
    if part.exists():
        part.unlink()
    print(f"CNN embeddings: {feats.shape}", flush=True)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--time-limit", type=float, default=None)
    run(ap.parse_args().time_limit)
