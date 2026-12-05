"""Phase 2: image features.

Deep learning features: a ResNet-50 with its final classification layer removed. Each image
becomes the 2,048 numbers produced by the global average pool, i.e. what the network "sees"
before it names a class. Two variants:

  pretrained  ImageNet weights only (transfer learning as a pure feature extractor; no H&M labels)
  finetuned   the same network with its last block (layer4) re-trained on H&M product photos
              by src/finetune.py (an extension; see notebooks/08_finetuned_features)

Baseline features: an 8x8x8 HSV colour histogram (512 numbers), hand-crafted.

Usage (resumable, saves to artifacts/):
    python src/features.py                      # pretrained CNN + colour histograms
    python src/features.py --model finetuned    # after src/finetune.py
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

_MODELS = {}
MEAN = np.array([0.485, 0.456, 0.406], dtype=np.float32)
STD = np.array([0.229, 0.224, 0.225], dtype=np.float32)
OUT_FILE = {"pretrained": "embeddings_resnet.npy", "finetuned": "embeddings_resnet_ft.npy"}


def device():
    import torch
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def imagenet_resnet50():
    """torchvision ResNet-50 with ImageNet weights (classification head still attached)."""
    import torch
    import torchvision
    model = torchvision.models.resnet50(weights=None)
    state = torch.hub.load_state_dict_from_url(C.CNN_WEIGHTS_URL, map_location="cpu", progress=False)
    model.load_state_dict(state)          # timm's ResNet-50 uses torchvision's layer names
    return model


def cnn(variant="pretrained"):
    """Feature extractor: ResNet-50 with the head replaced by identity (2,048-d output)."""
    if variant not in _MODELS:
        import torch
        model = imagenet_resnet50()
        if variant == "finetuned":
            path = C.FINETUNED_WEIGHTS
            if not path.exists():
                raise FileNotFoundError(f"{path} not found: run `python src/finetune.py` first")
            ckpt = torch.load(path, map_location="cpu")
            model.layer4.load_state_dict({k: v.float() for k, v in ckpt["layer4"].items()})
        model.fc = torch.nn.Identity()    # keep the 2,048-d pooled features
        _MODELS[variant] = model.eval().to(device())
    return _MODELS[variant]


def pad_square(img: Image.Image, size=224) -> Image.Image:
    img = img.convert("RGB")
    w, h = img.size
    if w != h:
        side = max(w, h)
        canvas = Image.new("RGB", (side, side), (255, 255, 255))
        canvas.paste(img, ((side - w) // 2, (side - h) // 2))
        img = canvas
    return img.resize((size, size), Image.BICUBIC) if img.size != (size, size) else img


def preprocess(img: Image.Image) -> np.ndarray:
    """Pad to square on white, resize to 224, scale with ImageNet mean/std. Returns CHW."""
    x = (np.asarray(pad_square(img), dtype=np.float32) / 255.0 - MEAN) / STD
    return x.transpose(2, 0, 1)


def embed_images(images, variant="pretrained") -> np.ndarray:
    """PIL images -> (n, 2048) L2-normalised CNN features."""
    import torch
    x = torch.from_numpy(np.stack([preprocess(im) for im in images])).to(device())
    with torch.inference_mode():
        f = cnn(variant)(x).float().cpu().numpy()
    return f / np.linalg.norm(f, axis=1, keepdims=True)


def colour_histogram(img: Image.Image, bins=8) -> np.ndarray:
    """8x8x8 histogram over hue, saturation, value; near-white background pixels ignored."""
    hsv = np.asarray(img.convert("RGB").convert("HSV")).reshape(-1, 3)
    rgb = np.asarray(img.convert("RGB")).reshape(-1, 3)
    keep = ~(rgb.min(axis=1) > 235)                 # drop the white padding / background
    h, _ = np.histogramdd(hsv[keep], bins=bins, range=[(0, 256)] * 3)
    h = h.ravel().astype(np.float32)
    return h / max(h.sum(), 1)


def run(variant="pretrained", time_limit=None, batch=32, article_ids=None, out=None):
    ids = article_ids if article_ids is not None else D.articles()["article_id"].tolist()
    out_cnn = Path(out) if out else C.ARTIFACTS / OUT_FILE[variant]
    part = out_cnn.with_suffix(".partial.npy")

    fp = D.fingerprint(ids)

    def tag(path):
        """Sidecar file recording which articles `path` was computed for."""
        return path.with_name(path.stem + ".ids_sha1.txt")

    def save(path, arr):
        np.save(path, arr)
        tag(path).write_text(fp)

    def stale(path, partial=False):
        """Delete an output computed for a different article list (same size or not)."""
        if not path.exists():
            return False
        n = np.load(path, mmap_mode="r").shape[0]
        wrong_rows = n > len(ids) if partial else n != len(ids)
        wrong_ids = not tag(path).exists() or tag(path).read_text() != fp
        if wrong_rows or wrong_ids:
            print(f"{path.name} is from a different sample: recomputing", flush=True)
            path.unlink()
            tag(path).unlink(missing_ok=True)
            return True
        return False

    if variant == "pretrained" and article_ids is None:
        out_col = C.ARTIFACTS / "embeddings_color.npy"
        stale(out_col)
        if not out_col.exists():
            col = np.stack([colour_histogram(Image.open(D.image_path(a))) for a in ids])
            save(out_col, col)
            print(f"colour histograms: {col.shape}", flush=True)

    stale(out_cnn)
    stale(part, partial=True)
    if out_cnn.exists():
        print(f"{out_cnn.name} already done")
        return True
    feats = np.load(part) if part.exists() else np.zeros((0, 2048), np.float32)
    start = time.time()
    print(f"{variant} CNN on {device()}", flush=True)
    for s in range(len(feats), len(ids), batch):
        if time_limit and time.time() - start > time_limit:
            save(part, feats)
            print(f"stopped at {len(feats)} / {len(ids)}; run again to continue", flush=True)
            return False
        imgs = [Image.open(D.image_path(a)) for a in ids[s:s + batch]]
        feats = np.vstack([feats, embed_images(imgs, variant).astype(np.float32)])
        if (s // batch) % 20 == 0:
            print(f"{len(feats)} / {len(ids)} images", flush=True)
            save(part, feats)
    save(out_cnn, feats)
    if part.exists():
        part.unlink()
        tag(part).unlink(missing_ok=True)
    print(f"{variant} CNN embeddings: {feats.shape} -> {out_cnn.name}", flush=True)
    return True


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", choices=["pretrained", "finetuned"], default="pretrained")
    ap.add_argument("--time-limit", type=float, default=None)
    a = ap.parse_args()
    run(a.model, a.time_limit)
