"""Extension: fine-tune ResNet-50 on H&M product photos.

Why: the ImageNet-pretrained network sometimes matches on "dark shape on a white background"
(a black dress next to black boots). Re-training its last block on fashion photos teaches it
which differences matter in fashion.

What is trained (transfer learning, not training from scratch):
  * start from the same ImageNet ResNet-50 used everywhere else
  * freeze everything up to layer3 (general edges, textures, shapes stay as they are)
  * re-train layer4 (the last of the four blocks) plus a new classification head
  * task: predict the article's product type (Dress, Socks, Boots, ...) from its photo

No leakage into the project: none of the sample articles, and no other colour of the
same product (same product_code), is used for training. The head is thrown away afterwards;
only layer4 is kept, and the 2,048 pooled numbers are used as the new image embedding.

Steps (each resumable; run all three with no arguments):
    python src/finetune.py --prepare      # choose training photos, cache them at 224 px
    python src/finetune.py --train        # fine-tune (GPU strongly recommended)
    python src/finetune.py --extract      # embed the sample photos with the new weights
    python src/finetune.py --smoke        # 1-minute check that everything runs (tiny data)
"""
import argparse
import json
import sys
import time
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
import config as C  # noqa: E402
import data as D  # noqa: E402
import features as F  # noqa: E402
import make_sample as MS  # noqa: E402

LABELS = "labels.csv"
CKPT = "checkpoint.pt"


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


# ------------------------------------------------------------------ 1. prepare
def choose_training_articles(smoke=False):
    """All articles with a photo, minus the sample and its sibling colours; one label per article."""
    with zipfile.ZipFile(C.RAW_ZIP) as z:
        arts = MS.load_articles(z)
    arts = arts[arts["has_image"]]
    if not smoke:
        sample = D.articles()
        arts = arts[~arts["product_code"].isin(set(sample["product_code"]))]
    rng = np.random.default_rng(C.SEED)
    min_n = 5 if smoke else C.FT_MIN_PER_CLASS
    counts = arts["product_type_name"].value_counts()
    keep_types = counts[counts >= min_n].index
    arts = arts[arts["product_type_name"].isin(keep_types)]
    # cap big classes so the network doesn't just learn "trousers"
    arts = (arts.sample(frac=1, random_state=C.SEED)
                .groupby("product_type_name", group_keys=False).head(C.FT_MAX_PER_CLASS))
    if smoke:
        arts = arts.head(300)
    # validation split by product code: all colours of one product land on the same side
    codes = arts["product_code"].unique()
    valid_codes = set(rng.choice(codes, int(len(codes) * C.FT_VALID_SHARE), replace=False))
    names = sorted(arts["product_type_name"].unique())
    out = pd.DataFrame({
        "article_id": arts["article_id"],
        "label": arts["product_type_name"],
        "label_idx": arts["product_type_name"].map({n: i for i, n in enumerate(names)}),
        "split": np.where(arts["product_code"].isin(valid_codes), "valid", "train"),
    }).sort_values("article_id")
    return out, names


SIGNATURE = "sample_signature.txt"


def sample_signature():
    """Settings plus a hash of the sample's article ids and product codes, so any change to the
    sample (even one with the same settings and size) is detected."""
    return (f"{C.SECTIONS}|{C.CUSTOMERS_PER_SECTION}|{C.MIN_TRAIN_PURCHASES}|{C.SEED}"
            f"|articles:{D.sample_fingerprint()}")


def signature_matches():
    p = C.FINETUNE_DIR / SIGNATURE
    return p.exists() and p.read_text() == sample_signature()


def prepare(smoke=False, workers=4, time_limit=None):
    C.FINETUNE_DIR.mkdir(parents=True, exist_ok=True)
    lab_path = C.FINETUNE_DIR / LABELS
    if not smoke and not signature_matches():
        # the sample changed: the excluded articles differ, so the training set, checkpoint and
        # fine-tuned weights all start over. Cached 224-px photos are kept and reused.
        stale = [p for p in [lab_path, C.FINETUNE_DIR / CKPT, C.FINETUNED_WEIGHTS,
                             C.ARTIFACTS / "embeddings_resnet_ft.npy"] if p.exists()]
        if stale:
            log("the sample changed since the last run: rebuilding the training set and re-training")
        for old in stale:
            old.unlink()
        (C.FINETUNE_DIR / SIGNATURE).write_text(sample_signature())
    if lab_path.exists():
        labels = pd.read_csv(lab_path, dtype={"article_id": str})
    else:
        labels, names = choose_training_articles(smoke)
        labels.to_csv(lab_path, index=False)
        log(f"{len(labels):,} training photos, {labels['label'].nunique()} product types "
            f"({(labels['split'] == 'valid').sum():,} held out for validation)")
    done = MS.resize_images(labels["article_id"].tolist(), workers=workers,
                            time_limit=time_limit, out_dir=C.FINETUNE_DIR / "images")
    return done is not False


# ------------------------------------------------------------------ 2. train
def build_model(n_classes):
    import torch
    model = F.imagenet_resnet50()
    for p in model.parameters():
        p.requires_grad = False                     # freeze everything ...
    for p in model.layer4.parameters():
        p.requires_grad = True                      # ... except the last block
    model.fc = torch.nn.Linear(2048, n_classes)     # new head for H&M product types
    return model


def set_train_mode(model):
    """Train mode only for the parts that learn; frozen BatchNorm layers keep their ImageNet statistics."""
    model.eval()
    model.layer4.train()
    model.fc.train()


class Photos:
    """Cached 224-px photos with labels. Defined at module level (not inside a function) so that
    DataLoader worker processes on Windows, which are started by pickling, can receive it."""

    def __init__(self, ids, y, tf, folder):
        self.ids, self.y, self.tf, self.folder = ids, y, tf, str(folder)

    def __len__(self):
        return len(self.ids)

    def __getitem__(self, i):
        img = Image.open(f"{self.folder}/{self.ids[i]}.jpg").convert("RGB")
        return self.tf(img), self.y[i]


def loaders(labels, batch, workers):
    import torch
    from torchvision import transforms as T

    norm = T.Normalize(F.MEAN.tolist(), F.STD.tolist())
    train_tf = T.Compose([T.RandomResizedCrop(224, scale=(0.75, 1.0), ratio=(0.9, 1.1)),
                          T.RandomHorizontalFlip(), T.ToTensor(), norm])
    valid_tf = T.Compose([T.ToTensor(), norm])     # colour is never jittered: it matters in fashion

    folder = C.FINETUNE_DIR / "images"
    tr, va = labels[labels["split"] == "train"], labels[labels["split"] == "valid"]
    kw = dict(batch_size=batch, num_workers=workers, pin_memory=torch.cuda.is_available(),
              persistent_workers=workers > 0,
              multiprocessing_context="spawn" if workers > 0 else None)   # same start-up on every OS
    return (torch.utils.data.DataLoader(Photos(tr["article_id"].tolist(), tr["label_idx"].tolist(), train_tf, folder),
                                        shuffle=True, drop_last=True, **kw),
            torch.utils.data.DataLoader(Photos(va["article_id"].tolist(), va["label_idx"].tolist(), valid_tf, folder),
                                        shuffle=False, **kw))


def train(epochs=4, batch=64, workers=4, smoke=False):
    import torch

    if not smoke and not signature_matches():
        raise SystemExit("The training set was built for a different sample. Run "
                         "`python src/finetune.py --prepare` first.")
    labels = pd.read_csv(C.FINETUNE_DIR / LABELS, dtype={"article_id": str})
    names = labels.drop_duplicates("label_idx").sort_values("label_idx")["label"].tolist()
    dev = F.device()
    use_amp = dev.type == "cuda"
    log(f"training on {dev}{' (mixed precision)' if use_amp else ' (no GPU: this will be slow)'}; "
        f"{(labels['split'] == 'train').sum():,} train / {(labels['split'] == 'valid').sum():,} valid photos, "
        f"{len(names)} classes")

    torch.manual_seed(C.SEED)
    model = build_model(len(names)).to(dev)
    opt = torch.optim.AdamW([{"params": model.layer4.parameters(), "lr": 1e-4},
                             {"params": model.fc.parameters(), "lr": 1e-3}], weight_decay=1e-4)
    tl, vl = loaders(labels, batch, workers)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, max_lr=[1e-4, 1e-3], total_steps=epochs * len(tl))
    scaler = torch.amp.GradScaler("cuda", enabled=use_amp)
    loss_fn = torch.nn.CrossEntropyLoss(label_smoothing=0.1)

    ckpt_path = C.FINETUNE_DIR / CKPT
    history, start_ep = [], 0
    if ckpt_path.exists() and not smoke:
        ck = torch.load(ckpt_path, map_location=dev)
        if ck.get("epochs", epochs) != epochs:
            raise SystemExit(f"{ckpt_path} was saved for --epochs {ck['epochs']}. Re-run with --epochs "
                             f"{ck['epochs']} to continue it, or delete the file to start over.")
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); sched.load_state_dict(ck["sched"])
        history, start_ep = ck["history"], ck["epoch"]
        log(f"resuming after epoch {start_ep}")

    def evaluate():
        model.eval()
        correct = top5 = n = 0
        with torch.inference_mode(), torch.autocast(dev.type, enabled=use_amp):
            for x, y in vl:
                x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
                out = model(x)
                correct += (out.argmax(1) == y).sum().item()
                top5 += (out.topk(min(5, out.shape[1]), 1).indices == y[:, None]).any(1).sum().item()
                n += len(y)
        return correct / max(n, 1), top5 / max(n, 1)

    if start_ep == 0 and not history:
        acc, acc5 = evaluate()                      # the untrained head: chance level
        history.append({"epoch": 0, "train_loss": np.nan, "valid_top1": acc, "valid_top5": acc5, "minutes": 0.0})

    for ep in range(start_ep, epochs):
        set_train_mode(model)
        t0, total, seen = time.time(), 0.0, 0
        for step, (x, y) in enumerate(tl):
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            with torch.autocast(dev.type, enabled=use_amp):
                loss = loss_fn(model(x), y)
            opt.zero_grad(set_to_none=True)
            scaler.scale(loss).backward(); scaler.step(opt); scaler.update(); sched.step()
            total += loss.item() * len(y); seen += len(y)
            if step % 100 == 0:
                log(f"  epoch {ep + 1} step {step}/{len(tl)} loss {total / seen:.3f}")
            if smoke and step >= 3:
                break
        acc, acc5 = evaluate()
        history.append({"epoch": ep + 1, "train_loss": total / max(seen, 1), "valid_top1": acc,
                        "valid_top5": acc5, "minutes": (time.time() - t0) / 60})
        log(f"epoch {ep + 1}/{epochs}: loss {total / max(seen, 1):.3f}, validation accuracy {acc:.1%} (top-5 {acc5:.1%})")
        if not smoke:
            torch.save({"model": model.state_dict(), "opt": opt.state_dict(), "sched": sched.state_dict(),
                        "history": history, "epoch": ep + 1, "epochs": epochs}, ckpt_path)

    out = C.FINETUNE_DIR / "smoke_weights.pt" if smoke else C.FINETUNED_WEIGHTS
    torch.save({"layer4": {k: v.half().cpu() for k, v in model.layer4.state_dict().items()},
                "fc": {k: v.cpu() for k, v in model.fc.state_dict().items()},
                "classes": names, "history": history,
                "config": {"epochs": epochs, "batch": batch, "frozen": "conv1..layer3",
                           "lr": {"layer4": 1e-4, "fc": 1e-3}, "label_smoothing": 0.1}}, out)
    if not smoke:
        pd.DataFrame(history).to_csv(C.RESULTS / "finetune_history.csv", index=False)
        json.dump({"classes": names, "train_photos": int((labels["split"] == "train").sum()),
                   "valid_photos": int((labels["split"] == "valid").sum())},
                  open(C.RESULTS / "finetune_summary.json", "w"), indent=1)
    log(f"saved {out}")
    return out


# ------------------------------------------------------------------ main
def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--prepare", action="store_true")
    ap.add_argument("--train", action="store_true")
    ap.add_argument("--extract", action="store_true")
    ap.add_argument("--smoke", action="store_true", help="tiny end-to-end check")
    ap.add_argument("--epochs", type=int, default=4)
    ap.add_argument("--batch", type=int, default=64, help="lower to 32 if the GPU runs out of memory")
    ap.add_argument("--workers", type=int, default=4, help="image-loading processes")
    ap.add_argument("--time-limit", type=float, default=None, help="stop --prepare after N seconds (resumable)")
    a = ap.parse_args()
    run_all = not (a.prepare or a.train or a.extract or a.smoke)

    if a.smoke:
        C.FINETUNE_DIR = C.FINETUNE_DIR.parent / "finetune_smoke"
        prepare(smoke=True, workers=a.workers)
        w = train(epochs=1, batch=16, workers=min(a.workers, 2), smoke=True)
        C.FINETUNED_WEIGHTS = w
        F.run("finetuned", article_ids=D.articles()["article_id"].tolist()[:64],
              out=C.FINETUNE_DIR / "smoke_embeddings.npy")
        log("smoke test passed")
        return
    if a.prepare or run_all:
        if not prepare(workers=a.workers, time_limit=a.time_limit):
            return
    if a.train or run_all:
        train(a.epochs, a.batch, a.workers)
    if a.extract or run_all:
        F.run("finetuned")


if __name__ == "__main__":
    main()
