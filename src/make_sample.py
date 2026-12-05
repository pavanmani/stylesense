"""Phase 1: build the project sample straight from the Kaggle zip.

Reads the zip without unzipping it (saves ~30 GB of disk), then:
  1. keeps 6 months of transactions (config.WINDOW_START onwards)
  2. keeps the catalogue sections in config.SECTIONS (Menswear + Ladieswear)
  3. keeps the best-selling articles with an image (ranked on training weeks only), the same
     number per section
  4. keeps customers with >= MIN_TRAIN_PURCHASES purchases before the test period, the same
     number whose main section is Men and Women (CUSTOMERS_PER_SECTION each, random sample)
  5. pads each kept image to a square and resizes it to IMAGE_SIZE pixels

Writes data/sample/{articles_s,customers_s,transactions_s}.csv and data/sample/images/.

Usage:
    python src/make_sample.py                 # everything
    python src/make_sample.py --skip-images   # CSVs only
    python src/make_sample.py --images-only   # images only (needs the CSVs)
"""
import argparse
import io
import sys
import time
import zipfile
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config as C  # noqa: E402


def log(msg):
    print(time.strftime("%H:%M:%S"), msg, flush=True)


def image_name(article_id: str) -> str:
    return f"images/{article_id[:3]}/{article_id}.jpg"


def load_articles(z):
    arts = pd.read_csv(z.open("articles.csv"), dtype={"article_id": str})
    arts["article_id"] = arts["article_id"].str.zfill(10)
    names = set(z.namelist())
    arts["has_image"] = arts["article_id"].map(lambda a: image_name(a) in names)
    return arts


def load_window_transactions(z, keep_articles):
    parts = []
    reader = pd.read_csv(
        z.open("transactions_train.csv"),
        dtype={"article_id": str, "customer_id": str, "t_dat": str},
        chunksize=2_000_000,
    )
    for i, chunk in enumerate(reader):
        chunk = chunk[chunk["t_dat"] >= C.WINDOW_START].copy()
        chunk["article_id"] = chunk["article_id"].str.zfill(10)
        chunk = chunk[chunk["article_id"].isin(keep_articles)]
        parts.append(chunk)
        log(f"  chunk {i}: kept {len(chunk):,} rows")
    return pd.concat(parts, ignore_index=True)


_ZIP = None  # one open zip per worker process (reading its index is slow)


def _init_worker(zip_path):
    global _ZIP
    _ZIP = zipfile.ZipFile(zip_path)


def _resize_one(args):
    member, out_path, size = args
    img = Image.open(io.BytesIO(_ZIP.read(member))).convert("RGB")
    w, h = img.size
    side = max(w, h)
    canvas = Image.new("RGB", (side, side), (255, 255, 255))   # pad, don't crop
    canvas.paste(img, ((side - w) // 2, (side - h) // 2))
    canvas.resize((size, size), Image.BICUBIC).save(out_path, quality=90)
    return out_path


def resize_images(article_ids, workers=2, time_limit=None, out_dir=None):
    """Pad + resize the given articles' photos from the zip into out_dir (default: sample images)."""
    out_dir = Path(out_dir or C.IMAGE_DIR)
    out_dir.mkdir(parents=True, exist_ok=True)
    jobs = []
    for a in article_ids:
        out = out_dir / f"{a}.jpg"
        if not out.exists():
            jobs.append((image_name(a), str(out), C.IMAGE_SIZE))
    log(f"Resizing {len(jobs):,} images ({len(article_ids) - len(jobs):,} already done)")
    # each worker reopens the zip; work goes in batches so a time limit can stop
    # cleanly. Re-running the script continues where it stopped.
    start, done, batch = time.time(), 0, 200
    with ProcessPoolExecutor(max_workers=workers, initializer=_init_worker,
                             initargs=(str(C.RAW_ZIP),)) as ex:
        for b in range(0, len(jobs), batch):
            if time_limit and time.time() - start > time_limit:
                log(f"  time limit reached after {done:,} images; run again to continue")
                return False
            done += len(list(ex.map(_resize_one, jobs[b:b + batch], chunksize=20)))
            log(f"  {done:,} / {len(jobs):,} images done")
    return True


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--skip-images", action="store_true")
    ap.add_argument("--images-only", action="store_true",
                    help="only resize images for an existing articles_s.csv")
    ap.add_argument("--workers", type=int, default=2)
    ap.add_argument("--time-limit", type=float, default=None,
                    help="stop image resizing after this many seconds (resumable)")
    args = ap.parse_args()

    C.SAMPLE_DIR.mkdir(parents=True, exist_ok=True)
    if args.images_only:
        ids = pd.read_csv(C.SAMPLE_DIR / "articles_s.csv", dtype={"article_id": str})["article_id"]
        resize_images(ids.tolist(), workers=args.workers, time_limit=args.time_limit)
        return
    rng = np.random.default_rng(C.SEED)
    z = zipfile.ZipFile(C.RAW_ZIP)

    log("Reading articles")
    arts = load_articles(z)
    section = arts[arts["index_group_name"].isin(C.SECTIONS) & arts["has_image"]]
    log(f"  {len(arts):,} articles in total; {len(section):,} in {C.INDEX_GROUP} with an image")

    log(f"Reading transactions from {C.WINDOW_START} (chunked)")
    tx = load_window_transactions(z, set(section["article_id"]))
    log(f"  {len(tx):,} transactions in window for this section")

    # best sellers per section, the same number from each. Ranked on the training weeks only, so
    # the test period does not decide which articles are in the catalogue. Ties: lower article_id first.
    sec_of = section.set_index("article_id")["index_group_name"]
    sales = (tx.loc[tx["t_dat"] < C.TEST_START, "article_id"].value_counts()
               .sort_index().sort_values(ascending=False, kind="stable"))
    top = pd.Index([])
    for name, n in C.SECTIONS.items():
        ids = sales[sales.index.isin(sec_of.index[sec_of == name])].head(n).index
        log(f"  {name}: {len(ids):,} best-selling articles kept")
        top = top.append(ids)
    tx = tx[tx["article_id"].isin(set(top))].copy()

    # a customer's main section = the side holding most of their training purchases;
    # an exact 50/50 split is decided by a seeded coin flip, so neither side collects all the ties
    first = C.SECTION_LABELS[next(iter(C.SECTIONS))]      # "Men" (Menswear is listed first)
    second = C.SECTION_LABELS[list(C.SECTIONS)[1]]        # "Women"
    train = tx[tx["t_dat"] < C.TEST_START]
    first_share = (train["article_id"].map(sec_of) == next(iter(C.SECTIONS))).groupby(train["customer_id"]).mean()
    n_train = train["customer_id"].value_counts()
    ok = n_train.index[n_train >= C.MIN_TRAIN_PURCHASES].sort_values()   # sorted: same order on every run
    share = first_share.loc[ok].to_numpy()
    tie = share == 0.5
    coin = rng.random(len(ok)) < 0.5
    main = pd.Series(np.where((share > 0.5) | (tie & coin), first, second), index=ok)
    log(f"  {tie.sum():,} customers split exactly 50/50: {(tie & coin).sum():,} -> {first}, "
        f"{(tie & ~coin).sum():,} -> {second} (random, seed {C.SEED})")
    eligible = []
    for label in (first, second):
        ids = main.index[main == label].to_numpy()
        log(f"  {len(ids):,} {label} customers with >= {C.MIN_TRAIN_PURCHASES} training purchases")
        if len(ids) > C.CUSTOMERS_PER_SECTION:
            ids = rng.choice(ids, C.CUSTOMERS_PER_SECTION, replace=False)
        eligible.append(ids)
    eligible = np.concatenate(eligible)
    tx = tx[tx["customer_id"].isin(set(eligible))].copy()

    # short integer customer ids keep the files small
    cust_ids = pd.Index(sorted(tx["customer_id"].unique()))
    tx["customer_idx"] = cust_ids.get_indexer(tx["customer_id"])
    tx["split"] = np.where(tx["t_dat"] >= C.TEST_START, "test", "train")
    tx = tx[["t_dat", "customer_idx", "article_id", "price", "sales_channel_id", "split"]]
    tx.sort_values(["t_dat", "customer_idx"]).to_csv(C.SAMPLE_DIR / "transactions_s.csv", index=False)

    log("Reading customers")
    cust = pd.read_csv(z.open("customers.csv"))
    cust = cust[cust["customer_id"].isin(set(cust_ids))].copy()
    cust["customer_idx"] = cust_ids.get_indexer(cust["customer_id"])
    cust["main_section"] = cust["customer_id"].map(main)
    cust = cust.drop(columns=["customer_id", "postal_code"]).sort_values("customer_idx")
    cust.to_csv(C.SAMPLE_DIR / "customers_s.csv", index=False)

    kept = arts[arts["article_id"].isin(set(top))].drop(columns=["has_image"])
    kept.to_csv(C.SAMPLE_DIR / "articles_s.csv", index=False)

    for label in (first, second):
        log(f"  {label}: {(cust['main_section'] == label).sum():,} customers")
    log(f"Sample: {len(kept):,} articles, {len(cust):,} customers, {len(tx):,} transactions "
        f"({(tx['split'] == 'train').sum():,} train / {(tx['split'] == 'test').sum():,} test)")

    if not args.skip_images:
        resize_images(kept["article_id"].tolist(), workers=args.workers, time_limit=args.time_limit)
    log("Done")


if __name__ == "__main__":
    main()
