"""Shared settings for every StyleSense script and notebook.

Change values here, not inside individual scripts, so that every step uses
the same sample, seed and paths.
"""
from pathlib import Path
import os

# ---------------------------------------------------------------- paths
ROOT = Path(__file__).resolve().parent

ZIP_NAME = "h-and-m-personalized-fashion-recommendations.zip"


def _first_existing(*candidates):
    """Return the first path that exists, else the first candidate (the default)."""
    for c in candidates:
        if Path(c).exists():
            return Path(c)
    return Path(candidates[0])


# The raw Kaggle zip is NOT part of the repo (Kaggle rules). Looked for, in order:
#   $STYLESENSE_RAW_ZIP, <repo>/data/<zip>, <repo>/../data/<zip>
RAW_ZIP = Path(os.environ["STYLESENSE_RAW_ZIP"]) if "STYLESENSE_RAW_ZIP" in os.environ else \
    _first_existing(ROOT / "data" / ZIP_NAME, ROOT.parent / "data" / ZIP_NAME)

# The sample built by src/make_sample.py (also not committed). Looked for, in order:
#   $STYLESENSE_SAMPLE_DIR, <repo>/data/sample, <repo>/../data/sample
SAMPLE_DIR = Path(os.environ["STYLESENSE_SAMPLE_DIR"]) if "STYLESENSE_SAMPLE_DIR" in os.environ else \
    _first_existing(ROOT / "data" / "sample", ROOT.parent / "data" / "sample")
IMAGE_DIR = SAMPLE_DIR / "images"

ARTIFACTS = ROOT / "artifacts"        # embeddings, models, lookups (committed, small)
PLOTS = ROOT / "outputs" / "plots"    # figures for the report and slides
RESULTS = ROOT / "outputs" / "results"  # CSV tables for the report

# ---------------------------------------------------------------- sample
SEED = 42
WINDOW_START = "2020-03-24"   # 6 months before the last date in the data
TEST_START = "2020-08-26"     # last 4 weeks (2020-08-26 .. 2020-09-22) = test
VALID_START = "2020-08-19"    # last week of training = validation for tuning
INDEX_GROUP = "Ladieswear"    # catalogue section kept
N_ARTICLES = 12_000           # best-selling articles (with an image) kept
MIN_TRAIN_PURCHASES = 5       # customers need at least this many training purchases
MAX_CUSTOMERS = 50_000        # random cap on customers
IMAGE_SIZE = 224              # images are padded to square, then resized

# ---------------------------------------------------------------- models
CNN_WEIGHTS_URL = (
    # ImageNet-pretrained ResNet-50 (timm "a1" recipe), loadable into torchvision's resnet50
    "https://github.com/huggingface/pytorch-image-models/releases/download/"
    "v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth"
)
TOP_K = 12                    # recommendations per query / customer

for _p in (ARTIFACTS, PLOTS, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)
