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
# Catalogue sections kept, with how many best-selling articles (with an image) to keep from each.
# Equal numbers keep men's and women's products equally represented.
SECTIONS = {"Menswear": 4_000, "Ladieswear": 4_000}
SECTION_LABELS = {"Menswear": "Men", "Ladieswear": "Women"}
INDEX_GROUP = " + ".join(SECTIONS)            # display string only
N_ARTICLES = sum(SECTIONS.values())
MIN_TRAIN_PURCHASES = 3       # customers need at least this many training purchases
CUSTOMERS_PER_SECTION = 25_000   # customers whose main section is Men / Women (equal, so neither dominates)
MAX_CUSTOMERS = 2 * CUSTOMERS_PER_SECTION
IMAGE_SIZE = 224              # images are padded to square, then resized

# ---------------------------------------------------------------- models
CNN_WEIGHTS_URL = (
    # ImageNet-pretrained ResNet-50 (timm "a1" recipe), loadable into torchvision's resnet50
    "https://github.com/huggingface/pytorch-image-models/releases/download/"
    "v0.1-rsb-weights/resnet50_a1_0-14fe96d1.pth"
)
TOP_K = 12                    # recommendations per query / customer

# ---------------------------------------------------------------- fine-tuning (extension)
# Training images are cached next to the sample (not in the repo).
FINETUNE_DIR = Path(os.environ.get("STYLESENSE_FINETUNE_DIR", SAMPLE_DIR.parent / "finetune"))
FINETUNED_WEIGHTS = ARTIFACTS / "resnet50_finetuned_layer4.pt"   # only the re-trained block (~30 MB)
FT_MIN_PER_CLASS = 50         # product types with fewer training photos are left out
FT_MAX_PER_CLASS = 1500       # cap so big types (e.g. trousers) don't dominate
FT_VALID_SHARE = 0.10         # share of product codes held out to measure accuracy

for _p in (ARTIFACTS, PLOTS, RESULTS):
    _p.mkdir(parents=True, exist_ok=True)
