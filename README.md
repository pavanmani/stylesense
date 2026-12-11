# StyleSense: visual and basket-based fashion recommender

UMLRS mini project (Unsupervised Machine Learning and Recommendation Systems, M.Tech DSAI, PES University).

Give StyleSense a product, either picked from the catalogue or uploaded as a photo, and it answers two questions:

| Row | Question | How |
| --- | --- | --- |
| **Looks like this** | Which products are visually similar? | Pretrained ResNet-50 image embeddings → PCA → cosine nearest neighbours |
| **Goes with this** | What do customers buy together with it? | Association rules (support, confidence, lift) + item-item collaborative filtering |

Data: [H&M Personalized Fashion Recommendations](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations) (Kaggle), sampled to a **balanced men's + women's set: 8,000 articles with photos (4,000 Menswear + 4,000 Ladieswear), 50,000 customers (25,000 per side), 478,154 purchases** from 24 Mar to 22 Sep 2020. The last 4 weeks are the held-out test period.

Results and figures for the report and slides: **[RESULTS.md](RESULTS.md)**.

---

## Syllabus coverage

| Unit | Topic | Where |
| --- | --- | --- |
| 1 | Clustering concepts, types of unsupervised models | `04_visual_clustering`, `05b_customer_segments` |
| 2 | Euclidean, Manhattan, Minkowski distance | `04` §1 |
| 2 | K-Means, elbow (WCSS), silhouette | `04` §2, `05b` §1 |
| 2 | Agglomerative (single / complete / average / Ward), dendrogram | `04` §3 |
| 2 | DBSCAN, k-distance plot, noise | `04` §4 |
| 3 | PCA, SVD (and why they agree), t-SNE (perplexity) | `03_dim_reduction`; SVD again for CF in `05d` |
| 4 | Popularity-based recommendation | `05a_popularity` |
| 4 | Content-based filtering | visual similarity: `02`, `src/recommend.py` |
| 4 | Collaborative filtering (item-item, SVD latent factors) | `05d_collaborative_filtering` |
| 4 | Evaluating recommenders, model refinement | validation-week tuning in `05a`–`05e`; `src/run_eval.py`; `06_evaluation` |
| 4 | Association rules, market basket analysis, Apriori, FP-Growth | `05c_market_basket` |
| DL | Pretrained CNN as feature extractor (transfer learning) | `02_image_features`, `src/features.py` |
| DL | Convolutional autoencoder trained on our images | `07_autoencoder` |
| DL | item2vec (Word2Vec on purchase sequences) | `05e_item2vec` |
| DL | Fine-tuning (layer4 re-trained on H&M photos), extension | `08_finetuned_features`, `src/finetune.py` |

---

## Quick start (Windows, PowerShell)

Commands are explained under each block.

### 1. Get the code and install packages

```powershell
git clone https://github.com/pavanmani/stylesense.git
cd stylesense
python -m venv .venv
.\.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

- **What this does overall:** downloads the project and installs its Python packages in an isolated environment, so they don't clash with other projects.
- `git clone <url>` copies the repository to your machine; `cd stylesense` moves into it.
- `python -m venv .venv` creates a virtual environment (a private Python install) in the `.venv` folder.
- `.\.venv\Scripts\Activate.ps1` switches this PowerShell window to use it. If PowerShell blocks the script, run `Set-ExecutionPolicy -Scope CurrentUser RemoteSigned` once.
- `pip install -r requirements.txt` installs every package listed in `requirements.txt` (about 1 to 3 GB, mostly PyTorch).

Python 3.11 to 3.13 works (Streamlit 1.67, which the app needs, requires 3.11 or newer). A GPU is optional; everything runs on a laptop CPU.

### 2. Get the data (each person downloads it themselves)

The H&M data is **not in this repo**: Kaggle's competition rules allow non-commercial academic use but not redistribution.

1. Sign in to Kaggle, open the [competition data page](https://www.kaggle.com/competitions/h-and-m-personalized-fashion-recommendations/data), accept the rules, and click **Download All** (one zip, about 30 GB).
2. Put the zip **outside OneDrive** (it would try to sync 30 GB), next to the repo:

```
C:\Workspace\
├── stylesense\                                         ← this repo
└── data\
    └── h-and-m-personalized-fashion-recommendations.zip    ← do not unzip
```

3. Build the sample (about 2 minutes for the tables, then about 7 minutes to resize the images):

```powershell
python src\make_sample.py
```

- **What this does overall:** reads the zip directly (no unzipping) and writes the project sample to `data\sample\` inside the repo (Git ignores the `data` folder): three CSV files and 8,000 product images resized to 224 × 224 pixels (about 65 MB).
- The script keeps 6 months of purchases, the Menswear and Ladieswear sections, the 4,000 best-selling articles with a photo from each (ranked on the training weeks only, so the test period does not decide the catalogue), and 25,000 customers per side (whose main section is Men / Women; an exact 50/50 split is decided by a seeded coin flip) with at least 3 training purchases. Settings live in `config.py`.
- It is resumable: if it stops, run it again and it continues. `--skip-images` builds only the tables, and `--images-only` only the images.

**Changing the catalogue sections** (for example 6,000 articles per side): edit `SECTIONS`, `CUSTOMERS_PER_SECTION` and `MIN_TRAIN_PURCHASES` in `config.py`, move the old `data\sample` folder aside, then run `make_sample.py` and `run_all.py` again. Old embeddings and fine-tuning files are detected and rebuilt automatically.

`config.py` finds the zip and the sample either inside the repo (`stylesense\data\`) or next to it (`..\data\`). Anywhere else, set `STYLESENSE_RAW_ZIP` / `STYLESENSE_SAMPLE_DIR`.

### 3. Run the app

```powershell
streamlit run app\app.py
```

- **What this does overall:** starts the StyleSense web app locally and opens it in your browser (http://localhost:8501).
- The trained models and lookups it needs are already in `artifacts/` (committed), so it works right after step 2.
- The first photo upload downloads the ResNet-50 weights (about 100 MB) from GitHub once, into PyTorch's cache.

| Page (top menu) | What it shows |
| --- | --- |
| Recommend | Pick a product or upload a photo (with a Same section / Men / Women / Both filter) → "Looks like this", "Goes with this", and a hybrid slider; switch between the pretrained and fine-tuned image model |
| Product map | Interactive t-SNE map of every product, coloured by visual cluster, product group or colour; highlight a cluster to see sample photos |
| Customer segments | Named K-Means segments (e.g. "Tops buyers"), a heatmap of how they differ, and each segment's best sellers last week |
| Basket rules | Product-type association rules (searchable), Apriori vs FP-Growth timings |
| Evaluation | All comparison tables, with the recommenders also scored for men's and women's shoppers separately |
| About | How it works |

### 4. Re-run the analysis (optional)

**One command for everything** (after step 2):

```powershell
python src\run_all.py --skip-finetune
```

- **What this does overall:** runs the feature extraction, every notebook in order, and the evaluation, saving all outputs. Drop `--skip-finetune` to also run the step 5 extension.
- If a step fails, it prints the command to continue from that step (for example `python src\run_all.py --from 05a`).

**Or step by step:**

The notebooks in `notebooks/` are committed **with their outputs**, so you can read every table and chart on GitHub without running anything. To reproduce from scratch:

```powershell
python src\features.py
jupyter notebook
```

- `python src\features.py` extracts the ResNet-50 embeddings and colour histograms into `artifacts/` (about 12 minutes on a CPU, about 1 minute on a GPU). These two files are too large for GitHub, so they are regenerated rather than committed.
- `jupyter notebook` opens Jupyter in your browser; run the notebooks in order:

| # | Notebook | Needs |
| --- | --- | --- |
| 01 | `01_eda` data exploration | sample |
| 02 | `02_image_features` CNN vs colour features | `features.py` |
| 03 | `03_dim_reduction` PCA, SVD, t-SNE → `embeddings_pca.npy` | 02 |
| 04 | `04_visual_clustering` K-Means, agglomerative, DBSCAN | 03 |
| 05a–e | popularity, segments, market basket, CF, item2vec | sample |
| 07 | `07_autoencoder` (stretch, about 5 minutes) | 03 |
| 06 | `06_evaluation` final comparison (runs `src/run_eval.py`) | all of the above |
| 08 | `08_finetuned_features` extension: fine-tuned CNN vs pretrained | `src/finetune.py` (step 5) |

### 5. Extension: fine-tune the CNN on H&M photos (GPU recommended)

The ImageNet-only features sometimes match on "dark shape on white background", for example a black maxi dress next to black boots. `src/finetune.py` re-trains the last block of the same ResNet-50 to recognise product types on about 50,000 H&M photos (73 product types), none of them from our sample. Then `notebooks/08_finetuned_features` compares both models. Background and viva framing are in notebook 08.

**First, check PyTorch can see the GPU:**

```powershell
nvidia-smi
python -c "import torch; print(torch.__version__, torch.cuda.is_available())"
```

- **What this does overall:** confirms there is an NVIDIA GPU and that your PyTorch install can use it.
- `nvidia-smi` lists the GPU, its driver and memory. If the command is missing, there's no usable NVIDIA GPU or driver.
- The `python -c` line prints the PyTorch version and `True` if it can use the GPU. `False` means you have the CPU-only build. Reinstall with the command that [pytorch.org](https://pytorch.org/get-started/locally/) shows for Windows + pip + your CUDA version (it looks like `pip install torch torchvision --index-url https://download.pytorch.org/whl/cuXXX`).

**Then:**

```powershell
python src\finetune.py --smoke
python src\finetune.py
jupyter nbconvert --to notebook --execute --inplace notebooks\08_finetuned_features.ipynb
python src\run_eval.py
```

- **What this does overall:** a 1-minute test run, then the real fine-tuning, then the comparison notebook, then the updated results table.
- `finetune.py --smoke` runs every step on 300 photos for one short epoch. If it ends with `smoke test passed`, the real run will work.
- `finetune.py` (no options) does three things, each resumable if interrupted:
    1. **prepare:** chooses the training photos and caches them at 224 px in a `finetune` folder next to the sample (about 10 minutes, about 600 MB)
    2. **train:** 4 epochs, saving a checkpoint after each. On a laptop GPU expect roughly 15–45 minutes; it prints validation accuracy after every epoch.
    3. **extract:** embeds the 8,000 sample photos with the new weights.

    If the GPU runs out of memory, add `--batch 32`. If Windows complains about worker processes, add `--workers 0`.
- `jupyter nbconvert ... --execute --inplace` runs notebook 08 and saves its outputs in the file: training curves, side-by-side neighbours, and the purchase-based comparison.
- `run_eval.py` re-scores every recommender and adds a "Visual similarity (fine-tuned CNN)" row.

Afterwards the app's Recommend page has an **Image model** switch between the **pretrained** and **fine-tuned** models. Commit `artifacts/resnet50_finetuned_layer4.pt` (30 MB, only the re-trained block), `embeddings_pca_ft.npy`, `pca_model_ft.joblib`, notebook 08 and `outputs/` so your partner gets it without training.

---

## Repository layout

```
stylesense/
├── README.md, RESULTS.md, requirements.txt
├── config.py            # paths, seed, sample sizes: change settings here only
├── src/
│   ├── make_sample.py   # Phase 1: sample straight from the Kaggle zip
│   ├── data.py          # loading, train/validation/test split, matrices, baskets
│   ├── features.py      # Phase 2: ResNet-50 embeddings (pretrained or fine-tuned), colour histograms
│   ├── finetune.py      # extension: re-train layer4 of ResNet-50 on H&M product photos
│   ├── cluster.py       # Phase 4 helpers: k sweep, knee rule, cluster names
│   ├── popularity.py    # Phase 5a
│   ├── segments.py      # Phase 5b
│   ├── baskets.py       # Phase 5c: Apriori, FP-Growth, bought-together table
│   ├── cf.py            # Phase 5d: item-item and SVD collaborative filtering
│   ├── item2vec.py      # stretch
│   ├── autoencoder.py   # stretch
│   ├── recommend.py     # Phase 6: similar_items(), goes_with(), hybrid()
│   ├── metrics.py       # precision/recall/MAP/hit rate@k, coverage
│   ├── run_eval.py      # Phase 8: every recommender on the test weeks
│   ├── run_all.py       # one command: features, every notebook, evaluation
│   ├── redraw_example_figures.py  # redraws the autoencoder figure with balanced example products
│   └── viz.py           # plot style and image grids
├── notebooks/           # all 12 executed with outputs; re-running 08 needs finetune.py first
├── app/                 # Phase 7: Streamlit app (app.py = entry + menu, app_pages/ = one file per page)
├── artifacts/           # small saved models and lookups used by the app
├── outputs/plots/       # every figure (PNG), ready for slides
├── outputs/results/     # every table (CSV), ready for the report
└── docs/                # text shown in the app's About page
```

## Method in one paragraph

Each product photo goes through a ResNet-50 pretrained on ImageNet with its classification layer removed, giving 2,048 numbers (no H&M labels used: transfer learning as a feature extractor). PCA reduces them to 128 with no loss in neighbour quality, and cosine nearest neighbours answer "looks like this". K-Means (k = 12) groups the catalogue into visual clusters; agglomerative clustering and DBSCAN are compared against it, and t-SNE draws the map. On the purchase side, a basket is everything one customer bought on one day; Apriori and FP-Growth mine product-type rules, and a sparse co-occurrence count gives "bought together" pairs (with lift) for every article. Item-item cosine similarity and truncated SVD on the customer × article matrix provide collaborative filtering. Every recommender is tuned on the last training week and scored once on the 4 held-out test weeks with precision, recall, MAP and hit rate at 12, plus catalogue coverage.

## Notes and limitations

- **Pretrained weights:** `config.CNN_WEIGHTS_URL` points to timm's ImageNet ResNet-50 on GitHub; it loads into torchvision's `resnet50`. Any ImageNet ResNet-50 (for example `torchvision.models.ResNet50_Weights.DEFAULT`) works, but then re-run `features.py` and notebooks 02–04 so the stored embeddings match.
- **Uploaded photos** are matched against studio catalogue images; phone photos with backgrounds or people match less well.
- **Prices** in the H&M data are rescaled by H&M, so monetary values are relative, not currency.
- **Scores are low in absolute terms** (MAP@12 around 0.01). That is normal for this dataset: most customers buy few of 8,000 articles in a 4-week window. Compare models with each other and with the popularity baseline.
