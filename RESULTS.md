# StyleSense: results summary

All numbers below come from the executed notebooks and `src/run_eval.py`. Every table is also a CSV in
`outputs/results/` and every figure a PNG in `outputs/plots/`, ready for the report and slides.
Random seed 42 throughout.

**Main finding:** *looking similar* and *being bought together* are different things. CNN image
features find the same kind of garment very reliably, but purchase behaviour (rules, collaborative
filtering) predicts what customers buy next. That's why the app shows both rows.

![Both rows for one product](outputs/plots/both_rows_example.png)

---

## 1. Sample (`01_eda`)

| | |
| --- | --- |
| Articles (Ladieswear, with photo) | 12,000 (85 product types) |
| Customers | 50,000 (≥ 5 training purchases) |
| Purchases | 701,969 (640,899 train, 24 Mar to 25 Aug 2020 / 61,070 test, 26 Aug to 22 Sep 2020) |
| Customers with a test purchase | 15,305 |
| Baskets (customer × day, train) | 183,486; median 2 items; 31% single-item |
| Customer × article matrix density | 0.09% (99.9% empty) |
| Long tail | top 10% of articles = 46% of purchases |

Figures: `eda_catalogue`, `eda_customers`, `eda_long_tail`, `eda_age_channel`.

## 2. Image features: deep vs hand-crafted (`02_image_features`)

Share of each article's 10 nearest neighbours with the same label (labels used only to check):

| Features | Dims | Same product type | Same colour group |
| --- | ---: | ---: | ---: |
| **ResNet-50, pretrained on ImageNet** | 2,048 | **62.1%** | 36.7% |
| Colour histogram (HSV, hand-crafted) | 512 | 18.2% | **56.6%** |
| Random (chance) | – | 5.3% | 9.8% |

The learned CNN features capture garment type 3.4 times better than colour histograms, which only know colour. Figure: `neighbours_cnn_vs_colour`.

## 3. Dimensionality reduction (`03_dim_reduction`)

| PCA components | Variance kept | Neighbours unchanged vs 2,048-d | Same product type |
| ---: | ---: | ---: | ---: |
| 16 | 52.8% | 45.9% | 55.3% |
| 32 | 64.3% | 61.6% | 59.0% |
| 64 | 74.2% | 71.9% | 60.9% |
| **128 (used)** | **82.9%** | **78.4%** | **61.9%** |
| 256 | 90.2% | 82.0% | 62.4% |
| 2,048 (none) | 100% | 100% | 62.1% |

- **128 components** keep neighbour quality at the full-vector level and make each distance 16 times cheaper.
- **SVD = PCA on centred data:** the first 50 directions match with |cosine| = 1.000; explained variance 0.387 against 0.386.
- **We did not standardise:** the ResNet vectors are unit-length, and standardising lowered neighbour quality from 62.1% to 59.6%.
- **t-SNE** (perplexity 10/30/50) separates product groups clearly, although no labels were used. Figures: `pca_explained_variance`, `tsne_perplexity`, `tsne_colour`.

## 4. Clustering (`04_visual_clustering`)

**Distance metrics** (10-NN, same product type): cosine 61.9%, Euclidean 61.7%, Manhattan 61.6%, Minkowski p = 3 61.2%. They are nearly equal in quality, but Minkowski p = 3 is about 200 times slower (133 s against 0.6 s for Euclidean). K-Means runs on L2-normalised vectors, so its Euclidean distance matches cosine ranking.

**Algorithms compared:**

| Algorithm | Clusters | Noise | Silhouette | ARI vs type | NMI vs type |
| --- | ---: | ---: | ---: | ---: | ---: |
| **K-Means (k = 20)** | 20 | 0% | **0.126** | **0.253** | **0.512** |
| Agglomerative, Ward (k = 20, 3,000 subsample) | 20 | 0% | 0.094 | 0.236 | 0.511 |
| DBSCAN (eps 0.45, min_samples 5) | 42 | 36.9% | –0.173 | 0.084 | 0.310 |

- **Choosing k:** no sharp elbow; the knee rule gives k ≈ 8. We chose k = 20, the best silhouette between 10 and 30, so clusters are specific enough to browse. Figure: `kmeans_k_choice`.
- **Linkage:** single linkage chains (one cluster holds 99.4% of points), while Ward gives balanced clusters (largest 7.5%). Figure: `dendrogram_ward`.
- **DBSCAN dilemma:** a small eps marks most products as noise, and a large eps merges everything into one cluster, because image embeddings form a continuum, not separate blobs. At the k-distance knee it works well as an **outlier detector**, flagging 1.4% of products as unusual-looking. Figures: `dbscan_tradeoff`, `dbscan_outliers`.
- **Cluster names** come from each cluster's dominant colour or print and product type, for example "Black · Dress", "Patterned · Dress", "Metal · Earring / Necklace", "Black · Sunglasses / Bag". Figures: `cluster_gallery_*`, `tsne_kmeans`.

## 5. Transaction track

**5a Popularity** (validation week MAP@12): all 6 months 0.0014; last 28 days 0.0039; last 7 days 0.0105; **last 3 days 0.0138**. Trends move fast, so recency matters about 10 times over. Figure: `popularity_window`.

**5b Customer segments:** K-Means on RFM, basket size, online share, price, age and product-group mix gives **8 segments** (k = 8 had the best silhouette, 0.158, between 5 and 8). The segments are mostly defined by *what* people buy:

| Segment | Customers | Profile |
| ---: | ---: | --- |
| 3 | 8,484 | Frequent, recent big buyers: about 30 items each, last purchase 21 days before the cut-off |
| 7 | 10,412 | Tops buyers: 59% upper-body garments |
| 6 | 7,652 | Swimwear shoppers: 72% swimwear, mostly online |
| 1 | 6,387 | Trousers and skirts buyers (50% lower body), least recent (71 days) |
| 0 | 5,356 | Underwear and lingerie buyers (57%) |
| 5 | 4,974 | Dress buyers (57% full-body garments), oldest on average (40) |
| 2 | 4,290 | Accessories buyers (30%), mostly in store (32% online) |
| 4 | 2,445 | Shoe buyers (29% shoes) |

Figures: `segments_k_choice`, `segment_profiles_heatmap`, `segments_pca`.

**5c Market basket analysis.** Apriori and FP-Growth always returned **identical** itemsets; only speed differed:

| Level | Min support | Itemsets | Apriori | FP-Growth |
| --- | ---: | ---: | ---: | ---: |
| Product type (dense, 85 items) | 0.5% | 289 | **0.19 s** | 0.28 s |
| Article (sparse, 12,000 items) | 0.1% | 1,023 | 9.96 s | **2.48 s** |
| Article | 0.05% | 2,533 (182 pairs) | 58.6 s | **2.9 s** |

FP-Growth scales far better on sparse data; Apriori's candidate generation is cheap only when there are few items. Article-level rules are rare (182 pairs at 0.05% support), so the app's "bought together" table uses pairwise support, confidence and lift for every article with at least 3 shared baskets.

Top product-type rules: *Bikini top → Swimwear bottom* (support 0.20, confidence 0.87, lift 3.9), *Bra → Underwear bottom* (support 0.067, confidence 0.43, lift 3.4). Figures: `rules_product_type_top`, `apriori_vs_fpgrowth`.

**5d Collaborative filtering** (tuned on the validation week): item-item best with 100 neighbours; SVD best with 200 factors. Figure: `cf_tuning`.

## 6. Final comparison on the held-out test weeks (`06_evaluation`, `src/run_eval.py`)

15,305 customers, 12 recommendations each:

| Model | Precision@12 | Recall@12 | MAP@12 | Hit rate@12 | Coverage |
| --- | ---: | ---: | ---: | ---: | ---: |
| Repurchase (own recent items) | 0.0074 | 0.0325 | **0.0141** | 0.0762 | 89.5% |
| Bought together (rules) | 0.0051 | 0.0201 | 0.0079 | 0.0516 | 47.3% |
| Hybrid (visual 0.1 + CF 0.9) | 0.0047 | 0.0192 | 0.0074 | 0.0476 | 88.6% |
| Item-item CF | 0.0049 | 0.0196 | 0.0072 | 0.0484 | 90.9% |
| Popularity (last 3 days) | 0.0071 | 0.0259 | 0.0072 | **0.0805** | 0.1% |
| Segment popularity (K-Means) | 0.0063 | 0.0234 | 0.0069 | 0.0687 | 0.6% |
| SVD CF (latent factors) | 0.0036 | 0.0154 | 0.0068 | 0.0379 | 10.4% |
| item2vec (stretch) | 0.0036 | 0.0147 | 0.0066 | 0.0376 | 84.5% |
| Visual similarity (CNN) | 0.0016 | 0.0061 | 0.0017 | 0.0180 | 89.7% |
| Popularity (all training weeks) | 0.0018 | 0.0065 | 0.0013 | 0.0194 | 0.1% |

How to read it:
- **Absolute scores are low** on this dataset (customers buy a handful of 12,000 articles in 4 weeks), so compare models with each other.
- **Bought-together rules** beat recent popularity on MAP while personalising.
- **Popularity reaches the most customers** (best hit rate) but shows the same 12 items to everyone (0.1% coverage).
- **Visual similarity predicts purchases poorly but covers 90% of the catalogue.** It needs no sales history (no cold start) and answers "more like this" from a photo, a different job from predicting purchases.
- **The hybrid's best visual weight is 0.1** (validation-tuned): a little visual signal helps; more hurts. Figures: `recommender_comparison`, `recommender_comparison_3panel`.

## 7. Deep learning extras

**Autoencoder** (`07_autoencoder`): a convolutional autoencoder (1.2M parameters, 64 × 64 input, 128-number code), trained for 12 epochs on CPU (4.6 min, MSE 0.027 → 0.002).

| 128-d representation | Same product type | Same colour | Reconstruction MSE |
| --- | ---: | ---: | ---: |
| PCA on raw pixels | 51.1% | **40.3%** | **0.0011** |
| Autoencoder (trained here) | 53.6% | 35.6% | 0.0019 |
| ResNet-50 + PCA (pretrained) | **61.9%** | 36.3% | – |

- PCA reconstructs pixels better: it is the best linear reconstruction, and our autoencoder is small.
- The autoencoder's non-linear code finds garment type better than PCA.
- The pretrained CNN beats both, which is the case for transfer learning with small data.

Figures: `autoencoder_reconstructions`, `autoencoder_loss`.

**item2vec** (`05e_item2vec`): Word2Vec on purchase sequences (64-d, window 10). It reaches MAP@12 0.0066 with 84.5% coverage, close to the classical CF models. Figure: `item2vec_tsne`.

## 8. Limitations

- One catalogue section (Ladieswear) and 6 months; results may differ for other sections or seasons.
- The CNN is pretrained on ImageNet, not fine-tuned on fashion. A fashion-specific model would likely do better, at the cost of a training set and a GPU.
- Uploaded phone photos (backgrounds, people) match less well than studio catalogue photos.
- Evaluation measures purchases only. "Looks like this" quality is judged by category consistency and visual inspection, not by user studies.
