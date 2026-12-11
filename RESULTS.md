# StyleSense: results summary

All numbers below come from the executed notebooks and `src/run_eval.py`. Every table is also a CSV in
`outputs/results/` and every figure a PNG in `outputs/plots/`, ready for the report and slides.
Random seed 42 throughout.

**Main finding:** *looking similar* and *being bought together* are different things. CNN image
features find the same kind of garment very reliably, but purchase behaviour (repurchase, popularity, rules,
collaborative filtering) predicts what customers buy next. That's why the app shows both rows.

![Both rows for one product](outputs/plots/both_rows_example.png)

---

## 1. Sample (`01_eda`)

The sample is **balanced between men's and women's**: the same number of best-selling articles from Menswear and
Ladieswear, and the same number of customers whose main section is each. (A customer's main section is the side
holding most of their training purchases; an exact 50/50 split is decided by a seeded coin flip.) "Divided" is left
out so both sides are comparable main collections. **Best sellers are ranked on the training weeks only**, so the
test period plays no part in choosing the catalogue.

| | Men | Women | Total |
| --- | ---: | ---: | ---: |
| Articles (with photo) | 4,000 | 4,000 | 8,000 (83 product types) |
| Customers (>= 3 training purchases) | 25,000 | 25,000 | 50,000 |
| Customers with a test purchase | 4,940 | 4,907 | 9,847 |
| Share of training purchases (items bought) | 36.9% | 63.1% | 452,307 |

- **Purchases:** 478,154 (452,307 train, 24 Mar to 25 Aug 2020 / 25,847 test, 26 Aug to 22 Sep 2020).
- **Women's items still sell more** (63.1% of purchases) even with equal products and customers, because women buy
  more items and men's customers also buy women's items. That is why every score is also reported per shopper group (section 6).
- **Baskets (customer x day, train):** 140,321; median 2 items; 33% single-item.
- **Customer x article matrix density:** 0.10% (99.9% empty). **Long tail:** top 10% of articles = 39% of purchases.

Figures: `eda_catalogue`, `eda_customers`, `eda_long_tail`, `eda_age_channel`.

## 2. Image features: deep vs hand-crafted (`02_image_features`)

Share of each article's 10 nearest neighbours with the same label (labels used only to check):

| Features | Dims | Same product type | Same colour group |
| --- | ---: | ---: | ---: |
| **ResNet-50, pretrained on ImageNet** | 2,048 | **68.7%** | 36.4% |
| Colour histogram (HSV, hand-crafted) | 512 | 17.8% | **60.2%** |
| Random (chance) | - | 5.4% | 10.1% |

The learned CNN features capture garment type 3.9 times better than colour histograms, which only know colour. Figure: `neighbours_cnn_vs_colour`.

## 3. Dimensionality reduction (`03_dim_reduction`)

| PCA components | Variance kept | Neighbours unchanged vs 2,048-d | Same product type |
| ---: | ---: | ---: | ---: |
| 16 | 57.7% | 48.9% | 63.5% |
| 32 | 68.7% | 64.7% | 66.6% |
| 64 | 77.9% | 74.4% | 68.0% |
| **128 (used)** | **85.7%** | **80.4%** | **68.8%** |
| 256 | 92.0% | 83.6% | 69.2% |
| 2,048 (none) | 100% | 100% | 68.7% |

- **128 components** keep neighbour quality at the full-vector level and make each distance 16 times cheaper.
- **We did not standardise:** the ResNet vectors are unit-length, and standardising lowers neighbour quality.
- **t-SNE** separates product groups clearly, although no labels were used. Figures: `pca_explained_variance`, `tsne_perplexity`, `tsne_colour`.

## 4. Clustering (`04_visual_clustering`)

**Distance metrics** (10-NN, same product type): cosine 68.8%, Manhattan 68.7%, Euclidean 68.7%, Minkowski p = 3 68.2%. They are nearly equal in quality, but Minkowski p = 3 is about 125 times slower (12.5 s against 0.1 s for Euclidean). K-Means runs on L2-normalised vectors, so its Euclidean distance matches cosine ranking.

**Algorithms compared:**

| Algorithm | Clusters | Noise | Silhouette | ARI vs type | NMI vs type |
| --- | ---: | ---: | ---: | ---: | ---: |
| **K-Means (k = 12)** | 12 | 0% | **0.178** | 0.349 | 0.543 |
| Agglomerative, Ward (k = 12) | 12 | 0% | 0.154 | **0.351** | **0.554** |
| DBSCAN (eps 0.4, min_samples 5) | 44 | 39.5% | -0.006 | 0.159 | 0.449 |

- **Choosing k:** there is no sharp elbow (the knee is at k = 10) and the silhouette is low for every k, so we take the k with the best silhouette in a useful range for browsing (10 to 30 clusters): k = 12 (silhouette 0.170 in the k sweep; the 0.178 in the table above is on the 3,000-product subsample shared with Ward). Figure: `kmeans_k_choice`.
- **K-Means vs Ward:** they agree closely (Ward is marginally better on ARI/NMI, K-Means on silhouette); K-Means is kept for the app because it scales to all 8,000 articles and places every product.
- **Linkage:** single linkage chains (one cluster holds 99.6% of points), while Ward gives balanced clusters (largest 16%). Figure: `dendrogram_ward`.
- **DBSCAN dilemma:** a small eps marks most products as noise, and a large eps merges everything into one cluster, because image embeddings form a continuum, not separate blobs. At the k-distance knee it works well as an **outlier detector** for unusual-looking products. Figures: `dbscan_tradeoff`, `dbscan_outliers`.
- **Cluster names** come from each cluster's dominant colour or print and product type. Figures: `cluster_gallery_*`, `tsne_kmeans`.

## 5. Transaction track

**5a Popularity** (validation week MAP@12): all 6 months 0.0075; last 28 days 0.0084; last 7 days 0.0153; **last 3 days 0.0166**. Trends move fast, so recency matters (about 2.2 times over all weeks). Figure: `popularity_window`.

**5b Customer segments:** K-Means on RFM, basket size, online share, price, age, product-group mix and the share of men's items gives **8 segments** (the best silhouette for k between 5 and 8: 0.172). The app names each segment from its profile:

| Segment (name in the app) | Customers | Men's items | Profile |
| --- | ---: | ---: | --- |
| Tops buyers | 14,345 | 59% | 73% upper-body garments, both genders |
| Frequent big-basket shoppers | 9,589 | 33% | about 21 items over 5.7 trips each |
| Bottoms buyers | 8,102 | 57% | 64% lower-body garments, both genders |
| Women's swimwear buyers | 5,464 | 7% | mostly swimwear (71%) |
| Women's dresses & full-body buyers | 4,384 | 7% | dresses and full-body garments (50%) |
| Women's underwear buyers | 3,849 | 15% | mostly underwear (60%) |
| Mixed-basket shoppers | 2,409 | 43% | no category reaches 40% (accessories 36%) |
| Socks & tights buyers | 1,858 | 65% | socks and tights (55%) |

Segments are driven mainly by *what* people buy; tops, bottoms and socks buyers appear on both sides, while swimwear, dresses and underwear are mostly women's. Figures: `segments_k_choice`, `segment_profiles_heatmap`, `segments_pca`.

**5c Market basket analysis.** Apriori and FP-Growth always returned **identical** itemsets; only speed differed:

| Level | Min support | Itemsets | Apriori | FP-Growth |
| --- | ---: | ---: | ---: | ---: |
| Product type (dense, 83 items) | 0.5% | 241 | **0.64 s** | 1.13 s |
| Article (sparse, 8,000 items) | 0.1% | 940 | 28.2 s | **6.3 s** |
| Article | 0.05% | 2,652 (173 pairs) | 326.0 s | **7.8 s** |

FP-Growth scales far better on sparse data; Apriori's candidate generation is cheap only when there are few items. Article-level rules are rare, so the app's "bought together" table uses pairwise support, confidence and lift for every article with at least 3 shared baskets. Baskets are not split by section, so rules can link men's and women's items (people buying for a partner).

Top product-type rule: *Swimsuit + Swimwear bottom -> Bikini top* (confidence 0.83, lift 4.8). Figures: `rules_product_type_top`, `apriori_vs_fpgrowth`.

**5d Collaborative filtering** (tuned on the validation week): item-item best with 100 neighbours; SVD best with 200 factors. Both are the **largest values tried**: item-item had nearly levelled off (validation MAP 0.0147 at 50, 0.0148 at 100), but SVD was still improving (0.0113 at 100, 0.0128 at 200), so more factors might do better. Figure: `cf_tuning`.

## 6. Final comparison on the held-out test weeks (`06_evaluation`, `src/run_eval.py`)

9,847 customers (4,940 men's shoppers and 4,907 women's shoppers), 12 recommendations each:

| Model | Precision@12 | MAP@12 | Hit rate@12 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Repurchase (own recent items) | 0.0077 | 0.0190 | 0.0816 | 89.1% |
| Popularity (own section) | 0.0087 | 0.0129 | 0.0937 | 0.3% |
| Bought together (rules) | 0.0057 | 0.0115 | 0.0578 | 60.1% |
| SVD CF (latent factors) | 0.0050 | 0.0114 | 0.0521 | 16.5% |
| Segment popularity (K-Means) | 0.0067 | 0.0110 | 0.0732 | 1.1% |
| Item-item CF | 0.0054 | 0.0098 | 0.0538 | 95.4% |
| Hybrid (visual 0.1 + CF 0.9) | 0.0050 | 0.0097 | 0.0495 | 93.7% |
| Popularity (last 3 days) | 0.0064 | 0.0090 | 0.0685 | 0.15% |
| item2vec (stretch) | 0.0035 | 0.0084 | 0.0347 | 90.8% |
| Popularity (all training weeks) | 0.0026 | 0.0044 | 0.0276 | 0.15% |
| Visual similarity (fine-tuned CNN) | 0.0015 | 0.0023 | 0.0169 | 90.7% |
| Visual similarity (CNN) | 0.0015 | 0.0022 | 0.0178 | 91.2% |

**Men's and women's shoppers separately** (MAP@12), so neither side hides behind the other:

| Model | Men | Women | Gap (Men - Women) |
| --- | ---: | ---: | ---: |
| Repurchase (own recent items) | 0.0181 | 0.0198 | -0.0017 |
| Popularity (own section) | 0.0120 | 0.0138 | -0.0017 |
| Bought together (rules) | 0.0103 | 0.0126 | -0.0022 |
| SVD CF (latent factors) | 0.0122 | 0.0105 | +0.0017 |
| Segment popularity (K-Means) | 0.0106 | 0.0114 | -0.0008 |
| Item-item CF | 0.0092 | 0.0104 | -0.0012 |
| Hybrid (visual 0.1 + CF 0.9) | 0.0087 | 0.0106 | -0.0019 |
| Popularity (last 3 days) | 0.0117 | 0.0063 | +0.0054 |
| item2vec (stretch) | 0.0062 | 0.0107 | -0.0045 |
| Popularity (all training weeks) | 0.0068 | 0.0021 | +0.0047 |
| Visual similarity (fine-tuned CNN) | 0.0019 | 0.0027 | -0.0008 |
| Visual similarity (CNN) | 0.0020 | 0.0023 | -0.0004 |

How to read it:
- **Absolute scores are low** on this dataset (customers buy a handful of 8,000 articles in 4 weeks), so compare models with each other.
- **Repurchase** is the strongest model for both groups (slightly more for women's shoppers).
- **"Popularity (own section)"** gives each customer the recent best sellers of their own side and is second overall. It is the fair popularity baseline: global popularity is dominated by whichever side sells more, so it does well for men's shoppers (0.0117) but poorly for women's (0.0063), while the own-section list works for both (0.0120 and 0.0138).
- **Rules, item-item CF, the hybrid and item2vec** do better for women's shoppers (more purchase history per item); **SVD** does better for men's shoppers (0.0122 against 0.0105).
- **Visual similarity predicts purchases poorly but covers 91% of the catalogue.** It needs no sales history (no cold start) and answers "more like this" from a photo, a different job from predicting purchases.
- **The hybrid's best visual weight is 0.1** (validation-tuned): a little visual signal helps; more hurts. Figures: `recommender_comparison`, `recommender_comparison_by_section`.

## 7. Deep learning extras

**Autoencoder** (`07_autoencoder`): a convolutional autoencoder (64 x 64 input, 128-number code) trained on the product images.

| 128-d representation | Same product type | Same colour |
| --- | ---: | ---: |
| PCA on raw pixels | 57.6% | **40.4%** |
| Autoencoder (trained here) | 59.5% | 30.6% |
| ResNet-50 + PCA (pretrained) | **68.8%** | 36.1% |

- The autoencoder's non-linear code finds garment type better than PCA on pixels, which mostly keeps colour.
- The pretrained CNN beats both, which is the case for transfer learning with small data.

Figures: `autoencoder_reconstructions`, `autoencoder_loss`.

**item2vec** (`05e_item2vec`): Word2Vec on purchase sequences (64-d, window 10). It reaches MAP@12 0.0084 with 91% coverage, a little below the classical CF models (item-item 0.0098, SVD 0.0114). Figure: `item2vec_tsne`.

**Fine-tuned CNN** (`08_finetuned_features`): layer4 of the ResNet-50 re-trained to recognise product types on 50,064 H&M photos (73 types) whose products are not in the sample (72.2% validation accuracy, top-5 94.6%).

| Image model | Same product type @10 | Same colour @10 | Cross-group neighbours @10 | MAP@12 | Customers with a hit |
| --- | ---: | ---: | ---: | ---: | ---: |
| Pretrained (ImageNet) | 68.8% | 36.1% | 13.7% | 0.0022 | 175 |
| Fine-tuned on H&M | 76.3% | 33.2% | 9.9% | 0.0023 | 166 |

Fine-tuning does what it was trained for: more neighbours of the same product type and fewer that cross product
groups. It does not make purchase prediction better, because "same product type" is not what customers buy next;
both visual models sit near the bottom of the comparison in section 6. The difference between them on purchases is
small and not significant: 175 against 166 of 9,847 test customers got at least one correct item (only 94 and 85
customers were hit by one model and not the other, McNemar p = 0.55), and MAP@12 is 0.0022 against 0.0023
(Wilcoxon p = 0.93). The app lets you switch between the two.

## 8. Limitations

- Two catalogue sections (Menswear, Ladieswear) and 6 months; results may differ for other sections or seasons. Customer gender is not in the data, so a customer's side is inferred from what they bought.
- Balancing products and customers does not balance purchases (women 63%, men 37% of items bought); we report scores per shopper group for that reason.
- **Men's shoppers are a near-complete group, women's a small random sample.** Only 28,764 customers lean men's, so 25,000 of them are kept, against 25,000 of 385,472 women's. As a result the men's group contains more customers who split their purchases evenly (2,319 exact 50/50 customers, against 158 in the women's group), even though ties are assigned at random.
- Uploaded phone photos (backgrounds, people) match less well than studio catalogue photos.
- Evaluation measures purchases only. "Looks like this" quality is judged by category consistency and visual inspection, not by user studies.
