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

The sample is **balanced between men's and women's**: the same number of best-selling articles from Menswear and
Ladieswear, and the same number of customers whose main section is each. (A customer's main section is the side
holding most of their training purchases.) "Divided" is left out so both sides are comparable main collections.

| | Men | Women | Total |
| --- | ---: | ---: | ---: |
| Articles (with photo) | 4,000 | 4,000 | 8,000 (84 product types) |
| Customers (>= 3 training purchases) | 25,000 | 25,000 | 50,000 |
| Customers with a test purchase | 5,866 | 6,200 | 12,066 |
| Share of training purchases (items bought) | 36.1% | 63.9% | 446,328 |

- **Purchases:** 484,178 (446,328 train, 24 Mar to 25 Aug 2020 / 37,850 test, 26 Aug to 22 Sep 2020).
- **Women's items still sell more** (63.9% of purchases) even with equal products and customers, because women buy
  more items and men's customers also buy women's items. That is why every score is also reported per shopper group (section 6).
- **Baskets (customer x day, train):** 140,152; median 2 items; 34% single-item.
- **Customer x article matrix density:** 0.10% (99.9% empty). **Long tail:** top 10% of articles = 39% of purchases.

Figures: `eda_catalogue`, `eda_customers`, `eda_long_tail`, `eda_age_channel`.

## 2. Image features: deep vs hand-crafted (`02_image_features`)

Share of each article's 10 nearest neighbours with the same label (labels used only to check):

| Features | Dims | Same product type | Same colour group |
| --- | ---: | ---: | ---: |
| **ResNet-50, pretrained on ImageNet** | 2,048 | **67.9%** | 36.3% |
| Colour histogram (HSV, hand-crafted) | 512 | 17.5% | **60.2%** |
| Random (chance) | - | 5.4% | 10.2% |

The learned CNN features capture garment type 3.9 times better than colour histograms, which only know colour. Figure: `neighbours_cnn_vs_colour`.

## 3. Dimensionality reduction (`03_dim_reduction`)

| PCA components | Variance kept | Neighbours unchanged vs 2,048-d | Same product type |
| ---: | ---: | ---: | ---: |
| 16 | 57.5% | 49.1% | 62.6% |
| 32 | 68.6% | 65.0% | 65.8% |
| 64 | 77.9% | 74.6% | 67.2% |
| **128 (used)** | **85.7%** | **80.5%** | **68.1%** |
| 256 | 92.0% | 83.6% | 68.4% |
| 2,048 (none) | 100% | 100% | 67.9% |

- **128 components** keep neighbour quality at the full-vector level and make each distance 16 times cheaper.
- **We did not standardise:** the ResNet vectors are unit-length, and standardising lowers neighbour quality.
- **t-SNE** separates product groups clearly, although no labels were used. Figures: `pca_explained_variance`, `tsne_perplexity`, `tsne_colour`.

## 4. Clustering (`04_visual_clustering`)

**Distance metrics** (10-NN, same product type): cosine 68.0%, Manhattan 68.0%, Euclidean 67.9%, Minkowski p = 3 67.4%. They are nearly equal in quality, but Minkowski p = 3 is about 100 times slower (21.9 s against 0.2 s for Euclidean). K-Means runs on L2-normalised vectors, so its Euclidean distance matches cosine ranking.

**Algorithms compared:**

| Algorithm | Clusters | Noise | Silhouette | ARI vs type | NMI vs type |
| --- | ---: | ---: | ---: | ---: | ---: |
| **K-Means (k = 17)** | 17 | 0% | **0.151** | **0.361** | 0.550 |
| Agglomerative, Ward (k = 17) | 17 | 0% | 0.125 | 0.320 | **0.562** |
| DBSCAN (eps 0.4, min_samples 5) | 40 | 40.2% | -0.003 | 0.151 | 0.439 |

- **Choosing k:** the silhouette curve is flat between roughly 7 and 17 (0.15-0.17), so we took k = 17, which gives clusters specific enough to browse. Figure: `kmeans_k_choice`.
- **Linkage:** single linkage chains (one cluster holds 99.4% of points), while Ward gives balanced clusters (largest 10%). Figure: `dendrogram_ward`.
- **DBSCAN dilemma:** a small eps marks most products as noise, and a large eps merges everything into one cluster, because image embeddings form a continuum, not separate blobs. At the k-distance knee it works well as an **outlier detector** for unusual-looking products. Figures: `dbscan_tradeoff`, `dbscan_outliers`.
- **Cluster names** come from each cluster's dominant colour or print and product type. Figures: `cluster_gallery_*`, `tsne_kmeans`.

## 5. Transaction track

**5a Popularity** (validation week MAP@12): all 6 months 0.0065; last 28 days 0.0071; last 7 days 0.0090; **last 3 days 0.0112**. Trends move fast, so recency matters (about 1.7 times over all weeks). Figure: `popularity_window`.

**5b Customer segments:** K-Means on RFM, basket size, online share, price, age, product-group mix and the share of men's items gives **8 segments** (silhouette 0.172). The app names each segment from its profile:

| Segment (name in the app) | Customers | Men's items | Profile |
| --- | ---: | ---: | --- |
| Tops buyers | 14,589 | 56% | 72% upper-body garments, both genders |
| Frequent big-basket shoppers | 9,328 | 32% | about 21 items over 5.8 trips each |
| Bottoms buyers | 8,173 | 56% | 63% lower-body garments, both genders |
| Women's swimwear buyers | 5,477 | 8% | mostly swimwear |
| Women's dresses & full-body buyers | 4,245 | 7% | dresses and full-body garments |
| Women's underwear buyers | 3,952 | 14% | mostly underwear |
| Mixed-basket shoppers | 2,351 | 43% | no dominant category |
| Socks & tights buyers | 1,885 | 61% | socks and tights |

Segments are driven mainly by *what* people buy; tops, bottoms and socks buyers appear on both sides, while swimwear, dresses and underwear are mostly women's. Figures: `segments_k_choice`, `segment_profiles_heatmap`, `segments_pca`.

**5c Market basket analysis.** Apriori and FP-Growth always returned **identical** itemsets; only speed differed:

| Level | Min support | Itemsets | Apriori | FP-Growth |
| --- | ---: | ---: | ---: | ---: |
| Product type (dense, 84 items) | 0.5% | 242 | **0.15 s** | 0.33 s |
| Article (sparse, 8,000 items) | 0.1% | 939 | 14.1 s | **1.8 s** |
| Article | 0.05% | 2,633 (177 pairs) | 130.5 s | **2.5 s** |

FP-Growth scales far better on sparse data; Apriori's candidate generation is cheap only when there are few items. Article-level rules are rare, so the app's "bought together" table uses pairwise support, confidence and lift for every article with at least 3 shared baskets. Baskets are not split by section, so rules can link men's and women's items (people buying for a partner).

Top product-type rule: *Swimsuit + Swimwear bottom -> Bikini top* (confidence 0.84, lift 4.8). Figures: `rules_product_type_top`, `apriori_vs_fpgrowth`.

**5d Collaborative filtering** (tuned on the validation week): item-item best with 100 neighbours; SVD best with 200 factors. Figure: `cf_tuning`.

## 6. Final comparison on the held-out test weeks (`06_evaluation`, `src/run_eval.py`)

12,066 customers (5,866 men's shoppers and 6,200 women's shoppers), 12 recommendations each:

| Model | Precision@12 | MAP@12 | Hit rate@12 | Coverage |
| --- | ---: | ---: | ---: | ---: |
| Repurchase (own recent items) | 0.0074 | 0.0169 | 0.0780 | 88.6% |
| Bought together (rules) | 0.0052 | 0.0097 | 0.0523 | 59.8% |
| Item-item CF | 0.0053 | 0.0092 | 0.0538 | 93.4% |
| Hybrid (visual 0.1 + CF 0.9) | 0.0050 | 0.0090 | 0.0507 | 92.4% |
| item2vec (stretch) | 0.0041 | 0.0090 | 0.0427 | 90.2% |
| Popularity (own section) | 0.0069 | 0.0089 | 0.0715 | 0.3% |
| SVD CF (latent factors) | 0.0046 | 0.0089 | 0.0470 | 17.0% |
| Segment popularity (K-Means) | 0.0054 | 0.0073 | 0.0587 | 1.1% |
| Popularity (last 3 days) | 0.0057 | 0.0068 | 0.0636 | 0.1% |
| Popularity (all training weeks) | 0.0021 | 0.0035 | 0.0225 | 0.1% |
| Visual similarity (CNN) | 0.0015 | 0.0023 | 0.0177 | 92.9% |
| Visual similarity (fine-tuned CNN) | 0.0014 | 0.0019 | 0.0159 | 93.0% |

**Men's and women's shoppers separately** (MAP@12), so neither side hides behind the other:

| Model | Men | Women | Gap (Men - Women) |
| --- | ---: | ---: | ---: |
| Repurchase (own recent items) | 0.0139 | 0.0198 | -0.0059 |
| Bought together (rules) | 0.0099 | 0.0095 | +0.0003 |
| Item-item CF | 0.0082 | 0.0103 | -0.0021 |
| Hybrid (visual 0.1 + CF 0.9) | 0.0079 | 0.0101 | -0.0022 |
| item2vec (stretch) | 0.0059 | 0.0120 | -0.0060 |
| Popularity (own section) | 0.0094 | 0.0085 | +0.0009 |
| SVD CF (latent factors) | 0.0096 | 0.0083 | +0.0013 |
| Segment popularity (K-Means) | 0.0076 | 0.0070 | +0.0005 |
| Popularity (last 3 days) | 0.0092 | 0.0045 | +0.0047 |
| Popularity (all training weeks) | 0.0056 | 0.0015 | +0.0041 |
| Visual similarity (CNN) | 0.0017 | 0.0029 | -0.0012 |
| Visual similarity (fine-tuned CNN) | 0.0011 | 0.0026 | -0.0015 |

How to read it:
- **Absolute scores are low** on this dataset (customers buy a handful of 8,000 articles in 4 weeks), so compare models with each other.
- **Repurchase** is the strongest model, especially for women's shoppers, who rebuy more.
- **"Popularity (own section)"** gives each customer the best sellers of their own side. It beats recent global popularity for women's shoppers (0.0085 against 0.0045) and is the fair popularity baseline here, since the global list is dominated by whichever side sells more.
- **Item-item CF, the hybrid and item2vec** do better for women's shoppers (more purchase history per item); **rules and SVD** are balanced.
- **Visual similarity predicts purchases poorly but covers 93% of the catalogue.** It needs no sales history (no cold start) and answers "more like this" from a photo, a different job from predicting purchases.
- **The hybrid's best visual weight is 0.1** (validation-tuned): a little visual signal helps; more hurts. Figures: `recommender_comparison`, `recommender_comparison_by_section`.

## 7. Deep learning extras

**Autoencoder** (`07_autoencoder`): a convolutional autoencoder (64 x 64 input, 128-number code) trained on the product images.

| 128-d representation | Same product type | Same colour |
| --- | ---: | ---: |
| PCA on raw pixels | 56.5% | **40.1%** |
| Autoencoder (trained here) | 58.8% | 30.1% |
| ResNet-50 + PCA (pretrained) | **68.0%** | 35.9% |

- The autoencoder's non-linear code finds garment type better than PCA on pixels, which mostly keeps colour.
- The pretrained CNN beats both, which is the case for transfer learning with small data.

Figures: `autoencoder_reconstructions`, `autoencoder_loss`.

**item2vec** (`05e_item2vec`): Word2Vec on purchase sequences (64-d, window 10). It reaches MAP@12 0.0090 with 90% coverage, close to the classical CF models. Figure: `item2vec_tsne`.

**Fine-tuned CNN** (`08_finetuned_features`): layer4 of the ResNet-50 re-trained to recognise product types on H&M photos that are not in the sample (74.9% validation accuracy, top-5 95.4%).

| Image model | Same product type @10 | Same colour @10 | Cross-group neighbours @10 | MAP@12 |
| --- | ---: | ---: | ---: | ---: |
| Pretrained (ImageNet) | 68.0% | 35.9% | 13.8% | 0.0023 |
| Fine-tuned on H&M | 75.7% | 32.9% | 9.9% | 0.0019 |

Fine-tuning finds the right kind of garment more often and crosses fewer product groups, but cares less about colour, and its purchase-prediction MAP is not better. The app lets you switch between the two.

## 8. Limitations

- Two catalogue sections (Menswear, Ladieswear) and 6 months; results may differ for other sections or seasons. Customer gender is not in the data, so a customer's side is inferred from what they bought.
- Balancing products and customers does not balance purchases (women 64%, men 36% of items bought); we report scores per shopper group for that reason.
- Uploaded phone photos (backgrounds, people) match less well than studio catalogue photos.
- Evaluation measures purchases only. "Looks like this" quality is judged by category consistency and visual inspection, not by user studies.
