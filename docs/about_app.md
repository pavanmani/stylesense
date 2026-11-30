### How StyleSense works

**Data.** H&M Personalized Fashion Recommendations (Kaggle, 2022), sampled to **equal numbers of
men's and women's items**: the 4,000 best-selling Menswear and 4,000 best-selling Ladieswear articles that
have a photo, 25,000 customers who mostly buy each side, and 6 months of purchases (24 Mar to 22 Sep 2020).
The last 4 weeks are held out as the test period. Scores are reported for men's and women's shoppers separately.

**"Looks like this" (image track).**
1. A ResNet-50 pretrained on ImageNet turns each photo into 2,048 numbers (transfer learning; no H&M labels used).
2. PCA reduces them to 128 numbers with almost no loss in neighbour quality.
3. Cosine nearest neighbours give the visually similar products. An uploaded photo goes through the same two steps.
4. A **Show** filter keeps results to the query product's own section (default), men's, women's or both.
5. K-Means (k = 17) groups the catalogue into visual clusters; t-SNE draws the product map.

**"Goes with this" (transaction track).**
1. A basket is everything one customer bought on one day.
2. Association rules (Apriori / FP-Growth arithmetic: support, confidence, lift) find articles bought together.
3. Where an article has too few baskets, item-item collaborative filtering fills in
   ("customers who bought this also bought").

**Hybrid.** A slider blends visual similarity with co-purchase similarity.

**Course units covered.** Unit 1–2: K-Means, agglomerative, DBSCAN, distance metrics, WCSS, silhouette.
Unit 3: PCA, SVD, t-SNE. Unit 4: popularity, content-based, collaborative filtering, evaluation,
market basket analysis, Apriori, FP-Growth. Deep learning: pretrained CNN features, a convolutional
autoencoder trained on the product images, and item2vec.
