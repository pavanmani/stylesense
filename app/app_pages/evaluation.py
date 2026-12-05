import streamlit as st

import common as U

NUM = st.column_config.NumberColumn
BAR = st.column_config.ProgressColumn

# ------------------------------------------------------------------ recommenders on the test weeks
st.subheader("Recommenders on the held-out test weeks", anchor=False)
ev = U.read_csv("recommender_comparison.csv")
if ev is None:
    st.info("Run `python src/run_eval.py` first.", icon=":material/info:")
else:
    ev = ev.sort_values("map@12", ascending=False).reset_index(drop=True)
    best = ev.iloc[0]
    # Best model that suggests new products across the catalogue (Repurchase only re-suggests past purchases).
    broad = ev[(ev["coverage"] >= 0.5) & ~ev["model"].str.startswith("Repurchase")].iloc[0]
    base = ev[ev["model"].str.startswith("Popularity (all")]
    visual = ev[ev["model"].str.startswith("Visual similarity")].iloc[0]

    st.caption("26 Aug to 22 Sep 2020, 12 recommendations per customer. **MAP@12** is the main score: it rewards "
               "putting items the customer really bought near the top of the list. **Coverage** is the share of "
               "the catalogue a model ever recommends.")
    with st.container(horizontal=True):
        times = f" · {best['map@12'] / base['map@12'].iloc[0]:.1f}× all-time popularity" if len(base) else ""
        st.metric("Best overall, MAP@12", f"{best['map@12']:.4f}", border=True, delta=f"{best['model']}{times}",
                  delta_color="off", delta_arrow="off")
        st.metric("Best at suggesting new products, MAP@12", f"{broad['map@12']:.4f}", border=True,
                  delta=f"{broad['model']} · {broad['coverage']:.0%} coverage", delta_color="off", delta_arrow="off",
                  help="Best MAP@12 among models that recommend at least half the catalogue, "
                       "leaving out Repurchase, which only re-suggests past purchases")
        st.metric("Looks alone, MAP@12", f"{visual['map@12']:.4f}", border=True, delta=visual["model"],
                  delta_color="off", delta_arrow="off",
                  help="Visual similarity on its own: good for browsing, weak at predicting purchases")
    st.markdown(f"**{best['model']}** predicts next purchases best, but it only re-suggests what customers already "
                f"bought. **{broad['model']}** is the strongest model that also surfaces new products.")

    st.dataframe(
        ev[["model", "map@12", "hit_rate@12", "precision@12", "recall@12", "coverage"]],
        hide_index=True, width="stretch", height="content", alt="Recommender comparison on the test weeks",
        column_config={
            "model": st.column_config.TextColumn("Model"),
            "map@12": BAR("MAP@12", format="%.4f", min_value=0, max_value=float(ev["map@12"].max())),
            "hit_rate@12": NUM("Hit rate", format="percent",
                               help="Share of customers with at least one correct item in their 12"),
            "precision@12": NUM("Precision", format="%.4f"),
            "recall@12": NUM("Recall", format="%.4f"),
            "coverage": BAR("Catalogue coverage", format="percent", min_value=0, max_value=1),
        })

# ------------------------------------------------------------------ men vs women
by = U.read_csv("recommender_comparison_by_section.csv")
if by is not None:
    st.subheader("Men's and women's shoppers separately", anchor=False)
    tbl = by.pivot(index="model", columns="shoppers", values="map@12")
    tbl["gap"] = tbl["Men"] - tbl["Women"]
    tbl = tbl.sort_values("Men", ascending=False).reset_index()
    wide = tbl.loc[tbl["gap"].abs().idxmax()]
    top = max(tbl["Men"].max(), tbl["Women"].max())
    st.caption(f"Same number of men's and women's shoppers, so neither side hides behind the other. "
               f"{tbl.iloc[0]['model']} is best for both. The largest gap is {wide['model']}, which works better "
               f"for {'men' if wide['gap'] > 0 else 'women'} ({wide['Men']:.4f} vs {wide['Women']:.4f}).")
    st.dataframe(
        tbl[["model", "Men", "Women", "gap"]], hide_index=True, width="stretch", height="content",
        alt="Recommender MAP@12 for men's and women's shoppers",
        column_config={
            "model": st.column_config.TextColumn("Model"),
            "Men": BAR("MAP@12, men", format="%.4f", min_value=0, max_value=float(top)),
            "Women": BAR("MAP@12, women", format="%.4f", min_value=0, max_value=float(top)),
            "gap": NUM("Men minus women", format="%+.4f"),
        })

# ------------------------------------------------------------------ model choices
st.subheader("Model choices", anchor=False)
st.caption("How each building block was picked. Image tests use the 10 nearest neighbours of every product: "
           "a good representation finds products of the same type (or colour) there.")
TOP10 = dict(format="percent", help="Share of the 10 nearest neighbours that match the query product")

left, right = st.columns(2, gap="large")
with left:
    f = U.read_csv("feature_comparison.csv")
    if f is not None:
        st.markdown("**Image features**")
        st.caption("ResNet-50 is used: it finds the same product type far more often. The colour histogram "
                   "only wins on colour, which is all it sees.")
        st.dataframe(f, hide_index=True, width="stretch", alt="Image feature comparison", column_config={
            "features": st.column_config.TextColumn("Features"), "dims": NUM("Dimensions", format="%d"),
            "same product type @10": NUM("Same type, top 10", **TOP10),
            "same colour group @10": NUM("Same colour, top 10", **TOP10)})

    d = U.read_csv("distance_metric_comparison.csv")
    if d is not None:
        st.markdown("**Distance metrics**")
        st.caption("Accuracy barely changes with the metric; Minkowski p=3 is much slower. Cosine is used.")
        st.dataframe(d, hide_index=True, width="stretch", alt="Distance metric comparison", column_config={
            "distance": st.column_config.TextColumn("Distance"),
            "same product type @10": NUM("Same type, top 10", **TOP10),
            "search_s": NUM("Search time", format="%.1f s", help="Time to find neighbours for every product")})

with right:
    c = U.read_csv("clustering_comparison.csv")
    if c is not None:
        st.markdown("**Clustering algorithms**")
        st.caption("K-Means and Ward agree with product types about equally; K-Means is used. DBSCAN leaves "
                   f"{c['noise_share'].max():.0%} of products unclustered as noise.")
        st.dataframe(c[["algorithm", "clusters", "noise_share", "silhouette (subsample)", "ARI vs product type"]],
                     hide_index=True, width="stretch", alt="Clustering algorithm comparison", column_config={
                         "algorithm": st.column_config.TextColumn("Algorithm"), "clusters": NUM("Clusters"),
                         "noise_share": NUM("Noise", format="percent", help="Products DBSCAN leaves unclustered"),
                         "silhouette (subsample)": NUM("Silhouette", format="%.2f",
                                                       help="Cluster separation, -1 to 1; higher is better"),
                         "ARI vs product type": NUM("Matches product type", format="%.2f",
                                                    help="Adjusted Rand index: 0 is chance, 1 is a perfect match")})

    a = U.read_csv("autoencoder_comparison.csv")
    if a is not None:
        st.markdown("**Autoencoder vs PCA vs ResNet**")
        st.caption("The autoencoder trained here beats PCA on raw pixels for product type, but the pretrained "
                   "ResNet-50 is still best. All three are compressed to 128 numbers.")
        st.dataframe(a, hide_index=True, width="stretch", alt="Autoencoder vs PCA vs ResNet", column_config={
            "representation (128-d)": st.column_config.TextColumn("Representation"),
            "same product type @10": NUM("Same type, top 10", **TOP10),
            "same colour group @10": NUM("Same colour, top 10", **TOP10)})
