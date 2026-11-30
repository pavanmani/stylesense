import streamlit as st

import common as U

st.subheader("Recommenders on the held-out test weeks", anchor=False)
st.caption("26 Aug to 22 Sep 2020; metrics at 12 recommendations per customer.")
ev = U.read_csv("recommender_comparison.csv")
if ev is None:
    st.info("Run `python src/run_eval.py` first.", icon=":material/info:")
else:
    t_col, p_col = st.columns([1, 1], gap="large")
    t_col.dataframe(ev.set_index("model").round(4), width="stretch", alt="Recommender comparison table")
    with p_col:
        U.show_plot("recommender_comparison", "Recommender comparison")

by = U.read_csv("recommender_comparison_by_section.csv")
if by is not None:
    st.subheader("Men's and women's shoppers separately", anchor=False)
    st.caption("The sample has the same number of men's and women's shoppers and products. Each model is scored "
               "on both groups so neither hides behind the other.")
    k = "map@12"
    tbl = by.pivot(index="model", columns="shoppers", values=k)
    tbl["Gap (Men - Women)"] = tbl["Men"] - tbl["Women"]
    tbl = tbl.sort_values("Men", ascending=False).rename(columns={"Men": "MAP@12 men", "Women": "MAP@12 women"})
    t2, p2 = st.columns(2, gap="large")
    t2.dataframe(tbl.round(4), width="stretch", alt="Recommender MAP@12 for men's and women's shoppers")
    with p2:
        U.show_plot("recommender_comparison_by_section", "MAP@12 by shopper group")

st.subheader("Model choices", anchor=False)
TABLES = [("Image features", "feature_comparison.csv"), ("Clustering algorithms", "clustering_comparison.csv"),
          ("Distance metrics", "distance_metric_comparison.csv"),
          ("Autoencoder vs PCA vs ResNet", "autoencoder_comparison.csv")]
found = [(title, d) for title, f in TABLES if (d := U.read_csv(f)) is not None]
for start in range(0, len(found), 2):
    for col, (title, d) in zip(st.columns(2, gap="large"), found[start:start + 2]):
        with col:
            st.markdown(f"**{title}**")
            st.dataframe(d.round(3), width="stretch", hide_index=True, alt=title)
