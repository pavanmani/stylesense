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
