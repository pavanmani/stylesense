"""StyleSense: visual and basket-based fashion recommender (UMLRS mini project).

Run from the repo root:
    streamlit run app/app.py
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT), str(ROOT / "src")]

import numpy as np
import pandas as pd
import plotly.express as px
import streamlit as st
from PIL import Image

import config as C
import data as D
from recommend import StyleSense, available_variants

st.set_page_config(page_title="StyleSense", page_icon="👗", layout="wide")


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading models and artifacts...")
def engine(variant="pretrained"):
    return StyleSense(variant)


def have_images():
    return C.IMAGE_DIR.exists() and any(C.IMAGE_DIR.iterdir())


def read_csv(name):
    p = C.RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def show_plot(name, caption=None):
    p = C.PLOTS / f"{name}.png"
    if p.exists():
        st.image(str(p), caption=caption, width="stretch")


def product_row(df, score_col=None, extra_col=None, ncols=8):
    """Render a row of product cards (image + name + score)."""
    if df is None or len(df) == 0:
        st.info("No results for this product.")
        return
    cols = st.columns(ncols)
    for c, (_, r) in zip(cols, df.iterrows()):
        with c:
            p = D.image_path(r["article_id"])
            if p.exists():
                st.image(str(p), width="stretch")
            st.markdown(f"**{r['prod_name']}**  \n{r['product_type_name']} · {r['colour_group_name']}")
            if score_col and score_col in r:
                st.caption(f"{score_col.replace('_', ' ')}: {float(r[score_col]):.3f}")
            if extra_col and extra_col in r and pd.notna(r[extra_col]):
                st.caption(f"{r[extra_col]}")


if not (C.ARTIFACTS / "embeddings_pca.npy").exists():
    st.error("Artifacts are missing. Run the notebooks in order (see README) or pull them from the repo.")
    st.stop()
if not (C.SAMPLE_DIR / "articles_s.csv").exists():
    st.error(f"Sample data not found at {C.SAMPLE_DIR}. Build it with `python src/make_sample.py` "
             "or set STYLESENSE_SAMPLE_DIR (see README).")
    st.stop()

variants = available_variants()
with st.sidebar:
    st.header("Settings")
    VARIANT = st.radio(
        "Image model for 'Looks like this'", variants,
        index=variants.index("finetuned") if "finetuned" in variants else 0,
        format_func={"pretrained": "Pretrained (ImageNet ResNet-50)",
                     "finetuned": "Fine-tuned on H&M photos"}.get,
        help="Fine-tuned appears after running src/finetune.py and notebook 08.")
E = engine(VARIANT)
arts = E.arts

st.title("StyleSense")
st.caption(f"Upload or pick a product: see what **looks like it** (CNN image features) and what customers "
           f"**buy with it** (association rules + collaborative filtering). H&M data, {C.INDEX_GROUP}, {len(arts):,} articles.")
if not have_images():
    st.warning("Product images not found, so results are shown as text only. See README → Data.")

tabs = st.tabs(["Recommend", "Product map", "Customer segments", "Basket rules", "Evaluation", "About"])

# ------------------------------------------------------------------ 1. Recommend
with tabs[0]:
    left, right = st.columns([1, 3])
    with left:
        mode = st.radio("Query", ["Pick a product", "Upload a photo"], horizontal=True)
        query, anchor = None, None
        if mode == "Pick a product":
            types = sorted(arts["product_type_name"].unique())
            default = types.index("Dress") if "Dress" in types else 0
            ptype = st.selectbox("Product type", types, index=default)
            subset = arts[arts["product_type_name"] == ptype]
            if "pick" not in st.session_state or st.session_state.get("pick_type") != ptype:
                st.session_state.pick = subset["article_id"].iloc[0]
                st.session_state.pick_type = ptype
            if st.button("Random product of this type"):
                st.session_state.pick = subset.sample(1)["article_id"].iloc[0]
            options = subset["article_id"].tolist()
            label = dict(zip(subset["article_id"], subset["prod_name"] + " · " + subset["colour_group_name"]))
            aid = st.selectbox("Product", options, index=options.index(st.session_state.pick),
                               format_func=lambda a: f"{label[a]} ({a})")
            st.session_state.pick = aid
            query = anchor = aid
            if D.image_path(aid).exists():
                st.image(str(D.image_path(aid)), width="stretch")
            c, name = E.cluster_of(aid)
            st.caption(f"Visual cluster {c}: **{name}**")
        else:
            up = st.file_uploader("Photo of a garment (JPG/PNG)", type=["jpg", "jpeg", "png"])
            st.caption("Works best with a single garment on a plain background, like a catalogue photo.")
            if up is not None:
                query = Image.open(up).convert("RGB")
                st.image(query, width="stretch")
        k = st.slider("Results per row", 4, 8, 8)

    with right:
        if query is None:
            st.info("Upload a photo to start.")
        else:
            with st.spinner("Finding similar products..."):
                try:
                    sim = E.similar_items(query, k=k)
                except Exception as exc:  # noqa: BLE001  (torch or weights missing for uploads)
                    st.error(f"Could not embed the photo: {exc}")
                    st.stop()
            if anchor is None:
                anchor = sim["article_id"].iloc[0]
                c, name = E.cluster_of(anchor)
                st.caption(f"Nearest catalogue product is in visual cluster {c}: **{name}**")
            st.subheader("Looks like this")
            st.caption("Nearest neighbours by cosine similarity of ResNet-50 image embeddings (PCA, 128-d), "
                       + ("layer4 fine-tuned on H&M photos." if VARIANT == "finetuned" else "ImageNet weights."))
            product_row(sim, "visual_similarity", ncols=k)

            st.subheader("Goes with this")
            note = "" if anchor == query else f" (for the top visual match, {arts.loc[E.ids.get_loc(anchor), 'prod_name']})"
            st.caption("Bought in the same basket (ranked by lift), then customers-who-bought-this-also-bought "
                       f"(item-item collaborative filtering){note}.")
            gw = E.goes_with(anchor, k=k, exclude=E.ids.get_indexer(sim["article_id"]))
            if len(gw):
                gw["detail"] = np.where(gw["source"] == "bought together",
                                        "bought together · lift " + gw["lift"].map("{:.1f}".format),
                                        "also bought (CF) · cos " + gw["score"].map("{:.3f}".format))
            product_row(gw, extra_col="detail", ncols=k)

            with st.expander("Hybrid: blend both signals"):
                alpha = st.slider("Weight on visual similarity", 0.0, 1.0, 0.5, 0.05,
                                  help="1 = only looks, 0 = only co-purchase behaviour")
                product_row(E.hybrid(anchor, alpha=alpha, k=k), "hybrid_score", ncols=k)

# ------------------------------------------------------------------ 2. Product map
with tabs[1]:
    labels, names = E.clusters
    xy = E.tsne
    m = arts[["article_id", "prod_name", "product_type_name", "product_group_name", "colour_group_name"]].copy()
    m["x"], m["y"] = xy[:, 0], xy[:, 1]
    m["cluster"] = [f"{c}: {names.get(c, c)}" for c in labels]
    colour_by = st.radio("Colour by", ["cluster", "product_group_name", "colour_group_name"], horizontal=True,
                         format_func=lambda s: {"cluster": "K-Means cluster", "product_group_name": "product group",
                                                "colour_group_name": "colour"}[s])
    fig = px.scatter(m, x="x", y="y", color=colour_by, hover_data=["prod_name", "product_type_name", "colour_group_name"],
                     height=650, render_mode="webgl")
    fig.update_traces(marker=dict(size=3, opacity=0.7))
    fig.update_layout(xaxis_visible=False, yaxis_visible=False, legend=dict(font=dict(size=10)))
    st.plotly_chart(fig, width="stretch")
    st.caption("t-SNE (perplexity 30) of the image embeddings. Labels were never used to build the map.")

    cl = st.selectbox("Show a cluster", sorted(set(labels)), format_func=lambda c: f"{c}: {names.get(c, c)}")
    members = arts.loc[labels == cl].sample(min(16, int((labels == cl).sum())), random_state=C.SEED)
    st.write(f"{int((labels == cl).sum())} articles in this cluster; random sample:")
    for s in range(0, len(members), 8):
        product_row(members.iloc[s:s + 8], ncols=8)

# ------------------------------------------------------------------ 3. Segments
with tabs[2]:
    prof = read_csv("segment_profiles.csv")
    if prof is not None:
        st.subheader("Customer segments (K-Means on behaviour)")
        st.dataframe(prof.set_index("segment"), width="stretch")
        c1, c2 = st.columns(2)
        with c1:
            show_plot("segment_profiles_heatmap", "How each segment differs from the average customer")
        with c2:
            show_plot("segments_pca", "Segments on the first two principal components")
        seg_path = C.ARTIFACTS / "customer_segments.csv"
        if seg_path.exists():
            import segments as S
            seg = pd.read_csv(seg_path, index_col=0)["segment"]
            s = st.selectbox("Top recent items for segment", sorted(seg.unique()))
            items = S.segment_popularity(D.train(), seg, k=8, last_days=7)[s]
            product_row(arts.loc[items].reset_index(drop=True), ncols=8)
    else:
        st.info("Run notebooks/05b_customer_segments.ipynb first.")

# ------------------------------------------------------------------ 4. Rules
with tabs[3]:
    st.subheader("Association rules between product types")
    st.caption("Basket = all items one customer bought on one day. Support = share of baskets; "
               "confidence = P(consequent | antecedent); lift > 1 = positive association.")
    rules = read_csv("rules_product_type.csv")
    if rules is not None:
        q = st.text_input("Filter (e.g. Bikini, Dress, Bra)")
        r = rules if not q else rules[rules["antecedents"].str.contains(q, case=False) |
                                       rules["consequents"].str.contains(q, case=False)]
        st.dataframe(r.round(3), width="stretch", height=380)
    c1, c2 = st.columns(2)
    with c1:
        show_plot("rules_product_type_top")
    with c2:
        show_plot("apriori_vs_fpgrowth", "Same itemsets, different speed")
    t = read_csv("apriori_vs_fpgrowth.csv")
    if t is not None:
        st.dataframe(t.round(3), width="stretch")

# ------------------------------------------------------------------ 5. Evaluation
with tabs[4]:
    st.subheader("Recommenders on the held-out test weeks (26 Aug to 22 Sep 2020)")
    ev = read_csv("recommender_comparison.csv")
    if ev is not None:
        st.dataframe(ev.set_index("model").round(4), width="stretch")
        show_plot("recommender_comparison")
    else:
        st.info("Run `python src/run_eval.py` first.")
    for title, f in [("Image features", "feature_comparison.csv"), ("Clustering algorithms", "clustering_comparison.csv"),
                     ("Distance metrics", "distance_metric_comparison.csv"), ("Autoencoder vs PCA vs ResNet", "autoencoder_comparison.csv")]:
        d = read_csv(f)
        if d is not None:
            st.markdown(f"**{title}**")
            st.dataframe(d.round(3), width="stretch")

# ------------------------------------------------------------------ 6. About
with tabs[5]:
    st.markdown((ROOT / "docs" / "about_app.md").read_text(encoding="utf-8")
                if (ROOT / "docs" / "about_app.md").exists() else "See README.md")
