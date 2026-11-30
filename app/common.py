"""Shared loaders and UI helpers for the StyleSense pages."""
import numpy as np
import pandas as pd
import streamlit as st

import config as C
import data as D
import segments as S
from recommend import StyleSense, available_variants

VARIANT_LABELS = {"pretrained": "Pretrained (ImageNet)", "finetuned": "Fine-tuned on H&M"}


# ------------------------------------------------------------------ loading
@st.cache_resource(show_spinner="Loading models and artifacts...")
def engine(variant="pretrained"):
    return StyleSense(variant)


def default_variant():
    variants = available_variants()
    return "finetuned" if "finetuned" in variants else variants[0]


def current_engine():
    """Engine for the image model chosen on the Recommend page (kept across pages)."""
    return engine(st.session_state.get("variant") or default_variant())


def have_images():
    return C.IMAGE_DIR.exists() and any(C.IMAGE_DIR.iterdir())


@st.cache_data(show_spinner=False)
def read_csv(name):
    p = C.RESULTS / name
    return pd.read_csv(p) if p.exists() else None


def show_plot(name, caption=None):
    p = C.PLOTS / f"{name}.png"
    if p.exists():
        st.image(str(p), caption=caption, width="stretch", alt=caption or name.replace("_", " "))


# ------------------------------------------------------------------ segments
@st.cache_data(show_spinner=False)
def segment_profiles():
    prof = read_csv("segment_profiles.csv")
    if prof is None:
        return None, {}
    return prof, S.segment_names(prof)


@st.cache_data(show_spinner="Finding each segment's best sellers...")
def segment_bestsellers(k=8, last_days=7):
    seg_path = C.ARTIFACTS / "customer_segments.csv"
    if not seg_path.exists():
        return None
    seg = pd.read_csv(seg_path, index_col=0)["segment"]
    return S.segment_popularity(D.train(), seg, k=k, last_days=last_days)


# ------------------------------------------------------------------ product cards
def product_row(df, badge=None, ncols=8, key="row"):
    """Equal-height product cards (image, name, type · colour, optional badge).

    badge: function(row) -> (label, colour, tooltip) or None."""
    if df is None or len(df) == 0:
        st.info("No results for this product.", icon=":material/search_off:")
        return
    for col, r in zip(st.columns(ncols, gap="small"), df.itertuples(index=False)):
        with col.container(border=True, height="stretch", gap="small"):
            p = D.image_path(r.article_id)
            if p.exists():
                st.image(str(p), width="stretch", alt=r.prod_name)
            st.markdown(f"**{r.prod_name}**")
            st.caption(f"{r.product_type_name} · {r.colour_group_name} · {r.section}")
            if badge is not None and (b := badge(r)) is not None:
                label, colour, tip = b
                st.space("stretch")
                st.badge(label, color=colour, help=tip)


def similarity_badge(r):
    return (f"Similarity {r.visual_similarity:.2f}", "blue",
            "Cosine similarity of the image embeddings: 1 means identical, 0 means unrelated.")


def goes_with_badge(r):
    if r.source == "bought together":
        return (f"Bought together · lift {r.lift:.1f}", "green",
                "Often in the same basket. Lift = how many times more often than by chance.")
    return (f"Also bought · {r.score:.2f}", "violet",
            "Customers who bought this also bought it (item-item collaborative filtering, cosine).")


def hybrid_badge(r):
    return f"Score {r.hybrid_score:.2f}", "orange", "Blend of visual similarity and co-purchase score."
