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
def display_name(name):
    """H&M writes some names in capitals ("TORI DRESS"); show those in title case like the rest."""
    return name.title() if name.isupper() else name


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
                st.image(str(p), width="stretch", alt=display_name(r.prod_name))
            st.markdown(f"**{display_name(r.prod_name)}**")
            st.caption(f"{r.product_type_name} · {r.colour_group_name} · {r.section}")
            if badge is not None and (b := badge(r)) is not None:
                label, colour, tip = b
                st.space("stretch")
                st.badge(label, color=colour, help=tip)


def similarity_badge(r):
    return (f"Similarity {r.visual_similarity:.2f}", "gray",
            "Cosine similarity of the image embeddings: 1 means identical, 0 means unrelated.")


def goes_with_badge(r):
    # The one accented badge: a same-basket rule is the strongest signal on the page.
    if r.source == "bought together":
        return (f"Basket lift {r.lift:.1f}", "primary",
                "Bought together: often in the same basket. Lift = how many times more often than by chance.")
    return (f"Also bought · {r.score:.2f}", "gray",
            "Customers who bought this also bought it (item-item collaborative filtering, cosine).")


def hybrid_badge(r):
    return f"Score {r.hybrid_score:.2f}", "gray", "Blend of visual similarity and co-purchase score."


# ------------------------------------------------------------------ chart colours
def is_dark():
    return st.context.theme.type == "dark"


# Same fabric-dye palettes as chartCategoricalColors in .streamlit/config.toml (Plotly needs them explicitly
# when a colour map is passed).
DYES = {"light": ["#3b5b92", "#b5452f", "#c8962e", "#6f7d3a", "#2f8a86", "#7d4a77",
                  "#c06a3a", "#8c2f45", "#93a77f", "#b08a5e", "#3a3836", "#c97f8f"],
        "dark": ["#7f9ccc", "#d9765f", "#dcb258", "#a3b169", "#5fb5b0", "#b07fa9",
                 "#de9466", "#c9677f", "#b5c7a2", "#ccab82", "#a8a39b", "#e0a3b0"]}


def dye_palette():
    return DYES["dark" if is_dark() else "light"]


def muted_grey():
    """Colour for de-emphasised points (e.g. clusters other than the highlighted one)."""
    return "#3a3835" if is_dark() else "#d6d3ce"


def diverging_scale():
    """Indigo (below average) to madder (above average), with a neutral middle for the theme."""
    mid = "#2a2825" if is_dark() else "#f2f0ec"
    return [[0, "#3b5b92"], [0.5, mid], [1, "#b5452f"]]


# H&M colour_group_name -> the garment's actual colour, so the product map can draw each dot in its own colour.
GARMENT_COLOURS = {
    "Black": "#1c1c1c", "White": "#f7f7f5", "Off White": "#efebe2", "Transparent": "#dcdcdc",
    "Light Grey": "#c8c8c8", "Grey": "#8c8c8c", "Dark Grey": "#4a4a4a", "Silver": "#b8bcc2",
    "Light Beige": "#e6dcc8", "Beige": "#d4c3a3", "Dark Beige": "#b39f7e", "Greyish Beige": "#b5aa98",
    "Yellowish Brown": "#9c6b30", "Bronze/Copper": "#a0613a", "Gold": "#c9a646",
    "Light Yellow": "#f3e6a0", "Yellow": "#e8c83a", "Dark Yellow": "#b8961c", "Other Yellow": "#d9b93a",
    "Light Orange": "#f2b27a", "Orange": "#e07b2a", "Dark Orange": "#c4561c", "Other Orange": "#d9823a",
    "Light Red": "#e07a72", "Red": "#c0302b", "Dark Red": "#7a1f24", "Other Red": "#b8403a",
    "Light Pink": "#f2c4cc", "Pink": "#e48aa0", "Dark Pink": "#b0476a", "Other Pink": "#d98aa8",
    "Light Purple": "#c3a8d8", "Purple": "#7a4a9a", "Dark Purple": "#4b2a5e", "Other Purple": "#8a5aa0",
    "Light Blue": "#a9c4e0", "Blue": "#3d6bb3", "Dark Blue": "#1f2f55", "Other Blue": "#4a6fa0",
    "Light Turquoise": "#9fd8d2", "Turquoise": "#3fb0ac", "Dark Turquoise": "#1f6f6c",
    "Light Green": "#a8cf9a", "Green": "#4f8f4a", "Dark Green": "#2f4f3a", "Other Green": "#6a9a5a",
    "Greenish Khaki": "#8a8a5c", "Other": "#9a9a9a",
}
