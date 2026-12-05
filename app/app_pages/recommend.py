import streamlit as st
from PIL import Image

import config as C
import data as D
import common as U

K = 8  # products per row
# Opening product: a men's shirt whose lookalikes are all shirts and whose "goes with" row is all
# same-basket matches (trousers, T-shirt, polo, hoodie). Falls back to the first dress if missing.
DEFAULT_PICK = "0666392016"  # Lucas linen shirt, light beige

variants = U.available_variants()
if st.session_state.get("variant") not in variants:
    st.session_state.variant = U.default_variant()

st.caption(f"Pick or upload a product: see what **looks like it** (CNN image features) and what customers "
           f"**buy with it** (association rules + collaborative filtering). H&M {C.INDEX_GROUP}, "
           f"{len(U.current_engine().arts):,} articles.")

# ------------------------------------------------------------------ query bar
with st.container(border=True):
    img_col, ctl_col = st.columns([1, 6], gap="medium")
    with ctl_col:
        with st.container(horizontal=True, gap="large"):
            mode = st.segmented_control(
                "Search by", ["pick", "upload"], key="mode", default="pick", required=True, persist_state="session",
                format_func={"pick": ":material/list: Pick a product", "upload": ":material/upload: Upload a photo"}.get)
            show = st.segmented_control(
                "Show", ["same", "Men", "Women", "both"], key="show", default="same", required=True,
                persist_state="session",
                format_func={"same": "Same section", "Men": "Men", "Women": "Women", "both": "Both"}.get,
                help="Which side of the catalogue 'Looks like this' and the hybrid may return. "
                     "'Same section' stays with the query product's own section.")
            variant = st.segmented_control(
                "Image model for 'Looks like this'", variants, key="variant", required=True, persist_state="session",
                format_func=U.VARIANT_LABELS.get,
                help="Pretrained: ResNet-50 with ImageNet weights. Fine-tuned: its last block re-trained on H&M "
                     "photos (appears after running src/finetune.py and notebook 08).")
        E = U.engine(variant)
        arts = E.arts
        query = anchor = None

        if mode == "pick":
            types = sorted(arts["product_type_name"].unique())

            def first_of_type():
                sub = arts.loc[arts["product_type_name"] == st.session_state.ptype, "article_id"]
                st.session_state.pick = sub.iloc[0]

            def random_of_type():
                sub = arts.loc[arts["product_type_name"] == st.session_state.ptype, "article_id"]
                st.session_state.pick = sub.sample(1).iloc[0]

            if st.session_state.get("ptype") not in types:
                if DEFAULT_PICK in E.ids:
                    st.session_state.ptype = arts.loc[E.ids.get_loc(DEFAULT_PICK), "product_type_name"]
                    st.session_state.pick = DEFAULT_PICK
                else:
                    st.session_state.ptype = "Dress" if "Dress" in types else types[0]
            subset = arts[arts["product_type_name"] == st.session_state.ptype]
            if st.session_state.get("pick") not in set(subset["article_id"]):
                st.session_state.pick = subset["article_id"].iloc[0]
            label = dict(zip(subset["article_id"], subset["prod_name"].map(U.display_name) + " · " + subset["colour_group_name"]))

            type_col, prod_col, btn_col = st.columns([2, 4, 1.2], vertical_alignment="bottom")
            type_col.selectbox("Product type", types, key="ptype", on_change=first_of_type, persist_state="session")
            prod_col.selectbox("Product", subset["article_id"].tolist(), key="pick", persist_state="session",
                               format_func=lambda a: f"{label[a]} ({a})")
            btn_col.button("Random", icon=":material/casino:", on_click=random_of_type, width="stretch",
                           help="Pick a random product of this type")
            query = anchor = st.session_state.pick
            c, name = E.cluster_of(anchor)
            st.caption(f":material/category: Visual cluster {c}: **{name}**")
            with img_col:
                if D.image_path(anchor).exists():
                    st.image(str(D.image_path(anchor)), width="stretch", alt=label[anchor])
        else:
            up = st.file_uploader("Photo of a garment (JPG/PNG)", type=["jpg", "jpeg", "png"],
                                  help="Works best with a single garment on a plain background, like a catalogue photo.")
            if up is not None:
                query = Image.open(up).convert("RGB")
                with img_col:
                    st.image(query, width="stretch", alt="Uploaded photo")

if query is None:
    st.info("Upload a photo to start.", icon=":material/upload:")
    st.stop()

# ------------------------------------------------------------------ results
if show in ("Men", "Women"):
    section = show
elif show == "same" and isinstance(query, str):
    section = arts.loc[E.ids.get_loc(query), "section"]
else:
    section = None          # "Both", or an uploaded photo (no known section)
with st.spinner("Finding similar products..."):
    try:
        sim = E.similar_items(query, k=K, section=section)
    except Exception as exc:  # noqa: BLE001  (torch or weights missing for uploads)
        st.error(str(exc), title="Could not embed the photo")
        st.stop()
if anchor is None:
    anchor = sim["article_id"].iloc[0]
    c, name = E.cluster_of(anchor)
    with ctl_col:
        st.caption(f":material/category: Nearest catalogue product is in visual cluster {c}: **{name}**")

st.subheader("Looks like this", anchor=False)
st.caption("Nearest neighbours by cosine similarity of ResNet-50 image embeddings (PCA, 128-d), "
           + ("last block fine-tuned on H&M photos." if variant == "finetuned" else "ImageNet weights."))
U.product_row(sim, U.similarity_badge, ncols=K)

st.subheader("Goes with this", anchor=False)
note = "" if anchor == query else f" Shown for the top visual match, {U.display_name(arts.loc[E.ids.get_loc(anchor), 'prod_name'])}."
st.caption("Bought in the same basket (ranked by lift), then customers-who-bought-this-also-bought "
           f"(item-item collaborative filtering).{note}")
gw = E.goes_with(anchor, k=K, exclude=E.ids.get_indexer(sim["article_id"]))
U.product_row(gw, U.goes_with_badge, ncols=K)

with st.expander("Hybrid: blend both signals", icon=":material/tune:"):
    alpha = st.slider("Weight on visual similarity", 0.0, 1.0, 0.5, 0.05,
                      help="1 = only looks, 0 = only co-purchase behaviour")
    U.product_row(E.hybrid(anchor, alpha=alpha, k=K, section=section), U.hybrid_badge, ncols=K)
