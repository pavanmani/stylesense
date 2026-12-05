"""StyleSense: visual and basket-based fashion recommender (UMLRS mini project).

Run from the repo root:
    streamlit run app/app.py

Each page lives in app/app_pages/; shared loaders and product cards are in app/common.py.
Only the open page runs on each interaction, so switching pages stays fast.
"""
import sys
from pathlib import Path

APP = Path(__file__).resolve().parent
ROOT = APP.parent
sys.path[:0] = [str(ROOT), str(ROOT / "src"), str(APP)]

import streamlit as st

import config as C
import common as U

st.set_page_config(page_title="StyleSense", page_icon=":material/checkroom:", layout="wide")
st.logo(str(APP / "static" / ("logo_dark.svg" if st.context.theme.type == "dark" else "logo.svg")), size="large")

if not (C.ARTIFACTS / "embeddings_pca.npy").exists():
    st.error("Run the notebooks in order (see README) or pull them from the repo.", title="Artifacts are missing")
    st.stop()
if not (C.SAMPLE_DIR / "articles_s.csv").exists():
    st.error(f"Build the sample with `python src/make_sample.py` or set STYLESENSE_SAMPLE_DIR (see README). "
             f"Looked in {C.SAMPLE_DIR}.", title="Sample data not found")
    st.stop()

PAGES = APP / "app_pages"
page = st.navigation(
    [
        st.Page(PAGES / "recommend.py", title="Recommend", icon=":material/style:", default=True,
                help="Pick a product or upload a photo: see what looks like it and what customers buy with it."),
        st.Page(PAGES / "product_map.py", title="Product map", icon=":material/scatter_plot:",
                help="Every product on a 2-D map of image similarity, coloured by visual cluster, group or colour."),
        st.Page(PAGES / "customer_segments.py", title="Customer segments", icon=":material/groups:",
                help="Customer groups found from purchase behaviour, how they differ, and what each bought last week."),
        st.Page(PAGES / "basket_rules.py", title="Basket rules", icon=":material/shopping_basket:",
                help="Association rules between product types mined from baskets (Apriori / FP-Growth)."),
        st.Page(PAGES / "evaluation.py", title="Evaluation", icon=":material/leaderboard:",
                help="Every comparison table: recommenders on the test weeks, features, clustering, distances."),
        st.Page(PAGES / "about.py", title="About", icon=":material/info:", help="How StyleSense works."),
    ],
    position="top",
)

if not U.have_images():
    st.warning("Results are shown as text only. See README → Data.", title="Product images not found",
               icon=":material/hide_image:")

page.run()
