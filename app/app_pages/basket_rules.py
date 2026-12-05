import streamlit as st

import common as U

NUM = st.column_config.NumberColumn

# ------------------------------------------------------------------ rules
st.subheader("What shoppers buy together", anchor=False)
st.caption("A basket is everything one customer bought on one day. **Support** is the share of baskets with "
           "both sides; **confidence** is how often the right side is in the basket when the left side is; "
           "**lift** above 1 means they go together more often than by chance.")

rules = U.read_csv("rules_product_type.csv")
if rules is None:
    st.info("Run notebooks/05c_market_basket.ipynb first.", icon=":material/info:")
else:
    # A→B and B→A share support and lift; keep each pair once, in the direction with the higher confidence.
    pair = [frozenset([a, c]) for a, c in zip(rules["antecedents"], rules["consequents"])]
    once = (rules.assign(_pair=pair).sort_values("confidence", ascending=False)
            .drop_duplicates("_pair").drop(columns="_pair").sort_values("lift", ascending=False))

    q = st.text_input("Filter by product type", placeholder="Trousers, Shirt, Socks", icon=":material/search:")
    r = once if not q else once[once["antecedents"].str.contains(q, case=False) |
                                once["consequents"].str.contains(q, case=False)]
    st.caption(f"{len(r):,} of {len(once):,} rules, strongest first. Each pair is shown once, in the direction "
               "with the higher confidence.")
    st.dataframe(r, width="stretch", height=380, hide_index=True, alt="Association rules between product types",
                 column_config={
                     "antecedents": st.column_config.TextColumn("If the basket has"),
                     "consequents": st.column_config.TextColumn("it often also has"),
                     "support": NUM("Support", format="percent"),
                     "confidence": NUM("Confidence", format="percent"),
                     "lift": st.column_config.ProgressColumn("Lift", format="%.1f×", min_value=0,
                                                             max_value=float(once["lift"].max()))})

# ------------------------------------------------------------------ algorithms
t = U.read_csv("apriori_vs_fpgrowth.csv")
if t is not None:
    st.subheader("Apriori vs FP-Growth", anchor=False)
    same = "Both find exactly the same itemsets in every run." if t["same_itemsets"].all() else \
        "The two algorithms disagree on some runs."
    big = t.loc[t["itemsets"].idxmax()]
    small = t[t["level"] == "product type"]
    st.caption(f"{same} With only a few product types, Apriori is quicker "
               f"({small['apriori_s'].max():.1f} s at most vs about {small['fpgrowth_s'].median():.1f} s). "
               f"At article level with {big['itemsets']:,} itemsets, Apriori took {big['apriori_s']:.0f} s and "
               f"FP-Growth {big['fpgrowth_s']:.0f} s, about {big['apriori_s'] / big['fpgrowth_s']:.0f}× faster.")
    st.dataframe(t[["level", "min_support", "itemsets", "apriori_s", "fpgrowth_s"]], hide_index=True,
                 width="stretch", height="content", alt="Apriori vs FP-Growth run times",
                 column_config={
                     "level": st.column_config.TextColumn("Items mined"),
                     "min_support": NUM("Minimum support", format="%.4g"),
                     "itemsets": NUM("Itemsets found", format="localized"),
                     "apriori_s": NUM("Apriori", format="%.1f s"),
                     "fpgrowth_s": NUM("FP-Growth", format="%.1f s")})
