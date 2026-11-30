import streamlit as st

import common as U

st.caption("A basket is everything one customer bought on one day. **Support** = share of baskets with the items; "
           "**confidence** = chance of the right-hand item given the left-hand one; **lift** above 1 means they go "
           "together more often than by chance.")

rules = U.read_csv("rules_product_type.csv")
if rules is None:
    st.info("Run notebooks/05c_market_basket.ipynb first.", icon=":material/info:")
else:
    q = st.text_input("Filter rules by product type", placeholder="e.g. Trousers, Shirt, Socks",
                      icon=":material/search:")
    r = rules if not q else rules[rules["antecedents"].str.contains(q, case=False) |
                                  rules["consequents"].str.contains(q, case=False)]
    st.dataframe(r.round(3), width="stretch", height=380, hide_index=True, alt="Association rules table")

c1, c2 = st.columns(2, gap="large")
with c1:
    U.show_plot("rules_product_type_top", "Strongest product-type rules")
with c2:
    U.show_plot("apriori_vs_fpgrowth", "Same itemsets, different speed")
    t = U.read_csv("apriori_vs_fpgrowth.csv")
    if t is not None:
        st.dataframe(t.round(3), width="stretch", hide_index=True, alt="Apriori vs FP-Growth timings")
