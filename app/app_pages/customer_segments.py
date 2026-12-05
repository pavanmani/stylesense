import textwrap

import numpy as np
import plotly.graph_objects as go
import streamlit as st

import segments as S
import common as U

prof, names = U.segment_profiles()
if prof is None:
    st.info("Run notebooks/05b_customer_segments.ipynb first.", icon=":material/info:")
    st.stop()
prof = prof.set_index("segment")
arts = U.current_engine().arts

st.caption("Customers grouped by K-Means on how and what they buy over the training period "
           "(recency, frequency, spend, online share, basket size, category mix, age). "
           "Names are generated from each group's profile; the table below shows what sets each one apart.")

# ------------------------------------------------------------------ one card per segment
order = prof["customers"].sort_values(ascending=False).index.tolist()
total = prof["customers"].sum()
for start in range(0, len(order), 4):
    for col, s in zip(st.columns(4), order[start:start + 4]):
        with col.container(border=True, height="stretch", gap="small"):
            st.markdown(f"#### {names[s]}")
            st.caption(f"{prof.loc[s, 'customers']:,} customers · {prof.loc[s, 'customers'] / total:.0%} of all")

# ------------------------------------------------------------------ how they differ
st.subheader("How the segments differ", anchor=False)
FEATURES = {
    "recency_days": ("Days since last purchase", "{:.0f}"), "frequency_baskets": ("Shopping trips", "{:.1f}"),
    "items_bought": ("Items bought", "{:.1f}"), "avg_basket_size": ("Items per trip", "{:.1f}"),
    "online_share": ("Bought online", "{:.0%}"),
    "age": ("Age", "{:.0f}"),
} | {c: (f"Share: {S._category(c).lower()}", "{:.0%}") for c in prof.columns if c.startswith("share_")}
cols = [c for c in FEATURES if c in prof.columns]
w = prof["customers"].to_numpy(float)
vals = prof[cols]
mean = np.average(vals, axis=0, weights=w)
std = np.sqrt(np.average((vals - mean) ** 2, axis=0, weights=w))
std[std == 0] = 1
z = ((vals - mean) / std).clip(-2, 2)
x = ["<br>".join(textwrap.wrap(names[s], 16)) for s in order]   # flat, wrapped column labels
fig = go.Figure(go.Heatmap(
    z=z.loc[order].T.to_numpy(), x=x, y=[FEATURES[c][0] for c in cols],
    text=[[FEATURES[c][1].format(vals.loc[s, c]) for s in order] for c in cols], texttemplate="%{text}",
    textfont=dict(size=13), zmin=-2, zmid=0, zmax=2, xgap=2, ygap=2,
    colorscale=U.diverging_scale(),
    colorbar=dict(title=dict(text="vs. average<br>customer"), tickvals=[-2, 0, 2],
                  ticktext=["much lower", "average", "much higher"], thickness=12),
    hovertemplate="<b>%{x}</b><br>%{y}: %{text}<extra></extra>"))
fig.update_layout(height=40 * len(cols) + 80, margin=dict(l=0, r=0, t=10, b=0),
                  xaxis=dict(side="top", tickangle=0, tickfont=dict(size=13)), yaxis=dict(autorange="reversed", tickfont=dict(size=13)))
st.plotly_chart(fig, width="stretch", alt="Heatmap of segment profiles compared with the average customer")
st.caption("Numbers are each segment's average. Colour shows how far it sits above (red) or below (blue) "
           "the average customer, in standard deviations across segments.")

# ------------------------------------------------------------------ best sellers
st.subheader("What each segment bought last week", anchor=False)
best = U.segment_bestsellers(k=8, last_days=7)
if best is None:
    st.info("Run notebooks/05b_customer_segments.ipynb first.", icon=":material/info:")
else:
    s = st.selectbox("Segment", order, key="seg_pick", persist_state="session", format_func=names.get, width=360)
    U.product_row(arts.loc[best.get(s, [])].reset_index(drop=True), ncols=8)

with st.expander("Model details", icon=":material/science:"):
    NUM = st.column_config.NumberColumn
    pct = {c: NUM(f"Share: {S._category(c).lower()}", format="percent") for c in prof.columns if c.startswith("share_")}
    shown = ["customers", "recency_days", "frequency_baskets", "items_bought", "avg_basket_size", "online_share",
             "age"] + list(pct)
    st.caption("Each segment's average customer. Spend and price are left out: the dataset only has them rescaled, "
               "so they have no real units.")
    st.dataframe(prof.loc[order, [c for c in shown if c in prof.columns]].rename(index=names), width="stretch",
                 alt="Segment profile table", column_config={
                     "_index": st.column_config.TextColumn("Segment"),
                     "customers": NUM("Customers", format="localized"),
                     "recency_days": NUM("Days since last purchase", format="%.0f"),
                     "frequency_baskets": NUM("Shopping trips", format="%.1f"),
                     "items_bought": NUM("Items bought", format="%.1f"),
                     "avg_basket_size": NUM("Items per trip", format="%.1f"),
                     "online_share": NUM("Bought online", format="percent"),
                     "age": NUM("Age", format="%.0f")} | pct)
    c1, c2 = st.columns(2)
    with c1:
        U.show_plot("segments_pca", "Segments on the first two principal components")
    with c2:
        U.show_plot("segments_k_choice", "Choosing the number of segments")
    st.caption("Segment numbers in these plots: " + " · ".join(f"{s} = {names[s]}" for s in sorted(names)))
