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
           "Names are generated from each group's profile.")

# ------------------------------------------------------------------ one card per segment
ICONS = {"Tops": "apparel", "Bottoms": "styler", "Accessories": "eyeglasses", "Underwear": "dry_cleaning",
         "Socks & tights": "steps", "Swimwear": "pool", "Frequent": "star"}
order = prof["customers"].sort_values(ascending=False).index.tolist()
total = prof["customers"].sum()
for start in range(0, len(order), 3):
    for col, s in zip(st.columns(3), order[start:start + 3]):
        icon = next((v for k, v in ICONS.items() if names[s].startswith(k)), "person")
        with col.container(border=True, height="stretch"):
            st.markdown(f"#### :material/{icon}: {names[s]}")
            st.badge(f"{prof.loc[s, 'customers']:,} customers · {prof.loc[s, 'customers'] / total:.0%}", color="gray")
            st.caption(S.segment_blurb(prof, s))

# ------------------------------------------------------------------ how they differ
st.subheader("How the segments differ", anchor=False)
FEATURES = {
    "recency_days": ("Days since last purchase", "{:.0f}"), "frequency_baskets": ("Shopping trips", "{:.1f}"),
    "items_bought": ("Items bought", "{:.1f}"), "avg_basket_size": ("Items per trip", "{:.1f}"),
    "avg_price": ("Average price (scaled)", "{:.3f}"), "online_share": ("Bought online", "{:.0%}"),
    "age": ("Age", "{:.0f}"),
} | {c: (f"Share: {S._category(c).lower()}", "{:.0%}") for c in prof.columns if c.startswith("share_")}
cols = [c for c in FEATURES if c in prof.columns]
w = prof["customers"].to_numpy(float)
vals = prof[cols]
mean = np.average(vals, axis=0, weights=w)
std = np.sqrt(np.average((vals - mean) ** 2, axis=0, weights=w))
std[std == 0] = 1
z = ((vals - mean) / std).clip(-2, 2)
x = [names[s] for s in order]
fig = go.Figure(go.Heatmap(
    z=z.loc[order].T.to_numpy(), x=x, y=[FEATURES[c][0] for c in cols],
    text=[[FEATURES[c][1].format(vals.loc[s, c]) for s in order] for c in cols], texttemplate="%{text}",
    textfont=dict(size=13), zmin=-2, zmid=0, zmax=2, xgap=2, ygap=2,
    colorscale=[[0, "#4F7FC2"], [0.5, "#F2F2F2"], [1, "#D9664A"]],
    colorbar=dict(title=dict(text="vs. average<br>customer"), tickvals=[-2, 0, 2],
                  ticktext=["much lower", "average", "much higher"], thickness=12),
    hovertemplate="<b>%{x}</b><br>%{y}: %{text}<extra></extra>"))
fig.update_layout(height=40 * len(cols) + 80, margin=dict(l=0, r=0, t=10, b=0),
                  xaxis=dict(side="top", tickfont=dict(size=13)), yaxis=dict(autorange="reversed", tickfont=dict(size=13)))
st.plotly_chart(fig, width="stretch", alt="Heatmap of segment profiles compared with the average customer")
st.caption("Numbers are each segment's average. Colour shows how far it sits above (red) or below (blue) "
           "the average customer, in standard deviations across segments.")

# ------------------------------------------------------------------ best sellers
st.subheader("What each segment bought last week", anchor=False)
best = U.segment_bestsellers(k=8, last_days=7)
if best is None:
    st.info("Run notebooks/05b_customer_segments.ipynb first.", icon=":material/info:")
else:
    s = st.segmented_control("Segment", order, key="seg_pick", default=order[0], required=True,
                             persist_state="session", format_func=names.get, label_visibility="collapsed")
    U.product_row(arts.loc[best.get(s, [])].reset_index(drop=True), ncols=8)

with st.expander("Model details", icon=":material/science:"):
    st.dataframe(prof.rename(index=names), width="stretch", alt="Segment profile table")
    c1, c2 = st.columns(2)
    with c1:
        U.show_plot("segments_pca", "Segments on the first two principal components")
    with c2:
        U.show_plot("segments_k_choice", "Choosing the number of segments")
    st.caption("Segment numbers in these plots: " + " · ".join(f"{s} = {names[s]}" for s in sorted(names)))
