import numpy as np
import plotly.express as px
import streamlit as st

import config as C
import common as U

E = U.current_engine()
arts = E.arts
labels, names = E.clusters
cluster_ids = sorted(set(int(c) for c in labels))
cluster_label = {c: f"{c}: {names.get(c, c)}" for c in cluster_ids}

st.caption("Each dot is one product, placed by t-SNE so that products whose photos look alike sit close together. "
           "No product labels were used to build the map: the clusters come from the images alone.")

COLOUR_BY = {"cluster": "Visual cluster", "section": "Men / Women", "product_group_name": "Product group",
             "colour_group_name": "Colour"}
ctl1, ctl2 = st.columns([2, 3], vertical_alignment="bottom")
colour_by = ctl1.segmented_control("Colour by", list(COLOUR_BY), key="map_colour", default="cluster", required=True,
                                   persist_state="session", format_func=COLOUR_BY.get)
focus = ctl2.selectbox("Highlight a cluster", cluster_ids, index=None, key="map_focus", persist_state="session",
                       format_func=cluster_label.get, placeholder="All clusters",
                       help="Greys out the other products and shows sample photos from this cluster below.")

m = arts[["article_id", "prod_name", "product_type_name", "product_group_name", "colour_group_name", "section"]].copy()
m["prod_name"] = m["prod_name"].map(U.display_name)
m["x"], m["y"] = E.tsne[:, 0], E.tsne[:, 1]
m["cluster"] = [cluster_label[int(c)] for c in labels]
m["Type"], m["Colour"], m["Cluster"] = m["product_type_name"], m["colour_group_name"], m["cluster"]  # hover text
OTHER = "Other clusters"
if focus is not None:
    m[colour_by] = np.where(labels == focus, m[colour_by], OTHER)

if colour_by == "cluster":
    order = [cluster_label[c] for c in cluster_ids]
else:  # largest groups first, so the legend reads top-down by size
    order = m.loc[m[colour_by] != OTHER, colour_by].value_counts().index.tolist()
if colour_by == "colour_group_name":    # each dot in the garment's own colour
    colour_map = {g: U.GARMENT_COLOURS.get(g, "#9a9a9a") for g in order}
else:
    palette = U.dye_palette()
    colour_map = {g: palette[i % len(palette)] for i, g in enumerate(order)}
colour_map[OTHER] = U.muted_grey()
order = ([OTHER] if focus is not None else []) + order          # grey layer drawn first, underneath

fig = px.scatter(m, x="x", y="y", color=colour_by, category_orders={colour_by: order},
                 color_discrete_map=colour_map, render_mode="webgl", height=640,
                 hover_name="prod_name",
                 hover_data={"Type": True, "Colour": True, "Cluster": True, "x": False, "y": False, colour_by: False})
fig.update_traces(marker=dict(size=5, opacity=0.85))
if colour_by == "colour_group_name":    # a hairline keeps white garments visible on light, black on dark
    fig.update_traces(marker_line=dict(width=0.5, color="rgba(128,128,128,0.55)"))
fig.for_each_trace(lambda t: t.update(marker_opacity=0.35, hoverinfo="skip", hovertemplate=None)
                   if t.name == OTHER else None)
fig.update_layout(
    xaxis_visible=False, yaxis_visible=False, margin=dict(l=0, r=0, t=10, b=0),
    legend=dict(title=dict(text=COLOUR_BY[colour_by], font=dict(size=15)), font=dict(size=14),
                itemsizing="constant", tracegroupgap=2, bgcolor="rgba(0,0,0,0)"),
    hoverlabel=dict(font_size=13))
st.plotly_chart(fig, width="stretch", alt=f"t-SNE map of {len(m):,} products coloured by {COLOUR_BY[colour_by].lower()}")
st.caption(":material/mouse: Hover a dot for the product. Click a legend entry to hide it, double-click to show "
           "only that one. Drag to zoom, double-click the map to reset. t-SNE perplexity 30.")

if focus is not None:
    in_cluster = labels == focus
    st.subheader(cluster_label[focus], anchor=False)
    members = arts.loc[in_cluster].sample(min(16, int(in_cluster.sum())), random_state=C.SEED)
    st.caption(f"{int(in_cluster.sum()):,} products in this cluster; a random sample:")
    for s in range(0, len(members), 8):
        U.product_row(members.iloc[s:s + 8], ncols=8)
