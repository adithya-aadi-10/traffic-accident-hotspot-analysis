import streamlit as st
from streamlit_folium import st_folium
from modules.ui import header, section, html, legend, plot, filters, tag
from modules.analytics import rank
from modules.visualizations import trends
from modules.explanation_generator import scoped, describe, importance, MIN_N
from modules.hotspot_map import build_map


def render(d, cache, error):
    header(
        "Hotspot map",
        "Select a marker or search by ID to inspect a location. Use the layers menu for the heatmap or offline grid.",
    )
    rows, h, info = filters(d, "map")
    left, right = st.columns([1.85, 1], gap="medium")
    with left.container(border=True, key="surface_interactive_map_12"):
        legend(h)
        search = st.selectbox(
            "Find a hotspot",
            [None] + sorted(h.cluster_id.tolist()),
            format_func=lambda i: "View all locations" if i is None else f"Hotspot #{i}",
            key="map_search",
        )
        m = build_map(h, search)
        state = st_folium(
            m,
            use_container_width=True,
            height=455,
            key=f"atlas{search}{info}",
            returned_objects=["last_object_clicked"],
        )
        point = (state or {}).get("last_object_clicked")
        selected = search if search is not None else int(h.iloc[0].cluster_id)
        if point:
            dist = (h.centroid_lat - point["lat"]) ** 2 + (h.centroid_lon - point["lng"]) ** 2
            if dist.min() < 1e-10:
                selected = int(h.loc[dist.idxmin(), "cluster_id"])
        st.caption(
            "Circles show original centroids. The heatmap weights centroids by the square root of the selected record count. Coordinates are shown as exported, including locations outside city limits."
        )
    s = h.loc[h.cluster_id == selected].iloc[0]
    sub = rows[rows.cluster_id == selected]
    with right.container(border=True, key="surface_interactive_map_28"):
        html(
            f'<div class="head"><div class="section">Hotspot #{selected}</div>{tag(s.hotspot_risk_class)}</div>'
        )
        st.caption(f"{s.centroid_lat:.6f}, {s.centroid_lon:.6f}")
        a, b = st.columns(2)
        a.metric("Original score", f"{s.risk_aware_score:.6f}")
        b.metric("Exported rank", rank(s))
        a.metric("Selected records", f"{int(s.selected_count):,}")
        b.metric("Total records", f"{int(s.prediction_count):,}")
        section("Monthly mean score", f"Filtered mean {s.selected_mean:.6f}")
        plot(trends({f"#{selected}": sub}, height=166), key="map_trend")
        section("Model explanation")
        sample = scoped(cache, sub)
        st.caption(describe(sample))
        if sample is not None and len(sample) >= MIN_N:
            st.dataframe(
                importance(sample)[["feature", "mean_signed", "share_pct"]].head(5),
                hide_index=True,
                width="stretch",
            )
