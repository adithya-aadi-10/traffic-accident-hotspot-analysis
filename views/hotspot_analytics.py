import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from modules.ui import header, filters, section, plot, html, tag
from modules.analytics import rank
from modules.visualizations import top, trends, style, TEAL
from modules.explanation_generator import scoped, describe, importance, MIN_N, NAMES, UNITS


def render(d, cache, error):
    header(
        "Hotspot analytics",
        "Compare locations using the original scores and a historical time window.",
    )
    rows, h, info = filters(d, "analysis")
    st.caption(
        f"{len(h)} hotspots · {len(rows):,} selected records · Original ranks are available for the first 30 only."
    )
    a, b, c = st.tabs(["Compare locations", "Rankings & table", "Time & environment"])
    with a:
        if len(h) < 2:
            st.info("Include at least two hotspots for a comparison.")
        else:
            ids = h.cluster_id.tolist()
            s1, s2 = st.columns(2, gap="medium")
            first = s1.selectbox("First hotspot", ids, format_func=lambda i: f"Hotspot #{i}")
            second = s2.selectbox(
                "Second hotspot",
                [i for i in ids if i != first],
                format_func=lambda i: f"Hotspot #{i}",
            )
            groups = {}
            for col, i in [(s1, first), (s2, second)]:
                site = h[h.cluster_id == i].iloc[0]
                groups[f"#{i}"] = rows[rows.cluster_id == i]
                with col.container(border=True, key=f"surface_hotspot_analytics_{i}"):
                    html(
                        f'<div class="head"><div class="section">#{i} · {rank(site) if pd.isna(site.risk_aware_rank) else "Rank " + rank(site)}</div>{tag(site.hotspot_risk_class)}</div>'
                    )
                    v, w = st.columns(2)
                    v.metric("Original score", f"{site.risk_aware_score:.6f}")
                    w.metric("Filtered mean", f"{site.selected_mean:.6f}")
                    st.caption(
                        f"{int(site.selected_count):,} of {site.prediction_count:,} records · {site.centroid_lat:.5f}, {site.centroid_lon:.5f}"
                    )
                    sample = scoped(cache, groups[f"#{i}"])
                    if sample is not None:
                        st.write(describe(sample))
                        if len(sample) >= MIN_N:
                            st.dataframe(
                                importance(sample).head(5)[["feature", "mean_signed", "share_pct"]],
                                hide_index=True,
                            )
            with st.container(border=True, key="surface_hotspot_analytics_37"):
                section(
                    "Selected locations over time",
                    "Missing months indicate that no records are available for that location.",
                )
                metric = st.radio(
                    "Monthly measure", ["Mean score", "Record count"], horizontal=True
                )
                plot(trends(groups, measure="score" if metric == "Mean score" else "count"))
    with b:
        with st.container(border=True, key="surface_hotspot_analytics_42"):
            n = st.radio("Show", ["Top 10", "Top 20"], horizontal=True)
            section(
                "Highest original scores in the selection",
                "Filters affect inclusion only. The ordering follows the full-period scores.",
            )
            plot(top(h, 20 if n == "Top 20" else 10))
        with st.container(border=True, key="surface_hotspot_analytics_46"):
            section(
                "Hotspot summary",
                "Click a column to sort. Blank ranks fall outside the archived top 30.",
            )
            fields = [
                "cluster_id",
                "risk_aware_rank",
                "hotspot_risk_class",
                "risk_aware_score",
                "prediction_count",
                "selected_count",
                "selected_mean",
                "centroid_lat",
                "centroid_lon",
            ]
            t = h[fields].copy()
            t.columns = [
                "ID",
                "Rank",
                "Tier",
                "Original score",
                "Original n",
                "Filtered n",
                "Filtered mean",
                "Latitude",
                "Longitude",
            ]
            st.dataframe(t, hide_index=True, height=410, width="stretch")
    with c:
        with st.container(border=True, key="surface_hotspot_analytics_53"):
            period = st.radio("Group by", ["Hour", "Weekday", "Month"], horizontal=True)
            section(
                "Mean score across selected records", "Times use the timestamps in the source file."
            )
            plot(trends({"Selected": rows}, period))
            plot(trends({"Record count": rows}, period, height=180, measure="count"))
        with st.container(border=True, key="surface_hotspot_analytics_58"):
            section("Weather and model scores")
            sample = scoped(cache, rows)
            if sample is None or sample.empty:
                st.info(
                    "Weather columns are absent from the predictions CSV. A verified explanation archive supplies the corresponding model inputs."
                )
            else:
                k = st.selectbox(
                    "Weather input", [2, 3, 4, 5], format_func=lambda i: f"{NAMES[i]} ({UNITS[i]})"
                )
                end = np.stack(sample.history)[:, -1, k]
                fig = go.Figure(
                    go.Scattergl(
                        x=end.tolist(),
                        y=sample.risk_prob.tolist(),
                        mode="markers",
                        marker=dict(color=TEAL, opacity=0.56),
                    )
                )
                plot(
                    style(fig)
                    .update_xaxes(title=NAMES[k] + " (" + UNITS[k] + ")")
                    .update_yaxes(title="Risk score")
                )
                st.caption(
                    f"{len(end)} explained windows · Last input step only. This selected sample can overrepresent small hotspots."
                )
