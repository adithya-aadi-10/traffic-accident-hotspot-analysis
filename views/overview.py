import streamlit as st
from modules.ui import header, cards, section, plot, legend, note
from modules.visualizations import trends, donut, hist, top


def render(d, cache, error):
    header(
        "Risk overview",
        "Explore historical model scores and the 78 locations identified by DBSCAN.",
    )
    r, h = d.risk, d.sites
    best = h.loc[h.risk_aware_rank.eq(1)].iloc[0]
    cards(
        [
            ("All predictions", f"{d.total:,}", f"{d.accidents:,} severity records"),
            ("Risk records", f"{len(r):,}", f"{r.is_hotspot.sum():,} assigned to hotspots"),
            (
                "Top hotspot",
                f"#{best.cluster_id}",
                f"Rank 1 · {best.risk_aware_score:.6f} mean score",
            ),
            ("Mean risk score", f"{r.risk_prob.mean():.4f}", "All risk records · 0 to 1"),
        ]
    )
    a, b = st.columns([1.8, 1], gap="medium")
    with a.container(border=True, key="surface_overview_13"):
        section(
            "Monthly risk scores",
            "Mean score across all segment-hour records. Hover for record counts.",
        )
        plot(trends({"All risk records": r}, height=262))
    with b.container(border=True, key="surface_overview_16"):
        section("Hotspots by tier", "Relative to the full set of hotspots")
        plot(donut(h))
        legend(h)
    a, b = st.columns(2, gap="medium")
    with a.container(border=True, key="surface_overview_21"):
        section("10 highest-scoring hotspots", "Original mean score by hotspot ID")
        plot(top(h))
    with b.container(border=True, key="surface_overview_24"):
        section("Score distribution", "Risk records in 0.01-wide score intervals")
        plot(hist(r))
    with st.container(border=True, key="surface_overview_27"):
        section(
            "Hotspot and unassigned records",
            "The same scores helped select candidates, so this comparison is descriptive.",
        )
        cols = st.columns([1, 1, 1])
        av = []
        for i, flag in enumerate((1, 0)):
            sub = r[r.is_hotspot.eq(flag)]
            av.append(sub.risk_prob.mean())
            cols[i].metric("Hotspot mean" if flag else "Unassigned mean", f"{av[-1]:.6f}")
            cols[i].caption(f"{len(sub):,} records · Median {sub.risk_prob.median():.6f}")
        cols[2].metric("Difference in means", f"{av[0] - av[1]:+.6f}")
        cols[2].caption("Model score units")
    note(
        "Every risk record received a positive binary label. The continuous scores support relative comparisons. They do not measure a calibrated chance of a crash."
    )
