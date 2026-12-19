import streamlit as st
from streamlit.components.v1 import html as embed
from modules.ui import header, cards, section, plot, html, note
from modules.data_loader import COLORS, TIERS
from modules.visualizations import trends, donut, hist, top
from modules.hotspot_map import build_map


@st.cache_data(show_spinner=False, max_entries=1)
def preview(sites):
    points = sites.assign(selected_count=sites.prediction_count)
    return build_map(points, preview=True).get_root().render()


def render(d, cache, error, map_page):
    r, h = d.risk, d.sites
    header("Traffic risk overview",
           "Historical model scores across road segments and accident hotspots.")
    high = h.hotspot_risk_class.eq(TIERS[0]).sum()
    cards([
        ("Total predictions", f"{d.total:,}", f"{d.accidents:,} severity · {d.accidents / d.total:.1%}", d.accidents / d.total),
        ("Risk records", f"{len(r):,}", f"{r.is_hotspot.sum():,} in hotspots · {r.is_hotspot.mean():.1%}", r.is_hotspot.mean()),
        ("Hotspots", str(len(h)), f"{high} high risk · {high / len(h):.1%}", high / len(h)),
        ("Mean risk score", f"{r.risk_prob.mean():.4f}", "Model score on a 0–1 scale", r.risk_prob.mean()),
    ])
    a, b = st.columns([1.85, 1], gap="medium")
    with a.container(border=True, key="surface_map_preview"):
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            section("Hotspot locations")
            if st.button("Explore map", icon=":material/open_in_full:", type="primary"):
                st.switch_page(map_page)
        embed(preview(h), height=332)
        html('<div class="mapkey">' + ''.join(
            f'<span><i style="background:{COLORS[t]}"></i>{t.split()[0]}</span>' for t in TIERS
        ) + '</div>')
    with b.container(border=True, key="surface_tiers"):
        section("Risk tiers", "Hotspots grouped by relative score")
        plot(donut(h))
        html('<div class="tiers">' + ''.join(
            f'<div><span><i style="background:{COLORS[t]}"></i>{t.split()[0]}</span>'
            f'<b>{n}</b><em>{n/len(h):.1%}</em></div>'
            for t in TIERS for n in [h.hotspot_risk_class.eq(t).sum()]
        ) + '</div>')
    a, b = st.columns([1.45, 1], gap="medium")
    with a.container(border=True, key="surface_overview_13"):
        section("Risk over time", "Monthly mean across all risk records")
        plot(trends({"All risk records": r}, height=286))
    with b.container(border=True, key="surface_overview_21"):
        section("Top 10 hotspots", "Ranked by mean model score")
        plot(top(h))
    with st.container(border=True, key="surface_overview_27"):
        section("Score distribution", "Records grouped by score in intervals of 0.01")
        plot(hist(r))
        cols = st.columns(3)
        av = []
        for i, flag in enumerate((1, 0)):
            sub = r[r.is_hotspot.eq(flag)]
            av.append(sub.risk_prob.mean())
            cols[i].metric("Hotspot mean" if flag else "Unassigned mean", f"{av[-1]:.6f}")
            cols[i].caption(f"{len(sub):,} records · Median {sub.risk_prob.median():.6f}")
        cols[2].metric("Difference in means", f"{av[0] - av[1]:+.6f}")
        cols[2].caption("Model score units")
    note("Scores compare locations within this study. They are not calibrated crash probabilities. "
         "All test records received a positive risk label. The scores also informed hotspot selection, "
         "so the difference between groups is descriptive.")
