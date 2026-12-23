"""Reusable Streamlit controls. All state is local to the current session."""

from html import escape
import streamlit as st
from .data_loader import COLORS, TIERS
from .analytics import subset, summarize

PATHS = [
    "M4 5h16v14H4z M4 10h16M4 14.5h16M10 5v14",
    "M2 12h5l3-8 4 16 3-8h5",
    "M20 10c0 5-8 12-8 12S4 15 4 10a8 8 0 1 1 16 0M15 10a3 3 0 1 1-6 0 3 3 0 1 1 6 0",
    "M3 19V5M3 19h18M6 14l5-5 4 3 6-8M16 4h5v5",
    "M4 5h16v16H4zM8 3v4M16 3v4M4 10h16M9 14h1M14 14h1M9 17h1",
]


def icon(i):
    return f'<svg width="18" height="18" viewBox="0 0 24 24" fill="none" stroke="currentColor" stroke-width="1.8" stroke-linejoin="round" stroke-linecap="round"><path d="{PATHS[i]}"/></svg>'


def html(markup):
    st.markdown(markup, unsafe_allow_html=True)


def header(title, description, period="Oct 2016 – Aug 2019", source="Conference archive"):
    html(
        f'<div class="head titlebar"><div><div class="kicker">{icon(2)} NYC region <span> / </span> {source}</div>'
        f'<h1>{title}</h1><div class="desc">{description}</div>'
        f'<span class="period">{icon(4)} {period}</span></div></div>'
    )


def section(name, caption=""):
    html(
        f'<div class="section">{name}</div>'
        + (f'<div class="hint">{caption}</div>' if caption else "")
    )


def note(txt):
    html(f'<div class="note">{txt}</div>')


def cards(values):
    html(
        '<div class="kpis">'
        + "".join(
            f'<div class="kpi stat{i}"><div class="row">{label}<span class="glyph i{i}">{icon(i)}</span></div>'
            f'<div class="num">{number}</div><div class="sub">{sub}</div>'
            f'<div class="meter" aria-hidden="true"><i style="width:{share:.3%}"></i></div></div>'
            for i, (label, number, sub, share) in enumerate(values)
        )
        + "</div>"
    )


def legend(sites):
    html(
        '<div class="legend">'
        + "".join(
            f'<div><span class="dot" style="background:{COLORS[t]}"></span>{t.split()[0]}'
            f"<strong>{int(sites.hotspot_risk_class.eq(t).sum())}</strong></div>"
            for t in TIERS
        )
        + "</div>"
    )


def tag(tier):
    return f'<span class="tag" style="background:{COLORS[tier]}16;color:{COLORS[tier]}">{escape(tier)}</span>'


def filters(study, prefix, allow_outside=False):
    lo, hi = study.risk.datetime.min().date(), study.risk.datetime.max().date()
    with st.container(border=True, key="surface_ui_46"):
        a, b, c = st.columns([1, 1.25, 1], gap="medium")
        dates = a.date_input(
            "Date range",
            (lo, hi),
            min_value=lo,
            max_value=hi,
            key=prefix + "dates",
            format="DD/MM/YYYY",
        )
        tiers = b.multiselect(
            "Original hotspot tiers", TIERS, TIERS, key=prefix + "tiers", placeholder="Select tiers"
        )
        hours = c.slider("Hour of day · inclusive", 0, 23, (0, 23), key=prefix + "hrs")
        outside = (
            st.checkbox(
                "Include unassigned records in the risk CSV", value=True, key=prefix + "outside"
            )
            if allow_outside
            else False
        )
    if len(dates) != 2:
        st.info("Choose an end date to complete the date range.")
        st.stop()
    rows = subset(study.risk, *dates, hours, tiers, outside)
    h = summarize(study.sites, rows)
    if not len(rows):
        st.info("No records match these filters. Widen the date range or select another tier.")
        st.stop()
    description = (
        f"{dates[0]:%d %b %Y} – {dates[1]:%d %b %Y}  |  {hours[0]:02d}:00–{hours[1]:02d}:59  |  "
        + (", ".join(t.split()[0] for t in tiers) or "No tiers")
    )
    return rows, h, description


def plot(fig, key=None):
    st.plotly_chart(
        fig,
        use_container_width=True,
        theme=None,
        key=key,
        config={"displayModeBar": False, "responsive": True, "scrollZoom": False},
    )
