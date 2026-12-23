"""Single-page A4 reports, drawn as vectors. No browser or chart server required."""

from io import BytesIO
from datetime import date
import textwrap
import numpy as np
from reportlab.pdfgen.canvas import Canvas
from reportlab.lib.colors import HexColor
from reportlab.lib.pagesizes import A4
from .data_loader import TITLE, TIERS, require
COLORS = dict(zip(TIERS, ["#B22B43","#935606","#067360"]))
from .analytics import series, rank
from .explanation_generator import scoped, describe, MIN_N, importance

NAVY = "#102941"
TEAL = "#087F79"
MUTED = "#486379"
PALE = "#F0F5F8"


def report(rows, sites, scope, cache=None, site_id=None):
    rows = rows.loc[rows.cluster_id >= 0]
    if site_id is not None:
        sites = sites.loc[sites.cluster_id == site_id]
        rows = rows.loc[rows.cluster_id == site_id]
    require(len(rows) and len(sites), "No assigned records for the requested PDF")
    f = BytesIO()
    p = Canvas(f, pagesize=A4)
    p.setTitle(TITLE)
    p.setAuthor("Traffic Atlas | ICMLDE 1468")
    W, H = A4

    def box(x, y, w, h, color, r=0):
        p.setFillColor(HexColor(color))
        p.roundRect(x, H - y - h, w, h, r, stroke=0, fill=1)

    def txt(x, y, t, size=10, bold=False, color=NAVY, align="left"):
        p.setFont("Helvetica-Bold" if bold else "Helvetica", size)
        p.setFillColor(HexColor(color))
        {"left": p.drawString, "center": p.drawCentredString, "right": p.drawRightString}[align](
            x, H - y, str(t)
        )

    def line(x1, y1, x2, y2, color=TEAL, weight=1):
        p.setStrokeColor(HexColor(color))
        p.setLineWidth(weight)
        p.line(x1, H - y1, x2, H - y2)

    def para(y, t):
        for j, part in enumerate(textwrap.wrap(t, width=103)):
            txt(44, y + j * 13, part, 9.4, False, MUTED)

    site = sites.iloc[0]
    single = site_id is not None
    title = f"Hotspot #{site_id}  /  {site.hotspot_risk_class}" if single else "Hotspot analysis"
    box(0, 0, W, 108, NAVY)
    box(0, 0, 7, 108, "#52D7BD")
    txt(40, 28, "TRAFFIC ATLAS    /    HISTORICAL ANALYSIS", 9, True, "#70E3CC")
    txt(W - 38, 28, date.today().strftime("%d %b %Y"), 9, False, "#C6D8E6", "right")
    txt(40, 62, title, 23, True, "#FFFFFF")
    txt(40, 87, TITLE, 10, False, "#E3EBF4")
    txt(40, 132, scope.replace("–", "-"), 9, True, MUTED)
    metrics = [
        ("Selected records", f"{len(rows):,}"),
        ("Filtered mean", f"{rows.risk_prob.mean():.6f}"),
        ("Original score", f"{site.risk_aware_score:.6f}")
        if single
        else ("Hotspots", str(len(sites))),
        ("Original rank", rank(site)) if single else ("Top original ID", f"#{site.cluster_id}"),
    ]
    for j, (k, v) in enumerate(metrics):
        x = 40 + j * 130
        box(x, 148, 124, 57, PALE, 6)
        txt(x + 10, 167, k, 9, False, MUTED)
        txt(x + 10, 191, v, 14 if len(v) < 12 else 12, True)
    txt(40, 234, "Monthly mean score", 13, True)
    txt(W - 40, 234, "Selected assigned records only", 9, False, MUTED, "right")
    s = series(rows)
    lo = s.score.min() - 0.0008
    hi = s.score.max() + 0.0008
    for a in np.linspace(0, 1, 4):
        y = 350 - 93 * a
        txt(80, y + 3, f"{lo + (hi - lo) * a:.4f}", 8, False, MUTED, "right")
        line(88, y, W - 44, y, "#DAE5EB", 0.6)
    prev = None
    for i, row in enumerate(s.itertuples()):
        x = 94 + i * (W - 151) / max(1, len(s) - 1)
        if i in np.linspace(0, len(s) - 1, min(6, len(s)), dtype=int):
            txt(x, 368, row.period.strftime("%b %y"), 8, False, MUTED, "center")
        if np.isnan(row.score):
            prev = None
            continue
        y = 350 - 93 * (row.score - lo) / (hi - lo)
        if prev:
            line(*prev, x, y, TEAL, 1.9)
        p.setFillColor(HexColor(TEAL))
        p.circle(x, H - y, 2, fill=1, stroke=0)
        prev = x, y
    txt(40, 403, "Score distribution" if single else "Original tiers in the selection", 13, True)
    if single:
        vals = [rows.risk_prob.quantile(q) for q in (0.25, 0.5, 0.75)]
        for k, (name, val) in enumerate(zip(["Lower quartile", "Median", "Upper quartile"], vals)):
            x = 40 + k * 174
            txt(x, 425, name, 9, False, MUTED)
            txt(x, 446, f"{val:.6f}", 14, True)
            box(x, 456, 152, 5, PALE, 2)
            box(x, 456, 152 * val, 5, TEAL, 2)
        txt(
            40,
            484,
            f"Centroid {site.centroid_lat:.6f}, {site.centroid_lon:.6f}    |    {int(site.prediction_count):,} records in the original hotspot",
            10,
            False,
            MUTED,
        )
    else:
        cur = 40
        for j, tier in enumerate(TIERS):
            count = (sites.hotspot_risk_class == tier).sum()
            w = (W - 80) * count / len(sites)
            if w:
                box(cur, 420, w, 13, COLORS[tier])
            cur += w
            txt(40 + j * 170, 453, f"{tier}    {count}", 10, True, COLORS[tier])
        txt(
            40,
            484,
            f"Highest original score in view    #{site.cluster_id}   /   {site.risk_aware_score:.6f}   /   {site.hotspot_risk_class}",
            10,
            True,
        )
    line(40, 500, W - 40, 500, "#DAE5EB")
    high = s.loc[s.score.idxmax()]
    txt(40, 524, "Key observation", 12, True)
    para(
        544,
        f"The highest available monthly mean was {high.score:.6f} in {high.period:%B %Y}, based on {int(high['count']):,} records. Monthly sample sizes vary. Gaps indicate months with no observations.",
    )
    txt(40, 593, "Model explanation", 12, True)
    sample = scoped(cache, rows)
    if sample is not None and not single:
        sample = sample[sample.global_sample]
    para(
        613,
        describe(sample)
        if sample is not None and len(sample)
        else "No verified SHAP values are available for this selection. The original input windows and matching checkpoint are required to explain individual predictions.",
    )
    if sample is not None and len(sample) >= MIN_N:
        txt(
            44,
            658,
            "Largest mean absolute contributions     "
            + "  /  ".join(importance(sample).feature.head(3)),
            9,
            True,
            TEAL,
        )
    box(36, 682, W - 72, 98, PALE, 7)
    txt(44, 704, "Interpretation limits", 11, True)
    para(
        724,
        "These scores support relative comparison. All risk records received a positive label at the model threshold. Scores are uncalibrated and the tiers describe the original 78 hotspots. Severity was excluded. SHAP describes the model, not crash causation. Locations are shown as recorded.",
    )
    txt(40, 812, "ICMLDE 2026    /    Paper 1468    /    Phase 3.2", 9, True, TEAL)
    txt(W - 40, 812, "1 / 1", 9, False, MUTED, "right")
    p.showPage()
    p.save()
    return f.getvalue()
