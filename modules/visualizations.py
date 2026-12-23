import numpy as np
import plotly.graph_objects as go
from .data_loader import COLORS, TIERS
from .analytics import series
from .explanation_generator import NAMES, FEATURES

TEAL = "#71ACFF"
BLUE = "#39D7BF"
INK = "#EBF4FF"
RED = "#FF7186"
GRID = "#283A51"


def style(fig, height=255):
    fig.update_layout(
        template="plotly_dark",
        height=height,
        margin=dict(l=5, r=14, t=12, b=8),
        font=dict(family="Inter, Segoe UI, Arial, sans-serif", color="#B8CAE2", size=12),
        hoverlabel=dict(bgcolor="#182945", font_color="white", bordercolor=INK),
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)",
        showlegend=False,
        legend=dict(orientation="h", y=1.14, x=0),
    )
    fig.update_xaxes(showgrid=False, zeroline=False, automargin=True)
    fig.update_yaxes(gridcolor=GRID, zeroline=False, automargin=True, nticks=5)
    return fig


def trends(groups, period="Month", height=260, measure="score"):
    fig = go.Figure()
    for (name, r), color in zip(groups.items(), [TEAL, BLUE, RED]):
        s = series(r, period)
        kw = dict(
            x=s.period.tolist(),
            y=s[measure].tolist(),
            name=name,
            customdata=s[["count", "score"]].to_numpy().tolist(),
            hovertemplate="%{x}<br>Mean score %{customdata[1]:.5f}<br>%{customdata[0]:,.0f} records<extra>"
            + name
            + "</extra>",
        )
        if period == "Month":
            fig.add_trace(
                go.Scatter(
                    **kw,
                    mode="lines+markers",
                    line=dict(color=color, width=2.6),
                    marker=dict(size=5, color=color, line=dict(width=1, color="#111E31")),
                )
            )
        else:
            fig.add_trace(go.Bar(**kw, marker_color=color))
    style(fig, height)
    fig.update_layout(hovermode="x unified", showlegend=len(groups) > 1)
    fig.update_yaxes(tickformat=".3f" if measure == "score" else ",d")
    if period == "Month":
        fig.update_xaxes(tickformat="%b '%y", nticks=7)
        if len(groups) == 1 and measure == "score":
            fig.update_traces(mode="lines", fill="tozeroy", fillcolor="rgba(85,155,255,0.14)")
            fig.update_yaxes(range=[s.score.min()-0.003, s.score.max()+0.003])
    if period == "Hour":
        fig.update_xaxes(tickangle=-45, nticks=12)
    if period == "Weekday":
        fig.update_yaxes(nticks=6)
    return fig


def donut(sites):
    counts = sites.hotspot_risk_class.value_counts()
    f = go.Figure(
        go.Pie(
            labels=TIERS,
            values=[counts.get(k, 0) for k in TIERS],
            sort=False,
            hole=0.76,
            direction="clockwise",
            rotation=0,
            marker=dict(colors=list(COLORS.values()), line=dict(color="#111E31", width=3)),
            textinfo="none",
            hovertemplate="%{label}<br>%{value} · %{percent}<extra></extra>",
        )
    )
    style(f, 198)
    f.add_annotation(
        x=0.5,
        y=0.51,
        xref="paper",
        yref="paper",
        showarrow=False,
        align="center",
        text=f'<span style="font-size:32px;color:#EFF6FF"><b>{len(sites)}</b></span><br>hotspots',
    )
    return f


def top(sites, count=10):
    s = sites.head(count).iloc[::-1]
    f = go.Figure()
    for t in TIERS:
        g = s[s.hotspot_risk_class == t]
        if not len(g):
            continue
        f.add_trace(
            go.Scatter(
                y=["#" + str(i) for i in g.cluster_id],
                x=g.risk_aware_score.to_list(),
                mode="markers+text",
                marker=dict(size=10, color=COLORS[t]),
                text=[f"{a:.5f}" for a in g.risk_aware_score],
                textposition="middle right",
                textfont=dict(color=INK, size=11),
                name=t,
                hovertemplate="Hotspot %{y} · %{x:.6f}<extra>" + t + "</extra>",
            )
        )
    style(f, max(252, len(s) * 25 + 36))
    left = s.risk_aware_score.min() - 0.001
    right = s.risk_aware_score.max()
    f.update_yaxes(
        type="category",
        categoryorder="array",
        categoryarray=["#" + str(i) for i in s.cluster_id],
        showgrid=True,
        nticks=len(s),
        tickmode="linear",
    )
    f.update_xaxes(
        showgrid=True, gridcolor=GRID, tickformat=".3f", range=[left, right + 0.27 * (right - left)]
    )
    return f


def hist(rows):
    bins = np.linspace(0.65, 1, 36)
    f = go.Figure()
    for flag, label, color in [(0, "Unassigned", BLUE), (1, "Hotspot", TEAL)]:
        n, _ = np.histogram(rows.loc[rows.is_hotspot == flag, "risk_prob"], bins)
        f.add_trace(
            go.Bar(
                x=((bins[1:] + bins[:-1]) / 2).tolist(),
                y=n.tolist(),
                marker_color=color,
                customdata=list(zip(bins[:-1], bins[1:])),
                name=label,
                hovertemplate="%{customdata[0]:.2f}–%{customdata[1]:.2f}<br>%{y:,} records<extra>"
                + label
                + "</extra>",
            )
        )
    style(f, 288)
    f.update_layout(barmode="stack", showlegend=True)
    f.update_yaxes(tickformat=",d")
    return f


def importance_plot(imp):
    v = imp.iloc[::-1]
    f = go.Figure(
        go.Bar(
            y=v.feature.tolist(),
            x=v.mean_abs.tolist(),
            orientation="h",
            marker_color=TEAL,
            customdata=v.share_pct.tolist(),
            hovertemplate="%{y}<br>%{x:.6f} · %{customdata:.1f}%<extra></extra>",
        )
    )
    style(f, 435)
    f.update_yaxes(nticks=17)
    return f


def swarm(frame, imp):
    gen = np.random.default_rng(42)
    raw = np.stack(frame.history)[:, -1, :]
    f = go.Figure()
    names = imp.feature.iloc[::-1].tolist()
    for j, n in enumerate(names):
        k = NAMES.index(n)
        val = raw[:, k]
        q = (val - val.min()) / (np.ptp(val) or 1)
        f.add_trace(
            go.Scattergl(
                x=frame[FEATURES[k]].tolist(),
                y=(j + gen.uniform(-0.28, 0.28, len(frame))).tolist(),
                marker=dict(
                    size=5, opacity=0.7, color=q.tolist(), colorscale=[[0, BLUE], [1, RED]]
                ),
                mode="markers",
                customdata=val.tolist(),
                hovertemplate=n
                + "<br>SHAP %{x:+.6f}<br>Final input %{customdata:.4f}<extra></extra>",
            )
        )
    style(f, 435)
    f.update_yaxes(tickvals=list(range(len(names))), ticktext=names)
    f.add_vline(x=0, line_width=1, line_color=INK)
    return f


def waterfall(row):
    v = row[FEATURES].to_numpy(float)
    order = np.argsort(-abs(v))
    names = [NAMES[i] for i in order[:8]] + ["Other 9 features"]
    steps = list(v[order[:8]]) + [sum(v[order[8:]])]
    baseline = float(row.baseline)
    ends = baseline + np.cumsum([0] + steps)
    start = np.minimum(ends[:-1], ends[1:])
    f = go.Figure(
        go.Bar(
            x=np.abs(steps).tolist(),
            base=start.tolist(),
            y=names,
            orientation="h",
            marker_color=[RED if x > 0 else BLUE for x in steps],
            customdata=steps,
            hovertemplate="%{y}<br>%{customdata:+.6f}<extra></extra>",
        )
    )
    style(f, 350)
    f.update_yaxes(autorange="reversed", nticks=9)
    pad = max(np.ptp(ends) * 0.13, 0.00001)
    f.update_xaxes(range=[min(ends) - pad, max(ends) + pad], showgrid=True, gridcolor=GRID)
    for i, end in enumerate(ends[1:-1]):
        f.add_shape(
            type="line", x0=end, x1=end, y0=i + 0.4, y1=i + 0.6, line=dict(color=INK, width=1)
        )
    for value, c in [(baseline, INK), (row.score, TEAL)]:
        f.add_vline(x=value, line_dash="dot", line_width=1, line_color=c)
    return f
