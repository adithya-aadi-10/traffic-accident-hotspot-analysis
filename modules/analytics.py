"""Filtering never changes an exported score, tier, cluster ID or rank."""

import pandas as pd
from .data_loader import TIERS


def subset(risk, start, end, hours=(0, 23), tiers=TIERS, outside=False):
    time = risk.datetime
    within = (time >= pd.Timestamp(start)) & (time < pd.Timestamp(end) + pd.Timedelta(days=1))
    chosen = risk.hotspot_risk_class.isin(tiers) | (outside & risk.cluster_id.eq(-1))
    return risk.loc[within & time.dt.hour.between(*hours) & chosen].copy()


def summarize(sites, rows):
    by_id = (
        rows.loc[rows.cluster_id.ge(0)]
        .groupby("cluster_id")
        .risk_prob.agg(selected_count="size", selected_mean="mean")
    )
    return sites.join(by_id, on="cluster_id", how="inner", validate="1:1").copy()


def series(rows, period="Month"):
    dt = rows.datetime
    key = {
        "Hour": lambda: dt.dt.hour,
        "Weekday": lambda: dt.dt.weekday,
        "Month": lambda: dt.dt.to_period("M").dt.to_timestamp(),
    }[period]()
    s = rows.groupby(key.rename("period")).risk_prob.agg(score="mean", count="size")
    if period in ("Weekday", "Hour"):
        s = s.reindex(range(7 if period == "Weekday" else 24))
        s.index = (
            list("Mon Tue Wed Thu Fri Sat Sun".split())
            if period == "Weekday"
            else [f"{i:02d}:00" for i in range(24)]
        )
    elif len(s):
        s = s.reindex(pd.date_range(s.index.min(), s.index.max(), freq="MS"))
    return s.rename_axis("period").reset_index()


def csv_bytes(frame):
    return frame.to_csv(index=False, date_format="%Y-%m-%d %H:%M:%S").encode("utf-8-sig")


def rank(site):
    return f"#{int(site.risk_aware_rank)}" if pd.notna(site.risk_aware_rank) else "Outside top 30"
