"""Read the fixed conference export. No training, clustering or relabeling."""

from dataclasses import dataclass
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
CACHE = ROOT / "outputs" / "shap_results" / "explanations.npz"
TITLE = "AI-Powered Traffic Accident Risk Analysis and Explainable Hotspot Monitoring System"
TIERS = ["High Risk", "Moderate Risk", "Low Risk"]
COLORS = dict(zip(TIERS, ["#E64B57", "#EF9823", "#099B83"]))
KEYS = ["segment_id", "datetime"]
FILES = ("integrated_predictions", "hotspot_summary", "hotspot_comparison", "hotspot_rankings")


@dataclass
class Study:
    risk: pd.DataFrame
    sites: pd.DataFrame
    comparison: pd.DataFrame
    total: int
    accidents: int


def require(ok, message):
    if not ok:
        raise ValueError(message)


def read_risk(path):
    all_rows = pd.read_csv(path, low_memory=False)
    needed = {
        "record_type",
        "latitude",
        "longitude",
        "risk_prob",
        "cluster_id",
        "is_hotspot",
        "risk_pred",
        *KEYS,
    }
    require(needed.issubset(all_rows), "Missing prediction fields: " + str(needed - set(all_rows)))
    risk = all_rows.loc[all_rows.record_type.eq("RISK_RECORD")].copy()
    accidents = int(all_rows.record_type.eq("ACCIDENT_RECORD").sum())
    require(len(risk) + accidents == len(all_rows), "Unrecognized record type")
    risk["datetime"] = pd.to_datetime(risk.datetime, errors="coerce")
    for c in [
        "latitude",
        "longitude",
        "risk_prob",
        "segment_id",
        "cluster_id",
        "is_hotspot",
        "risk_pred",
    ]:
        risk[c] = pd.to_numeric(risk[c], errors="coerce")
        require(np.isfinite(risk[c]).all(), f"Invalid or missing {c} in risk records")
    for c in ["segment_id", "cluster_id", "is_hotspot", "risk_pred"]:
        require(risk[c].mod(1).eq(0).all(), f"Non-integer {c}")
        risk[c] = risk[c].astype("int64")
    require(
        risk.datetime.notna().all() and not risk.duplicated(KEYS).any(),
        "Invalid or duplicate segment-hour",
    )
    require(
        risk.risk_prob.between(0, 1).all()
        and risk.latitude.between(-90, 90).all()
        and risk.longitude.between(-180, 180).all(),
        "Check coordinates or score range",
    )
    require(risk.is_hotspot.eq(risk.cluster_id.ge(0).astype(int)).all(), "Conflicting cluster IDs")
    return risk.reset_index(drop=True), len(risk) + 81868, 81868  # Archived aggregate only


def load(folder=DATA):
    folder = Path(folder)
    paths = [folder / (name + (".csv.gz" if name=="integrated_predictions" else ".csv")) for name in FILES]
    for p in paths:
        if not p.is_file():
            raise FileNotFoundError("Restore the original export at data/" + p.name)
    risk, n, acc = read_risk(paths[0])
    h, c, ranks = [pd.read_csv(p) for p in paths[1:]]
    required = {
        "cluster_id",
        "centroid_lat",
        "centroid_lon",
        "hotspot_risk_class",
        "risk_aware_score",
        "prediction_count",
    }
    require(
        required.issubset(h) and h[list(required)].notna().all().all(), "Incomplete hotspot summary"
    )
    require(
        h.cluster_id.is_unique
        and h.centroid_lat.between(-90, 90).all()
        and h.centroid_lon.between(-180, 180).all(),
        "Invalid hotspot centroids or IDs",
    )
    require(h.hotspot_risk_class.isin(TIERS).all(), "Unknown risk tier")
    require(
        ranks.risk_aware_rank.is_unique and ranks.cluster_id.isin(h.cluster_id).all(),
        "Invalid original ranking",
    )
    # Only 30 ranks were exported. A missing rank is never assigned a new number.
    h = h.merge(
        ranks[["cluster_id", "risk_aware_rank"]], on="cluster_id", how="left", validate="1:1"
    )
    h["risk_aware_rank"] = h.risk_aware_rank.astype("Int64")
    require(
        np.allclose(
            h.set_index("cluster_id").loc[ranks.cluster_id, "risk_aware_score"],
            ranks.risk_aware_score,
            atol=1e-8,
            rtol=0,
        ),
        "Mismatched rank export",
    )
    agg = risk[risk.is_hotspot == 1].groupby("cluster_id").risk_prob.agg(["size", "mean"])
    s = h.set_index("cluster_id").sort_index()
    require(
        agg.index.equals(s.index)
        and s.prediction_count.eq(agg["size"]).all()
        and np.allclose(agg["mean"], s.risk_aware_score, atol=1e-7, rtol=0),
        "The risk records and hotspot summary come from different runs",
    )
    for flag, name in [(0, "Not Assigned to DBSCAN Hotspot"), (1, "DBSCAN Hotspot")]:
        row = c[c.area_type.eq(name)]
        sub = risk.loc[risk.is_hotspot == flag, "risk_prob"]
        require(
            len(row) == 1
            and int(row.records.iloc[0]) == len(sub)
            and abs(float(row.mean_risk_probability.iloc[0]) - sub.mean()) < 1e-7,
            "Comparison export mismatch",
        )
    risk["hotspot_risk_class"] = risk.cluster_id.map(s.hotspot_risk_class).fillna("Unassigned")
    return Study(
        risk, h.sort_values("risk_aware_score", ascending=False).reset_index(drop=True), c, n, acc
    )
