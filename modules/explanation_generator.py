"""Lightweight, pickle-free SHAP cache validation and interpretations."""

import numpy as np
import pandas as pd
from .data_loader import CACHE, KEYS, require

FEATURES = "LATITUDE LONGITUDE TEMPERATURE_C HUMIDITY_PCT WIND_SPEED_MPS RAINFALL_MM ROAD_TYPE_ENC POI_DENSITY HOUR_SIN HOUR_COS WEEKDAY_SIN WEEKDAY_COS HEAT_INDEX RAINFALL_WIND POI_ROAD_INTERACTION PEAK_HOUR NIGHTTIME".split()
NAMES = [
    "Latitude",
    "Longitude",
    "Temperature",
    "Humidity",
    "Wind speed",
    "Rainfall",
    "Road type",
    "POI density",
    "Hour sine",
    "Hour cosine",
    "Weekday sine",
    "Weekday cosine",
    "Heat index",
    "Rainfall × wind",
    "POI × road",
    "Peak hour",
    "Nighttime",
]
UNITS = [
    "°",
    "°",
    "°C",
    "%",
    "m/s",
    "mm",
    "code",
    "index",
    "sine",
    "cosine",
    "sine",
    "cosine",
    "index",
    "interaction",
    "interaction",
    "0/1",
    "0/1",
]
GROUP = (
    ["Location"] * 2
    + ["Weather"] * 4
    + ["Road & amenities"] * 2
    + ["Time"] * 4
    + ["Weather"] * 2
    + ["Road & amenities"]
    + ["Time"] * 2
)
MIN_N = 5
TOL = 2e-5
METHOD = "SHAP permutation / 17 feature trajectories / v1"


def validate_cache(source, risk):
    """Every cached explanation must match an actual exported prediction."""
    with np.load(source, allow_pickle=False) as a:
        require(
            a["method"].item() == METHOD and a["features"].tolist() == FEATURES,
            "Wrong method or feature order",
        )
        n = len(a["segment"])
        require(
            0 < n <= len(risk) and a["phi"].shape == (n, 17) and a["raw"].shape == (n, 12, 17),
            "Invalid SHAP dimensions",
        )
        for name in ("time", "score", "base", "segment", "global_sample"):
            require(a[name].shape == (n,), f"Invalid {name} shape")
        for name in ("score", "base", "raw", "phi", "segment"):
            require(np.isfinite(a[name]).all(), f"Non-finite values in {name}")
        require(
            np.issubdtype(a["segment"].dtype, np.integer)
            and a["global_sample"].dtype.kind == "b"
            and a["global_sample"].any(),
            "Invalid sample metadata",
        )
        require(
            np.allclose(a["base"], a["base"][0], rtol=0, atol=TOL),
            "Inconsistent training reference",
        )
        require(
            np.allclose(a["base"] + a["phi"].sum(axis=1), a["score"], atol=TOL, rtol=0),
            "SHAP sum check failed",
        )
        keys = pd.DataFrame(
            {
                "segment_id": a["segment"],
                "datetime": pd.to_datetime(a["time"]),
                "baseline": a["base"],
                "score": a["score"],
                "global_sample": a["global_sample"],
            }
        )
        m = keys.merge(
            risk[KEYS + ["risk_prob", "cluster_id", "latitude", "longitude"]],
            on=KEYS,
            how="left",
            validate="1:1",
            sort=False,
        )
        require(
            np.allclose(m.score, m.risk_prob, atol=TOL, rtol=0),
            "Record keys or scores do not match this study",
        )
        require(
            np.allclose(m[["latitude", "longitude"]], a["raw"][:, -1, :2], atol=3e-5, rtol=0),
            "Coordinates do not match the input sequences",
        )
        m[FEATURES] = a["phi"]
        m["history"] = list(a["raw"])
        m.attrs["sampling"] = str(a["sampling"].item())
        return m


def load_cache(risk, path=CACHE):
    if not path.is_file():
        return None, "No SHAP export loaded."
    try:
        return validate_cache(path, risk), ""
    except Exception as exc:
        return None, f"SHAP export rejected. {exc}"


def scoped(cache, rows):
    if cache is None:
        return None
    return cache.loc[
        pd.MultiIndex.from_frame(cache[KEYS]).isin(pd.MultiIndex.from_frame(rows[KEYS]))
    ]


def importance(df):
    require(len(df) > 0, "No explanations selected")
    phi = df[FEATURES].to_numpy()
    mag = np.abs(phi).mean(axis=0)
    return pd.DataFrame(
        dict(
            feature=NAMES,
            group=GROUP,
            mean_abs=mag,
            mean_signed=phi.mean(axis=0),
            share_pct=100 * mag / (mag.sum() or 1),
            records=len(df),
        )
    ).sort_values("mean_abs", ascending=False)


def describe(frame):
    if frame is None or not len(frame):
        return "No verified SHAP values for these records."
    if len(frame) < MIN_N:
        return f"{len(frame)} explained records. At least {MIN_N} are required for this summary."
    row = importance(frame).iloc[0]
    if row.mean_abs == 0:
        return "No measured contributions in this sample."
    direction = (
        "upward" if row.mean_signed > 0 else "downward" if row.mean_signed < 0 else "neutral"
    )
    return (
        f"{row.feature} had the largest mean absolute contribution across {len(frame):,} explained records "
        f"({row.share_pct:.1f}% of total mean absolute impact). Its average effect on the score "
        f"was {direction} ({row.mean_signed:+.5f})."
    )


def local_text(row):
    phi = row[FEATURES].to_numpy(float)
    sentences = []
    for i, sign, word in [(phi.argmax(), 1, "increase"), (phi.argmin(), -1, "decrease")]:
        if phi[i] * sign > 0:
            sentences.append(f"{NAMES[i]} contributed the largest {word} ({phi[i]:+.5f}).")
    return (
        " ".join(sentences)
        or "The model score matched the baseline with zero feature contributions."
    )
