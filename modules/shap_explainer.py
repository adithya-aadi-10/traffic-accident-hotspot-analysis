"""Inference-only explanation of the archived risk head. Run outside Streamlit."""

from pathlib import Path
import numpy as np
import pandas as pd
from .data_loader import KEYS, require, load, CACHE
from .explanation_generator import FEATURES, METHOD, TOL, validate_cache

SEED = 42


def export_inputs(path, Xr_train, Xr_test, risk_meta_test, feature_order, train_min, scale_range):
    """Store the same sequence order and train-only scaling used by the notebook."""
    require(list(feature_order) == FEATURES, "Different feature order")
    require(Xr_test.shape[1:] == Xr_train.shape[1:] == (12, 17), "Expected 12 steps and 17 columns")
    require(len(Xr_test) == len(risk_meta_test), "Sequence metadata length differs")
    idx = np.random.default_rng(SEED).choice(len(Xr_train), min(256, len(Xr_train)), replace=False)
    meta = risk_meta_test
    np.savez_compressed(
        path,
        features=FEATURES,
        background=Xr_train[idx].astype("float32"),
        X=Xr_test.astype("float32"),
        segment=meta.SEGMENT_KEY.to_numpy(dtype=np.int64),
        time=pd.to_datetime(meta.RISK_DATETIME_HOUR).to_numpy(dtype="datetime64[s]"),
        lower=train_min[FEATURES].to_numpy(dtype=float),
        scale=scale_range[FEATURES].to_numpy(dtype=float),
    )


def recover_inputs(prepared_csv, path):
    """Optional recovery only from the already prepared conference CSV.

    Replay the original seed, training-only scaling and sequence indexing. There
    is no raw data preparation, model fit, label change or spatial inference.
    """
    df = pd.read_csv(
        prepared_csv,
        usecols=FEATURES + ["SEGMENT_KEY", "RISK_DATETIME_HOUR", "RECORD_TYPE"],
        low_memory=False,
    )
    df[FEATURES] = df[FEATURES].apply(pd.to_numeric, errors="coerce").astype("float32")
    risk = df.loc[df.RECORD_TYPE == "RISK_RECORD"].copy()
    acc = df.loc[df.RECORD_TYPE == "ACCIDENT_RECORD", FEATURES]
    del df
    require(
        (len(risk), len(acc)) == (1228014, 818778), "Expected the final prepared conference dataset"
    )
    seg = risk.SEGMENT_KEY.dropna().unique()
    np.random.default_rng(SEED).shuffle(seg)
    n = int(len(seg) * 0.8)
    train = risk[risk.SEGMENT_KEY.isin(seg[:n])].copy()
    test = risk[risk.SEGMENT_KEY.isin(seg[n + int(0.1 * len(seg)) :])].copy()
    shared = pd.concat([train[FEATURES], acc.iloc[: int(len(acc) * 0.8)]], ignore_index=True)
    med = shared.median()
    lo = shared.min()
    span = (shared.max() - lo).replace(0, 1.0)
    del shared, acc, risk

    def windows(part, sample=False):
        part["SEGMENT_KEY"] = part.SEGMENT_KEY.astype("int64")
        part["_DT"] = pd.to_datetime(part.RISK_DATETIME_HOUR, errors="coerce")
        part = part.sort_values(["SEGMENT_KEY", "_DT"])
        ends = np.flatnonzero(part.groupby("SEGMENT_KEY", sort=False).cumcount().to_numpy() >= 11)
        if sample:
            require(len(ends) == 242621, "Training window count changed")
            ends = np.random.default_rng(SEED).choice(ends, 256, replace=False)
        x = ((part[FEATURES].fillna(med) - lo) / span).to_numpy("float32")
        return x[ends[:, None] + np.arange(-11, 1)], part.iloc[ends]

    bg, _ = windows(train, True)
    x, meta = windows(test)
    require(len(meta) == 34619, "Test window count changed")
    export_inputs(path, bg, x, meta, FEATURES, lo, span)


def risk_function(model):
    """Use the named sigmoid head to avoid Keras output-order assumptions."""
    import tensorflow as tf

    require(tuple(model.input_shape[1:]) == (12, 17), "This is not the 12 by 17 model")
    layer = model.get_layer("risk_output")
    require(
        layer.units == 1 and layer.activation.__name__ == "sigmoid",
        "Risk head must be a scalar sigmoid",
    )
    head = tf.keras.Model(model.inputs[0], layer.output)

    @tf.function(input_signature=[tf.TensorSpec([None, 12, 17], tf.float32)])
    def forward(x):
        return head(x, training=False)

    def predict(x):
        return np.concatenate(
            [forward(x[i : i + 512]).numpy().ravel() for i in range(0, len(x), 512)]
        )

    return predict


def align(risk, segment, time, x, lo, scale):
    require(
        len(risk) == len(x) == len(segment) == len(time),
        "Expected one key per exported risk sequence",
    )
    meta = pd.DataFrame(
        dict(segment_id=segment, datetime=pd.to_datetime(time), window=np.arange(len(x)))
    )
    linked = meta.merge(risk, on=KEYS, how="left", validate="1:1", sort=False)
    require(
        linked.risk_prob.notna().all() and linked.window.eq(np.arange(len(x))).all(),
        "Sequence segment IDs or timestamps differ from the export",
    )
    coords = x[:, -1, :2] * scale[:2] + lo[:2]
    require(
        np.allclose(coords, linked[["latitude", "longitude"]], atol=3e-5, rtol=0),
        "Coordinate alignment failed. Check sequence order and original scaling.",
    )
    return linked


def choose(linked, global_n, per_site, seed):
    rng = np.random.default_rng(seed)
    require(global_n > 0 and per_site >= 0, "Check sample sizes")
    global_ids = rng.choice(len(linked), min(global_n, len(linked)), replace=False)
    selected = set(global_ids)
    # Top up each cluster separately, preserving the uniform global draw.
    for _, rows in linked[linked.cluster_id >= 0].groupby("cluster_id"):
        rest = np.array([i for i in rows.window if i not in selected], dtype=int)
        need = max(0, min(per_site, len(rows)) - (len(rows) - len(rest)))
        selected.update(rng.choice(rest, need, replace=False))
    ids = np.array(sorted(selected))
    return ids, np.isin(ids, global_ids)


def grouped_shap(predict, x, bg, rounds=6, seed=SEED):
    """Explain groups of twelve time values together, one group per feature.

    The mask game evaluates actual network scores averaged over the background.
    Sharing permutations across a small block of records reduces inference calls.
    """
    import shap

    require(rounds >= 1 and len(bg) > 0 and len(x) > 0, "Empty SHAP request")

    def game(masks):
        mask = np.asarray(masks, dtype=bool)[:, None, None, None, :]
        mixed = np.where(mask, x[None, :, None, :, :], bg[None, None, :, :, :])
        scores = predict(mixed.reshape(-1, 12, 17))
        return scores.reshape(len(mask), len(x), len(bg)).mean(axis=2, dtype=np.float64)

    explainer = shap.PermutationExplainer(
        game, np.zeros((1, 17)), seed=seed, feature_names=FEATURES
    )
    result = explainer(np.ones((1, 17)), max_evals=35 * rounds, batch_size=35, silent=True)
    phi = np.asarray(result.values[0]).reshape(17, len(x)).T
    base = np.asarray(result.base_values).reshape(-1)
    score = predict(x)
    require(np.allclose(base + phi.sum(axis=1), score, atol=TOL, rtol=0), "Additivity check failed")
    return phi, base, score


def generate(
    model_path,
    input_path,
    output=CACHE,
    global_n=128,
    per_site=6,
    background_n=16,
    rounds=6,
    block=8,
    seed=SEED,
    study=None,
):
    import tensorflow as tf

    study = load() if study is None else study
    model = tf.keras.models.load_model(model_path, compile=False)
    predict = risk_function(model)
    with np.load(input_path, allow_pickle=False) as a:
        require(a["features"].tolist() == FEATURES, "Feature order changed")
        x, bg, lo, scale = (a[k] for k in ["X", "background", "lower", "scale"])
        require(
            x.shape[1:] == bg.shape[1:] == (12, 17)
            and lo.shape == scale.shape == (17,)
            and (scale > 0).all()
            and np.isfinite(x).all()
            and np.isfinite(bg).all(),
            "Invalid sequences, scaling or background",
        )
        linked = align(study.risk, a["segment"], a["time"], x, lo, scale)
    ids, is_global = choose(linked, global_n, per_site, seed)
    require(0 < background_n <= len(bg) and 0 < block <= 32, "Check background and batch sizes")
    bg = bg[np.random.default_rng(seed + 1).choice(len(bg), background_n, replace=False)]
    rows = linked.iloc[ids]
    errors = np.abs(predict(x[ids]) - rows.risk_prob.to_numpy())
    require(
        np.isfinite(errors).all() and errors.max() <= TOL,
        f"Checkpoint or data mismatch. Largest score error {errors.max():.7f}. No export written.",
    )
    pieces = []
    for i in range(0, len(ids), block):
        batch = x[ids[i : i + block]]
        pieces.append(grouped_shap(predict, batch, bg, rounds, seed + i))
        print(f"Explained {min(i + block, len(ids))}/{len(ids)}", flush=True)
    phi, base, score = map(np.concatenate, zip(*pieces))
    target = Path(output)
    target.parent.mkdir(exist_ok=True, parents=True)
    temp = target.with_suffix(".pending.npz")
    sampling = (
        f"Random sample {int(is_global.sum())} · minimum target per hotspot {per_site} · "
        f"{len(bg)} training windows · {rounds} paired permutations · seed {seed}"
    )
    np.savez_compressed(
        temp,
        method=METHOD,
        sampling=sampling,
        features=FEATURES,
        phi=phi,
        base=base,
        score=score,
        raw=x[ids] * scale + lo,
        global_sample=is_global,
        segment=rows.segment_id.to_numpy(dtype=np.int64),
        time=rows.datetime.to_numpy(dtype="datetime64[s]"),
    )
    verified = validate_cache(temp, study.risk)
    temp.replace(target)
    print(f"Verified {len(verified)} records. Maximum error vs archive {errors.max():.8f}")
    return verified


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description="Create a SHAP cache with no training")
    p.add_argument("model", type=Path)
    p.add_argument("inputs", type=Path, help="risk_inputs.npz or original prepared CSV")
    p.add_argument("--all", action="store_true", help="Explain all 34,619 rows. Slow.")
    args = p.parse_args()
    path = args.inputs
    if path.suffix.lower() == ".csv":
        path = Path("risk_inputs.npz")
        if path.exists():
            raise FileExistsError("Move the existing risk_inputs.npz before CSV recovery")
        recover_inputs(args.inputs, path)
    generate(args.model, path, global_n=34619 if args.all else 128)
