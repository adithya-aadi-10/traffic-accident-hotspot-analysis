import io
import pandas as pd
import streamlit as st
from modules.ui import header, plot, section, note
from modules.data_loader import ROOT
from modules.explanation_generator import (
    NAMES,
    FEATURES,
    UNITS,
    MIN_N,
    validate_cache,
    describe,
    local_text,
    importance,
)
from modules.visualizations import importance_plot, swarm, waterfall
from modules.analytics import csv_bytes


def upload(d):
    f = st.file_uploader(
        "Open an explanations.npz export",
        type=["npz"],
        help="Validated locally for this session. Use your own trusted notebook export.",
    )
    if f is not None:
        try:
            return validate_cache(io.BytesIO(f.getvalue()), d.risk)
        except Exception as exc:
            st.error(f"File rejected. {exc}")
    return None


def archive(d, cache, error):
    if cache is None:
        with st.container(border=True, key="surface_explainable_ai_23"):
            section(
                "Connect the original model’s explanations",
                "The prediction CSV stores scores. SHAP also needs the input sequences and trained checkpoint.",
            )
            if error.startswith("SHAP export rejected"):
                st.error(error)
            temp = upload(d)
            if temp is None:
                st.markdown("""1. Open the included SHAP notebook in Colab or Kaggle.
2. Supply the original 12 × 17 checkpoint and its matching model inputs.
3. Upload the verified export above, or save it in `outputs/shap_results/` and refresh.""")
                nb = ROOT / "notebooks" / "SHAP_Explainability.ipynb"
                if nb.exists():
                    st.download_button(
                        "Download SHAP notebook",
                        nb.read_bytes(),
                        nb.name,
                        "application/x-ipynb+json",
                        type="primary",
                        on_click="ignore",
                    )
                note(
                    "No verified explanations are loaded. The map, analytics and historical reports remain available."
                )
                with st.expander("What will appear after import?"):
                    st.write(
                        "Global importance uses a uniform draw from all risk records. The local chart explains a single sequence. Hotspot summaries use at least five explained records and show the sample size."
                    )
                    st.write(
                        "SHAP explains the score produced by the neural network. DBSCAN membership comes from the saved spatial lookup."
                    )
                return
            st.session_state["uploaded_shap"] = temp
            st.rerun()
    st.caption(cache.attrs["sampling"])
    a, b, c = st.tabs(["Global patterns", "One prediction", "Hotspot comparison"])
    with a:
        sample = cache[cache.global_sample]
        imp = importance(sample)
        note(describe(sample) + " Only the uniform sample contributes to this view.")
        left, right = st.columns(2, gap="medium")
        with left.container(border=True, key="surface_explainable_ai_49"):
            section("Mean absolute SHAP value", "Average magnitude in score units")
            plot(importance_plot(imp))
        with right.container(border=True, key="surface_explainable_ai_52"):
            section(
                "Contribution distribution",
                "Blue to red shows low to high final-step input values within each feature.",
            )
            plot(swarm(sample, imp))
        with st.container(border=True, key="surface_explainable_ai_55"):
            section(
                "Feature groups",
                "Absolute contributions are summed within each group. Signed means can cancel.",
            )
            st.dataframe(
                imp.groupby("group")[["mean_abs", "mean_signed", "share_pct"]]
                .sum()
                .sort_values("mean_abs", ascending=False),
                width="stretch",
            )
            st.download_button(
                "Download global feature importance",
                csv_bytes(imp),
                "global_importance.csv",
                "text/csv",
                on_click="ignore",
            )
    with b:
        locs = sorted(cache.cluster_id.unique())
        loc = st.selectbox(
            "Location", locs, format_func=lambda k: f"Hotspot #{k}" if k >= 0 else "Unassigned"
        )
        sub = cache[cache.cluster_id == loc].sort_values("datetime")
        idx = st.selectbox(
            "Explained record",
            sub.index.tolist(),
            format_func=lambda i: f"Segment {cache.at[i, 'segment_id']}  ·  {cache.at[i, 'datetime']:%d %b %Y, %H:%M}",
        )
        row = cache.loc[idx]
        with st.container(border=True, key="surface_explainable_ai_66"):
            x, y, z = st.columns(3)
            x.metric("Training reference", f"{row.baseline:.6f}")
            y.metric("Net contribution", f"{row.score - row.baseline:+.6f}")
            z.metric("Verified model score", f"{row.score:.6f}")
            section(
                "SHAP waterfall",
                "Red raises the score. Blue lowers it. Dashed lines mark the reference and prediction.",
            )
            plot(waterfall(row))
            note(local_text(row))
            frame = pd.DataFrame(
                {
                    "Feature": NAMES,
                    "Last input": row.history[-1],
                    "Unit": UNITS,
                    "SHAP": row[FEATURES].to_numpy(float),
                }
            )
            st.dataframe(
                frame.sort_values("SHAP", key=abs, ascending=False),
                hide_index=True,
                width="stretch",
            )
            with st.expander("View all 12 model input steps"):
                st.dataframe(
                    pd.DataFrame(row.history, index=range(1, 13), columns=NAMES), width="stretch"
                )
                st.caption(
                    "Model inputs in original units after imputation. Steps are ordered observations and may contain time gaps."
                )
    with c:
        ids = [int(i) for i in locs if i >= 0]
        if ids:
            first, second = st.columns(2)
            selected = first.selectbox("Hotspot", ids, format_func=lambda k: f"#{k}")
            other = (
                second.selectbox(
                    "Compare with", [i for i in ids if i != selected], format_func=lambda k: f"#{k}"
                )
                if len(ids) > 1
                else None
            )
            for col, sid in [(first, selected), (second, other)]:
                if sid is None:
                    continue
                sub = cache[cache.cluster_id == sid]
                total = int((d.risk.cluster_id == sid).sum())
                with col.container(border=True, key=f"surface_explainable_ai_{sid}"):
                    section(f"Hotspot #{sid}", f"{len(sub)} of {total:,} records explained")
                    st.write(describe(sub))
                    if len(sub) >= MIN_N:
                        imp = importance(sub)
                        st.dataframe(
                            imp.head(5)[["feature", "mean_signed", "share_pct"]],
                            hide_index=True,
                            width="stretch",
                        )
                        st.download_button(
                            "Download contributions",
                            csv_bytes(imp),
                            f"hotspot_{sid}_shap.csv",
                            "text/csv",
                            key=f"shap{sid}",
                            on_click="ignore",
                        )
        else:
            st.info("The loaded sample contains only unassigned records.")
    st.caption(
        "Contributions describe model behavior under a chosen background. They cannot establish crash causes or explain how DBSCAN formed a cluster."
    )


def render(d, cache, error):
    from modules.notebook_importance import show_permutation, show_groups
    header("Explainable AI", "Explore the recorded feature rankings or load a matching SHAP export.",
           "Validation & test results", "Model interpretation")
    from modules.grouped import explain
    current, perf, groups, original = st.tabs(["Extension SHAP", "Benchmark importance", "Import Kernel SHAP", "Conference SHAP"])
    with current:
        explain()
    with perf:
        show_permutation()
    with groups:
        show_groups()
    with original:
        archive(d, cache, error)
