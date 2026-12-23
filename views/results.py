"""Saved outputs from paper-implementation-complete.ipynb. No inference or fitting."""
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from streamlit.components.v1 import html as embed
from modules.data_loader import DATA, TIERS
from modules.ui import header, section, note, plot, legend
from modules.visualizations import style, TEAL, BLUE
from modules.hotspot_map import build_map


def downloads(df, name):
    st.download_button("Download CSV", df.to_csv(index=False), name + ".csv",
                       "text/csv", on_click="ignore", icon=":material/download:")


def import_sites():
    section("Notebook 3 · Cluster map", "Upload cluster_level_risk_statistics.csv to view a separate run.")
    file = st.file_uploader("Cluster statistics", type="csv")
    if file is None:
        return
    try:
        sites = pd.read_csv(file, nrows=5001).rename(columns={
            "centroid_latitude":"centroid_lat", "centroid_longitude":"centroid_lon",
            "cluster_size":"selected_count", "cluster_risk_class":"hotspot_risk_class",
            "risk_probability_mean":"risk_aware_score"})
        bounds = {"centroid_lat":(-90,90), "centroid_lon":(-180,180),
                  "risk_aware_score":(0,1), "selected_count":(1,1e10), "cluster_id":(0,1e10)}
        for key, (low, high) in bounds.items():
            sites[key] = pd.to_numeric(sites[key],errors="raise")
            if not sites[key].between(low,high).all():
                raise ValueError
        if (not 0 < len(sites) <= 5000 or not sites.cluster_id.is_unique or
            not sites.hotspot_risk_class.isin(TIERS).all() or
            (sites[["selected_count","cluster_id"]] % 1 != 0).any().any()):
            raise ValueError
    except (ValueError, KeyError, TypeError, AttributeError):
        st.error("Use a Notebook 3 cluster export with 1–5,000 unique clusters, valid coordinates, tiers and scores.")
        return
    legend(sites)
    embed(build_map(sites, preview=True).get_root().render(), height=405)
    st.caption("Session upload only. Conference maps and reports remain unchanged.")


def render(d, cache, error):
    header("Model results", "Compare model performance and examine how the search radius changes the clusters.",
           "2019 test data", "Notebook experiments")
    risk, severity, clusters, imports = st.tabs(["Risk prediction", "Severity", "DBSCAN", "Import map"])
    with risk:
        df = pd.read_csv(DATA / "benchmarks.csv")
        with st.container(border=True, key="surface_bench"):
            section("Risk model comparison", "Each model uses its own decision threshold. Scores range from 0 to 1.")
            metric = st.selectbox("Metric", list(df.columns[3:9]))
            chart = go.Figure(go.Bar(x=df[metric], y=df.Model, orientation="h",
                marker_color=[TEAL]*2+[BLUE]*3, texttemplate="%{x:.4f}", textposition="outside",
                hovertemplate="%{y}<br>%{x:.6f}<extra></extra>"))
            plot(style(chart,245).update_yaxes(autorange="reversed",showgrid=False)
                 .update_xaxes(range=[0,1.13],dtick=.25))
            st.caption("Blue · 385,062 tabular test rows. Teal · 384,785 sequence test rows. The two groups use different samples.")
            st.dataframe(df, hide_index=True, width="stretch")
            downloads(df,"risk_model_benchmarks")
        note("The risk-only network had the highest ROC-AUC among the three neural runs. Adding a second task raised recall slightly but reduced precision.")
    with severity:
        with st.container(border=True, key="surface_severity"):
            section("Three-class severity", "192,377 test cases with known severity · joint risk and severity model")
            for col,label,value in zip(st.columns(3),["Accuracy","Balanced accuracy","Macro F1"],["45.68%","41.04%","0.2773"]):
                col.metric(label,value)
            st.dataframe(pd.DataFrame([[81868,18577,50498],[19335,5886,15995],[75,24,119]],
                index=["Actual 0","Actual 1","Actual 2"],columns=["Predicted 0","Predicted 1","Predicted 2"]), width="stretch")
            st.caption("Rows show actual classes. Only 218 cases belonged to class 2.")
        with st.container(border=True, key="surface_fatal"):
            section("Binary fatality task", "Separate joint risk and fatality model · threshold 0.52")
            st.write("The model identified 107 of 218 fatal cases and generated 53,389 false positives. Precision was 0.20% and recall was 49.08%.")
            note("The false positive count limits the usefulness of this model for alerts.")
    with clusters:
        sweep = pd.read_csv(DATA / "radius.csv")
        with st.container(border=True, key="surface_radius"):
            section("DBSCAN radius sensitivity", "Top 10% of 193,150 road segments by mean gradient boosting score · minimum samples 10")
            radius = st.select_slider("Neighbourhood radius (metres)", options=sweep.iloc[:,0].tolist(),value=200)
            row = sweep[sweep.iloc[:,0].eq(radius)].iloc[0]
            for col,key in zip(st.columns(3),["Clusters","Assigned","Noise"]):
                col.metric(key,f"{row[key]:,}")
            chart = go.Figure()
            for key,color in [("Assigned",BLUE),("Noise","#526881")]:
                chart.add_bar(x=[str(v)+" m" for v in sweep.iloc[:,0]],y=sweep[key],name=key,marker_color=color)
            plot(style(chart,260).update_layout(barmode="stack",showlegend=True))
            st.dataframe(sweep, hide_index=True, width="stretch")
            downloads(sweep,"dbscan_radius_sensitivity")
        note("This sweep uses 19,315 segment centroids. The conference map uses a different sample and retains its original 78 hotspots. Changing the radius here selects a saved experiment.")
    with imports:
        with st.container(border=True,key="surface_import"):
            import_sites()
    st.caption("Source · paper-implementation-complete.ipynb · saved comparisons and DBSCAN checks. The notebook contains execution errors, so these are individual recorded outputs.")
