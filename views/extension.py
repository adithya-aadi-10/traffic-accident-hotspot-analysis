"""Notebook 2 and 3 outputs, isolated from the earlier conference archive."""
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from streamlit.components.v1 import html as embed
from modules.data_loader import DATA, COLORS
from modules.ui import cards, header, html, section, legend, note, plot, tag
from modules.visualizations import style, TEAL
from modules.hotspot_map import build_map


@st.cache_data(max_entries=20,show_spinner=False)
def map_html(h, chosen):
    return build_map(h,chosen,preview=True).get_root().render()


def render(d,cache,error):
    header("Hotspot explorer","Explore collision clusters and model scores from the multi-task experiment.",
           "28 Feb – 31 Dec 2019","Project extension")
    h=pd.read_csv(DATA/"cluster_level_risk_statistics.csv").rename(columns={
        "cluster_size":"selected_count","cluster_risk_class":"hotspot_risk_class",
        "centroid_latitude":"centroid_lat","centroid_longitude":"centroid_lon",
        "risk_probability_mean":"risk_aware_score"}).sort_values("risk_aware_score",ascending=False)
    metrics=pd.read_csv(DATA/"basepaper_final_test_metrics.csv").set_index("task")
    summary=pd.read_csv(DATA/"hotspot_statistics_summary.csv").set_index("metric").value
    total=int(summary.validated_rows)
    cards([("Test records",f"{total:,}",f"{int(summary.clustered_rows):,} assigned to clusters",1-summary.noise_rate),
           ("Risk ROC-AUC",f"{metrics.loc['Risk','roc_auc']:.4f}","Binary classification",metrics.loc['Risk','roc_auc']),
           ("Clusters",len(h),"4 in the highest tier",4/len(h)),
           ("Severity macro F1",f"{metrics.loc['Severity','f1_macro']:.4f}","Four severity classes",metrics.loc['Severity','f1_macro'])])
    a,b,c,e=st.tabs(["Cluster map","Model evaluation","DBSCAN settings","Downloads"])
    with a:
        left,right=st.columns([1.65,1])
        with right.container(border=True,key="surface_detail"):
            section("Inspect a cluster")
            selected=st.selectbox("Cluster by mean score",[None]+h.cluster_id.tolist(),
                    format_func=lambda x:"All clusters" if x is None else f"Cluster #{x}",label_visibility="collapsed")
            if selected is None:
                section("Records by cluster","The 5 largest clusters and all other assigned records")
                top=h.nlargest(5,"selected_count")
                values=list(top.selected_count)+[int(h.selected_count.sum()-top.selected_count.sum())]
                names=[f"#{i}" for i in top.cluster_id]+["Others"]
                chart=go.Figure(go.Bar(x=values,y=names,orientation="h",marker_color=TEAL,
                      text=[f"{v:,}" for v in values],textposition="outside",textfont_color="#dcecff",
                      hovertemplate="%{y} · %{x:,} records<extra></extra>"))
                plot(style(chart,213).update_xaxes(visible=False,range=[0,max(values)*1.45]).update_yaxes(autorange="reversed",showgrid=False))
                st.caption("Cluster #0 contains 95.9% of all test records. Its centroid represents a broad area.")
            else:
                s=h.loc[h.cluster_id.eq(selected)].iloc[0]
                html(tag(s.hotspot_risk_class))
                x,y=st.columns(2)
                x.metric("Mean score",f"{s.risk_aware_score:.4f}")
                y.metric("Records",f"{int(s.selected_count):,}")
                section("Predicted severity")
                vals=[int(s[f"severity_{i}_count"]) for i in range(4)]
                plot(style(go.Figure(go.Bar(x=[f"Class {i}" for i in range(4)],y=vals,marker_color=TEAL)),165))
                st.caption(f"Centroid · {s.centroid_lat:.5f}, {s.centroid_lon:.5f}")
        with left.container(border=True,key="surface_extensionmap"):
            section("New York City","Each marker represents a cluster centre. Choose a cluster to zoom in.")
            embed(map_html(h,selected),height=314)
            legend(h)
        with st.container(border=True,key="surface_table"):
            section("Cluster rankings","Relative risk tiers use the 25th and 75th percentiles of cluster mean scores.")
            st.dataframe(h[["cluster_id","hotspot_risk_class","selected_count","risk_aware_score","severity_mean","centroid_lat","centroid_lon"]].set_axis(
                ["ID","Tier","Records","Mean score","Mean predicted class","Latitude","Longitude"],axis=1),hide_index=True,width="stretch")
            month=pd.read_csv(DATA/"extension_months.csv")
            sub=month[month.dbscan_cluster.eq(selected)] if selected is not None else month[month.dbscan_cluster.ge(0)]
            sub=sub.assign(weighted=sub["mean"]*sub["size"]).groupby("month")[["size","weighted"]].sum()
            section("Monthly mean score","Assigned records only · February covers one day. Months without data are omitted.")
            plot(style(go.Figure(go.Scatter(x=sub.index,y=sub.weighted/sub["size"],mode="lines+markers",line_color=TEAL,customdata=sub["size"],hovertemplate="%{x} · %{y:.4f}<br>%{customdata:,} records<extra></extra>")),230))
    with b:
        with st.container(border=True,key="surface_test"):
            section("Multi-task ConvoBiLSTM","10 time steps · 136 encoded columns · 10 feature groups · two attention heads")
            st.dataframe(metrics[["accuracy","precision_macro","recall_macro","f1_macro","roc_auc"]].set_axis(
                ["Accuracy","Macro precision","Macro recall","Macro F1","ROC-AUC"],axis=1),width="stretch")
            st.write("The model predicted no class 3 cases among 191 actual class 3 records. Macro F1 gives each class equal weight.")
            note("All rows are collision records. The risk label equals 1 exactly when severity is above class 0. Vehicle contributing factors may only be recorded after a crash. Interpret these scores as retrospective classification, not forecasts of whether a crash will occur.")
            st.caption("Metrics come from the original Notebook 2 prediction export. Other model experiments use different test sets.")
    with c:
        with st.container(border=True,key="surface_settings"):
            section("Spatial clustering","Haversine distance · Ball Tree · 500 m radius · 20 minimum samples")
            st.write("DBSCAN grouped locations before the scores were averaged. It assigned 163,545 records to clusters and marked 250 as noise. The largest cluster spans most records, so its centre alone cannot identify a specific dangerous intersection.")
            sweep=pd.read_csv(DATA/"dbscan_parameter_search.csv")
            st.dataframe(sweep.drop(columns="eps_radians"),hide_index=True,width="stretch")
    with e:
        with st.container(border=True,key="surface_newdownloads"):
            section("Experiment exports","Aggregated tables only. Individual collision identifiers are excluded.")
            for label,name in [("Cluster statistics","cluster_level_risk_statistics"),("Hotspot summary","hotspot_statistics_summary"),("Monthly scores","extension_months"),("DBSCAN settings","dbscan_parameter_search"),("Test metrics","basepaper_final_test_metrics"),("Grouped SHAP values","extension_shap")]:
                f=DATA/(name+".csv")
                st.download_button(label,f.read_bytes(),f.name,"text/csv",icon=":material/download:",on_click="ignore",key="ex_"+name)
