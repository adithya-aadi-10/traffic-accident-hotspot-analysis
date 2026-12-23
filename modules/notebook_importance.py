import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from .data_loader import DATA
from .ui import section, plot, note
from .visualizations import style, TEAL, BLUE


def show_permutation():
    df = pd.read_csv(DATA / "importance.csv")
    with st.container(border=True,key="surface_importance"):
        section("What influenced the risk model?", "HistGradientBoosting · 20,000 validation records · three shuffles per feature")
        st.write("Shuffling the one-way road indicator reduced ROC-AUC by 0.0522 on average. Food and retail locations within 100 m came next.")
        count = st.select_slider("Features shown", options=[5,10,15,20,30], value=10)
        part = df.head(count).iloc[::-1]
        labels = part.Feature.str.split("__").str[-1].str.replace("_"," ").str.replace("missingindicator","missing").str.replace("poi ","POI ")
        fig = go.Figure(go.Bar(y=labels,x=part["Mean decrease"],orientation="h",marker_color=TEAL,
            error_x=dict(array=part["Std dev"],color="#b4d6ff",thickness=1),
            hovertemplate="%{y}<br>Mean drop %{x:.6f}<extra></extra>"))
        plot(style(fig,90+count*31).update_yaxes(showgrid=False,dtick=1)
             .update_xaxes(title="Mean decrease in ROC-AUC"))
        st.caption("Whiskers show one standard deviation. Permutation importance measures the model’s reliance on a feature. It cannot establish crash causes or explain individual predictions.")
        st.download_button("Download 30 feature scores",df.to_csv(index=False),"permutation_importance.csv","text/csv",on_click="ignore")


def show_groups():
    with st.container(border=True,key="surface_task_shap"):
        section("Notebook 2 · Kernel SHAP", "Upload basepaper_shap_feature_group_importance.csv to compare the two tasks.")
        file = st.file_uploader("Grouped SHAP values",type="csv")
        if file is None:
            return
        cols = ["risk_mean_abs_shap","severity_mean_abs_shap","combined_importance"]
        try:
            df = pd.read_csv(file,nrows=201)
            vals = df[cols].astype(float)
            names = df.feature_group.fillna("").astype(str).str.strip()
            if (not 0 < len(df) <= 200 or not names.is_unique or not names.str.len().between(1,100).all()
                or not np.isfinite(vals).all().all() or (vals<0).any().any()
                or not np.allclose(vals.iloc[:,0]+vals.iloc[:,1],vals.iloc[:,2],atol=1e-7)):
                raise ValueError
        except (ValueError,KeyError,TypeError,AttributeError):
            st.error("Check the Notebook 2 export. Each named group needs nonnegative risk and severity values that sum to its combined importance.")
            return
        plotdata = vals.assign(group=names).nlargest(20,cols[2]).iloc[::-1]
        fig = go.Figure()
        for col,label,color in zip(cols,["Risk","Severity"],[TEAL,BLUE]):
            fig.add_bar(x=plotdata[col],y=plotdata.group,name=label,orientation="h",marker_color=color)
        plot(style(fig,130+len(plotdata)*32).update_layout(barmode="stack",showlegend=True))
        st.caption("Uploaded group totals · up to 20 groups by combined importance. These values describe the uploaded run only.")
        st.dataframe(df[["feature_group"]+cols],hide_index=True,width="stretch")
