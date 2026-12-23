import numpy as np
import pandas as pd
import streamlit as st
import plotly.graph_objects as go
from .ui import plot, section, note
from .visualizations import style, TEAL, BLUE, RED
from .data_loader import DATA


def bars(labels, values, axis, signed=False):
    order=np.argsort(abs(values))
    v=values[order]
    fig=go.Figure(go.Bar(y=labels[order],x=v,orientation="h",
        marker_color=[RED if x<0 else BLUE if signed else TEAL for x in v],
        hovertemplate="%{y}<br>%{x:.6f}<extra></extra>"))
    plot(style(fig,345).update_yaxes(showgrid=False,dtick=1)
        .update_xaxes(title=axis,showgrid=True,gridcolor="#283a51",zeroline=True,zerolinecolor="#8499b4"))


def explain():
    table=pd.read_csv(DATA/"extension_shap.csv")
    data=np.loadtxt(DATA/"extension_cases.csv",delimiter=",")
    labels=table.Feature.to_numpy()
    with st.container(border=True,key="surface_exact"):
        section("Feature contributions", "Notebook 2 · 50 randomly sampled test sequences · 16 training references")
        view=st.radio("Explanation",["Global ranking","Single sequence"],horizontal=True,label_visibility="collapsed")
        options=["Risk","Class 0","Class 1","Class 2","Class 3"]
        if view=="Global ranking":
            task=st.selectbox("Model output",["Risk","Severity"]+options[1:])
            vals=table[task].to_numpy()
            st.write(f"**{labels[vals.argmax()]}** has the largest mean absolute contribution for this output ({vals.max():.4f}).")
            bars(labels,vals,"Mean absolute SHAP value")
            st.caption("Severity averages absolute contributions across all four output classes. Larger bars indicate stronger model influence in this sample.")
            st.download_button("Download grouped SHAP",table.to_csv(index=False),"extension_shap.csv","text/csv",on_click="ignore")
        else:
            a,b=st.columns(2)
            task=a.selectbox("Output to explain",options)
            i=b.selectbox("Anonymous sequence",list(range(1,51)))-1
            k=options.index(task)
            base,score=data[i,k],data[i,5+k]
            values=data[i,10:].reshape(10,5)[:,k]
            for col,label,val in zip(st.columns(3),["Reference","Net contribution","Model output"],[base,values.sum(),score]):
                col.metric(label,f"{val:.5f}")
            bars(labels,values,"Signed SHAP value",True)
            st.caption("Teal raises the score relative to the reference. Coral lowers it. IDs are sample numbers only.")
        note("Vehicle factors can be recorded after a collision. These explanations describe the model’s scores, not crash causes or a future crash probability.")
        with st.expander("Method and validation"):
            st.write("All 1,024 subsets of 10 feature groups were evaluated for each sampled sequence. Each group retains all its encoded columns and all 10 time steps. Missing groups use values from 16 fixed training sequences. The results are exact for this finite reference set, not the full population.")
            st.write("The saved model weights were evaluated on CPU. Across 163,795 examples the largest absolute score change versus the saved predictions was 0.000412 or less. Ten risk labels and 33 severity labels differed. Metrics use the original export. The explanations reconstruct the CPU outputs within 0.000001.")
