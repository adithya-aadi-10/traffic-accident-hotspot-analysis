import streamlit as st
from modules.ui import header, section, note
from modules.data_loader import TITLE, ROOT
from modules.explanation_generator import FEATURES, UNITS, NAMES, GROUP
import pandas as pd


def render(d, cache, error):
    header("About the project", "ICMLDE 2026 · Paper 1468 · Amrita Vishwa Vidyapeetham, Amaravati")
    with st.container(border=True, key="surface_about_8"):
        section(TITLE)
        st.write(
            "A table of predicted scores makes it difficult to see which locations stand out, how scores vary across time or which inputs influence the model. This application connects the archived predictions to an interactive map, comparisons and model explanations."
        )
        st.write(
            "The original study combined NYC collision records, NOAA weather observations and OpenStreetMap road and point-of-interest information. The application reads the existing Phase 3.2 exports. It does not collect live traffic data."
        )
    with st.container(border=True, key="surface_about_12"):
        section("Study and software architecture")
        st.image(str(ROOT / "documentation" / "Architecture.png"), width="stretch")
    with st.expander("Which results belong to each experiment?", expanded=True):
        st.markdown("""**Conference archive** · Overview, hotspot map, analytics and reports use the original 34,619 risk records and 78 mapped hotspots.

**2019 evaluation** · Model results and permutation importance use saved outputs from the separate Kaggle implementation. Its spatial experiment uses gradient boosting predictions aggregated by road segment.

**Colab workflow** · The preprocessing notebook prepares collision, weather and road data. The preparation notebook covers target handling, training-only SMOTEENN and feature selection. Notebook 2 specifies ten time steps and task-specific Kernel SHAP. Notebook 3 aggregates predictions by cluster. The extension uses the supplied Notebook 2 checkpoint and Notebook 3 outputs. Exact grouped SHAP was computed separately for 50 sequences, using 16 training references. It differs from the proposed Kernel SHAP procedure.""")
    with st.expander("How the conference model works", expanded=True):
        st.markdown("""**Model.** Each risk input contains 12 ordered observations from one segment, with 17 variables per step. A 64-filter temporal convolution, max pooling, bidirectional LSTM and two-head self-attention form the shared representation. The network has a sigmoid risk head and a four-class severity head.

**Geography.** The original analysis took 8,655 risk records in the highest scoring quarter. DBSCAN used Haversine distance, a 1 km neighborhood, at least 20 samples and a Ball Tree index. It assigned 8,038 candidates to clusters and marked 617 as noise.

**Integration.** The exported coordinate lookup matched 17,372 risk records to 78 clusters. This count includes lower-scoring records at the same coordinates. Each original hotspot score is the mean across its assigned records. Quartiles determine the relative tiers. The exported rank field covers the first 30 hotspots.""")
    with st.expander("Conference archive · optional SHAP method"):
        st.write(
            "The explainer uses the trained risk head in inference mode. It swaps whole 12-step feature trajectories between one test sequence and a sample of training sequences. Each feature’s average marginal contribution is estimated over random orders and their reverses. The reference plus the 17 contributions should reproduce the model score."
        )
        st.write(
            "The global sample is drawn uniformly. Additional records support location summaries. Mean absolute contribution measures magnitude. Mean signed contribution measures direction. Small and correlated samples require caution."
        )
        st.dataframe(
            pd.DataFrame(
                {"Model input": FEATURES, "Description": NAMES, "Units": UNITS, "Group": GROUP}
            ),
            hide_index=True,
        )
    with st.expander("Tools, limitations and future work"):
        st.write(
            "Streamlit, Pandas, NumPy, Plotly, Folium, Leaflet, Streamlit-Folium and ReportLab run the dashboard. TensorFlow, Keras, SHAP and Matplotlib run separately for explanations."
        )
        st.write(
            "Every test risk label was positive at 0.5. Severity predictions collapsed to one class. Neither output establishes real-world crash probabilities. Coordinates are reproduced as recorded, including points outside NYC. Sample coverage varies by segment and month."
        )
        st.write(
            "Future work could check score calibration on independent periods, review the geographical coverage and examine the stability of explanations under different training backgrounds."
        )
    note(
        "The dashboard is a retrospective teaching and analysis tool. It cannot issue live safety alerts or recommend safe routes."
    )
