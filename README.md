# Traffic Atlas

[Open the dashboard](https://traffic-atlas-nyc-1468.onrender.com/)

Run with Python 3.12, pip install -r requirements.txt and streamlit run app.py.

* Hotspot explorer uses Notebook 2 and 3 results for 163,795 collision sequences and 16 clusters. The binary target matches severity above class zero. Treat this as retrospective classification. The original decision scores and test metrics are retained.
* Explainable AI includes exact grouped Shapley contributions for 50 test sequences against 16 training references. No model training runs on the server.
* Conference archive retains 78 hotspots and the original analysis. Benchmarks use a separate segment-level experiment. Neither shares SHAP scores with the extension.

To regenerate the extension explanation CSVs offline, run python scripts/explain_extension.py /path/to/notebook2_basepaper_outputs.zip from the app directory in a separate environment with Python 3.12, tensorflow-cpu 2.19.1, Keras 3.16.0 and pandas. Allow 5 GB temporary disk space. Keep the ZIP outside the repository. The script expects the supplied checkpoint architecture and feature order. The output is a grouped attribution over joint feature trajectories, not an encoded-column Kernel SHAP export.
