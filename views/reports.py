import streamlit as st
from modules.ui import header, section, filters, note
from modules.analytics import csv_bytes
from modules.report_generator import report
from modules.explanation_generator import importance, scoped, MIN_N


def render(d, cache, error):
    header(
        "Reports & downloads",
        "Export a selection or prepare a one-page briefing for a single hotspot.",
    )
    rows, h, scope = filters(d, "reports", True)
    a, b = st.columns(2, gap="medium")
    with a.container(border=True, key="surface_reports_10"):
        section("Data exports", f"{len(rows):,} risk rows · {len(h)} hotspots")
        export = rows.drop(columns=["severity_true", "severity_pred"], errors="ignore")
        st.download_button(
            "Risk records  ·  CSV",
            csv_bytes(export),
            "risk_records.csv",
            "text/csv",
            width="stretch",
            on_click="ignore",
        )
        if len(h):
            st.download_button(
                "Hotspot summary  ·  CSV",
                csv_bytes(h),
                "hotspot_summary_filtered.csv",
                "text/csv",
                width="stretch",
                on_click="ignore",
            )
        sample = scoped(cache, rows)
        if sample is not None:
            sample = sample[sample.global_sample]
        if sample is not None and len(sample) >= MIN_N:
            st.download_button(
                "SHAP importance  ·  CSV",
                csv_bytes(importance(sample)),
                "selection_shap.csv",
                "text/csv",
                width="stretch",
                on_click="ignore",
            )
            st.caption(f"{len(sample)} selected records in the global sample.")
        else:
            st.caption(
                "SHAP export requires at least five verified records in the filtered global sample."
            )
    with b.container(border=True, key="surface_reports_24"):
        section("Hotspot reports", "PDFs include only records assigned to the selected hotspots.")
        if len(h):
            st.download_button(
                "Selection report  ·  PDF",
                report(rows, h, scope, cache),
                "hotspots.pdf",
                "application/pdf",
                type="primary",
                width="stretch",
                on_click="ignore",
            )
            sid = st.selectbox(
                "Individual hotspot", h.cluster_id.tolist(), format_func=lambda i: f"Hotspot #{i}"
            )
            st.download_button(
                f"Hotspot #{sid}  ·  PDF",
                report(rows, h, scope, cache, sid),
                f"hotspot_{sid}.pdf",
                "application/pdf",
                width="stretch",
                on_click="ignore",
            )
        else:
            st.info("Select a hotspot tier with matching records to enable PDF downloads.")
    note(
        "CSV exports keep the original score and tier columns. Selected counts and means describe the current filters."
    )
    with st.expander("Preview the first 100 risk records"):
        st.dataframe(export.head(100), hide_index=True, width="stretch")
