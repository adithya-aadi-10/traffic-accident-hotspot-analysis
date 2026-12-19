"""Launch with python -m streamlit run app.py from the project directory."""

import importlib
import streamlit as st
from modules.data_loader import load, ROOT, DATA, FILES, CACHE
from modules.explanation_generator import load_cache
from modules.ui import html

st.set_page_config(
    page_title="Traffic Atlas · NYC",
    page_icon=":material/route:",
    layout="wide",
    initial_sidebar_state="auto",
)
html("<style>" + (ROOT / "assets" / "style.css").read_text(encoding="utf-8") + "</style>")


@st.cache_data(show_spinner=False, max_entries=2)
def open_study(stamp):
    d = load()
    x, msg = load_cache(d.risk)
    return d, x, msg


paths = [DATA / (f + (".csv.gz" if f=="integrated_predictions" else ".csv")) for f in FILES] + [CACHE]
try:
    study, cache, error = open_study(
        tuple(p.stat().st_mtime_ns if p.exists() else 0 for p in paths)
    )
except (OSError, ValueError, KeyError, AttributeError) as exc:
    st.error(f"Cannot open the conference export. {exc}")
    st.stop()


def screen(name):
    def render():
        importlib.import_module("views." + name).render(study, cache, error)

    render.__name__ = name
    return render


if "uploaded_shap" in st.session_state:
    cache = st.session_state["uploaded_shap"]
    error = ""
entries = [
    ("overview", "Overview", "space_dashboard"),
    ("interactive_map", "Hotspot map", "map"),
    ("explainable_ai", "Explainable AI", "account_tree"),
    ("hotspot_analytics", "Analytics", "query_stats"),
    ("reports", "Reports", "download"),
    ("about", "About", "info"),
]
pages = [
    st.Page(screen(key), title=label, icon=f":material/{sym}:", default=(i == 0))
    for i, (key, label, sym) in enumerate(entries)
]
current = st.navigation(pages, position="hidden")
with st.sidebar:
    html("""<div class="brand"><svg width="37" height="40" viewBox="0 0 36 40" fill="none">
    <path d="M18 38C15 34 3 23 3 16a15 15 0 0130 0c0 7-12 18-15 22" fill="#52DAC0"/>
    <path d="M10 21v-4h5v-5h7v-3M22 12v9h5" stroke="#102941" stroke-width="2.6" stroke-linecap="round"/>
    <circle cx="10" cy="22" r="2.8" fill="#102941"/><circle cx="22" cy="9" r="2.8" fill="#102941"/></svg>
    <div>Traffic Atlas<small>Road safety research</small></div></div><div class="sidecap">Workspace</div>""")
    for i, p in enumerate(pages):
        if i == 4:
            html('<div class="sidecap">Resources</div>')
        st.page_link(p, use_container_width=True)
    shap_status = f"{len(cache):,} explanations" if cache is not None else "SHAP file pending"
    html(
        f'<div class="context"><strong>Conference dataset</strong><br>ICMLDE 2026 · Paper 1468<br>'
        f"<span>●</span> &nbsp; Historical results<br>{shap_status}</div>"
    )
current.run()
