"""Launch with python -m streamlit run app.py from the project directory."""

import importlib
import streamlit as st
from base64 import b64encode
from modules.data_loader import load, ROOT, DATA, FILES, CACHE
from modules.explanation_generator import load_cache
from modules.ui import html

st.set_page_config(
    page_title="Traffic Atlas · NYC",
    page_icon=":material/route:",
    layout="wide",
    initial_sidebar_state="auto",
)
skyline = b64encode((ROOT / "assets" / "skyline.svg").read_bytes()).decode()
css = (ROOT / "assets" / "style.css").read_text(encoding="utf-8")
html("<style>" + css.replace("SKYLINE_SVG", skyline) + "</style>")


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
        view = importlib.import_module("views." + name)
        if name == "overview":
            return view.render(study, cache, error, pages[1])
        view.render(study, cache, error)

    render.__name__ = name
    return render


if "uploaded_shap" in st.session_state:
    cache = st.session_state["uploaded_shap"]
    error = ""
entries = [
    ("overview", "2016–19 overview", "space_dashboard"),
    ("interactive_map", "Hotspot map", "map"),
    ("explainable_ai", "Explainable AI", "account_tree"),
    ("hotspot_analytics", "Analytics", "query_stats"),
    ("reports", "Reports", "download"),
    ("about", "About", "info"),
    ("results", "Benchmarks", "science"),
    ("extension", "Hotspot explorer", "hub"),
]
pages = [
    st.Page(screen(key), title=label, icon=f":material/{sym}:", default=(i == 7))
    for i, (key, label, sym) in enumerate(entries)
]
current = st.navigation(pages, position="hidden")
with st.sidebar:
    html("""<div class="brand"><svg width="38" height="38" viewBox="0 0 40 40" fill="none">
    <rect width="40" height="40" rx="11" fill="#346CFF"/>
    <path d="M7 12L16 8L24 12L33 8V28L24 32L16 28L7 32Z" fill="#FFF"/>
    <path d="M16 8L24 12V32L16 28Z" fill="#B8D4FF"/>
    <path d="M10 24L17 17L22 21L30 14" stroke="#255BE7" stroke-width="2.4" stroke-linecap="round" stroke-linejoin="round"/>
    </svg><div>Traffic Atlas<small>Road safety analytics</small></div></div>""")
    for title, group in [("Project extension", [7, 2]), ("Conference archive", [0, 1, 3, 4]), ("Resources", [6, 5])]:
        html(f'<div class="sidecap">{title}</div>')
        for i in group:
            with st.container(key="active_nav" if current.url_path == pages[i].url_path else f"nav_{i}"):
                st.page_link(pages[i], use_container_width=True)
    html("""<div class="context"><div class="sidecap">Study area</div>
    <strong>New York City region</strong><div>Historical collision data</div></div>""")
current.run()
html('<div class="credit">Traffic Atlas &nbsp; / &nbsp; Amrita Vishwa Vidyapeetham &nbsp; · &nbsp; Amaravati</div>')
