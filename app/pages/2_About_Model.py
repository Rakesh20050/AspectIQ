import sys
from pathlib import Path

import streamlit as st


# --------------------------------------------------
# IMPORT UI THEME
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from app.about_model import render_about_model
from app.ui_theme import (
    init_session_state,
    inject_theme_css,
    render_footer,
    render_multipage_sidebar,
)


# --------------------------------------------------
# PAGE CONFIGURATION & THEME
# --------------------------------------------------

st.set_page_config(
    page_title="AspectIQ | About the Model",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()
init_session_state()
render_multipage_sidebar()

render_about_model()

render_footer()
