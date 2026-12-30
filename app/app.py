import base64
import sys
from pathlib import Path

import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

# --------------------------------------------------
# IMPORT INTEGRATION FUNCTION & UI THEME
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) in sys.path:
    sys.path.remove(str(PROJECT_ROOT))
sys.path.insert(0, str(PROJECT_ROOT))

from app.about_model import render_about_model
from app.bulk_analysis import render_bulk_analysis
from src.integration import analyze_review
from src.voice import get_groq_api_key, transcribe_groq
from app.ui_theme import (
    ICONS,
    build_sentiment_by_aspect_figure,
    compute_session_metrics,
    init_session_state,
    inject_theme_css,
    open_panel,
    record_session_analysis,
    render_footer,
    render_highlighted_review,
    render_html,
    render_kpi_row,
    render_page_header,
    render_results_table,
    render_section_heading,
    render_sentiment_distribution_card,
    render_sidebar,
)


# --------------------------------------------------
# PAGE CONFIGURATION & THEME
# --------------------------------------------------

st.set_page_config(
    page_title="AspectIQ | ABSA Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded",
)

inject_theme_css()
init_session_state()

# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

page = render_sidebar(nav_key="aspectiq_main_nav_radio")

PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}

# Custom Streamlit component for live voice-to-text:
# - Groq Whisper primary path (chunked MediaRecorder restart every ~2.5s)
# - Browser Web Speech API fallback (natively streaming interimResults=true)
_VOICE_COMPONENT_DIR = PROJECT_ROOT / "app" / "components" / "voice_input"
voice_input_component = components.declare_component(
    "voice_input",
    path=str(_VOICE_COMPONENT_DIR),
)

AI_ROBOT_HEAD_HTML = (
    '<div class="aiq-robot-stage" aria-hidden="true">'
    '<div class="aiq-robot-aura"></div>'
    '<div class="aiq-robot-orbit aiq-robot-orbit-back"></div>'
    '<div class="aiq-robot-orbit aiq-robot-orbit-front"></div>'
    '<div class="aiq-robot-neck"></div>'
    '<div class="aiq-robot-neck-base"></div>'
    '<div class="aiq-robot-pedestal"></div>'
    '<div class="aiq-robot-head">'
    '<div class="aiq-robot-antenna"></div>'
    '<div class="aiq-robot-ear aiq-robot-ear-left"><i></i><i></i></div>'
    '<div class="aiq-robot-ear aiq-robot-ear-right"><i></i><i></i></div>'
    '<div class="aiq-robot-shell">'
    '<div class="aiq-robot-faceplate">'
    '<div class="aiq-robot-forehead"><span></span></div>'
    '<div class="aiq-robot-eyes"><i></i><i></i></div>'
    '<div class="aiq-robot-bridge"></div>'
    '<div class="aiq-robot-mouth"><i></i><i></i><i></i></div>'
    '<div class="aiq-robot-cheek aiq-robot-cheek-left"></div>'
    '<div class="aiq-robot-cheek aiq-robot-cheek-right"></div>'
    '</div>'
    '</div>'
    '</div>'
    '</div>'
)


# --------------------------------------------------
# HELPERS (PRESENTATION ONLY)
# --------------------------------------------------

def _sentiment_counts_from_series(series: pd.Series) -> dict[str, int]:
    norm = series.astype(str).str.strip().str.lower()
    return {
        "Positive": int((norm == "positive").sum()),
        "Negative": int((norm == "negative").sum()),
        "Neutral": int((norm == "neutral").sum()),
    }


def _render_single_analysis_results(review_text: str, predictions: list[dict]) -> None:
    results = pd.DataFrame(predictions)
    results.columns = [str(col).lower().strip() for col in results.columns]

    required_columns = {"aspect", "sentiment"}
    if not required_columns.issubset(results.columns):
        st.error("Integration output must contain 'aspect' and 'sentiment' columns.")
        return

    counts = _sentiment_counts_from_series(results["sentiment"])

    with open_panel("white", "dash_results"):
        render_section_heading("Analysis Results", "check", "green")

        # Row 1: Aspect-Sentiment Table + Original Review Highlight
        row1_col1, row1_col2 = st.columns([1.22, 1.0], gap="medium")
        with row1_col1:
            render_results_table(results)
        with row1_col2:
            render_highlighted_review(review_text, predictions)

        render_html('<div style="height:0.65rem;"></div>')

        # Row 2: Sentiment Distribution + Sentiment by Aspect Chart
        row2_col1, row2_col2 = st.columns([0.9, 1.35], gap="medium")
        with row2_col1:
            render_sentiment_distribution_card(counts, title="Sentiment Distribution")
        with row2_col2:
            with open_panel("soft", "dash_aspect_chart"):
                fig_aspect = build_sentiment_by_aspect_figure(
                    results,
                    aspect_col="aspect",
                    sentiment_col="sentiment",
                    top_n=8,
                    height=225,
                    title="Sentiment by Aspect",
                )
                st.plotly_chart(fig_aspect, width="stretch", config=PLOTLY_CONFIG)


# --------------------------------------------------
# 1. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    render_page_header(
        title="AspectIQ – ABSA Dashboard",
        subtitle="Aspect-Based Sentiment Analysis Platform",
    )

    # Top row: 5 live KPI cards from actual session data
    render_kpi_row(compute_session_metrics())

    # Enter Your Review Card
    with open_panel("white", "dash_input"):
        render_section_heading("Enter Your Review", "chat")
        render_html(
            '<div class="aiq-hero-copy">'
            '<span class="aiq-hero-eyebrow">Aspect-level AI insights</span>'
            '<p>Discover what customers value in every part of their experience.</p>'
            '</div>'
        )

        in_col, art_col = st.columns([3.0, 1.0], gap="medium")

        with in_col:
            if "review_text" not in st.session_state:
                st.session_state["review_text"] = st.session_state.get(
                    "aiq_last_single_review", ""
                )

            voice_event = voice_input_component(
                groq_available=bool(get_groq_api_key()),
                existing_text=st.session_state.get("review_text", ""),
                force_web_speech=bool(
                    st.session_state.get("voice_force_web_speech", False)
                ),
                key="voice_input",
            )

            # Process voice events before instantiating the keyed text_area.
            if isinstance(voice_event, dict):
                event_id = voice_event.get("event_id")
                if not event_id or event_id != st.session_state.get(
                    "voice_last_event_id"
                ):
                    if event_id:
                        st.session_state["voice_last_event_id"] = event_id

                    if voice_event.get("chunk_audio_b64"):
                        try:
                            audio_bytes = base64.b64decode(
                                voice_event["chunk_audio_b64"]
                            )
                            chunk_text = transcribe_groq(
                                audio_bytes,
                                filename=str(
                                    voice_event.get("filename") or "audio.webm"
                                ),
                            )
                        except Exception:
                            # Any Groq STT error triggers Web Speech fallback for this session.
                            st.session_state["voice_force_web_speech"] = True
                            st.rerun()
                        else:
                            if chunk_text:
                                current_text = st.session_state.get(
                                    "review_text", ""
                                ).rstrip()
                                st.session_state["review_text"] = (
                                    f"{current_text} {chunk_text}".strip()
                                    if current_text
                                    else chunk_text
                                )
                                st.rerun()
                    elif voice_event.get("text"):
                        spoken_text = str(voice_event["text"]).strip()
                        session_id = voice_event.get("session_id")
                        if session_id and session_id != st.session_state.get(
                            "voice_ws_session_id"
                        ):
                            st.session_state["voice_ws_session_id"] = session_id
                            st.session_state["voice_ws_base_text"] = (
                                st.session_state.get("review_text", "").rstrip()
                            )

                        if session_id:
                            base_text = st.session_state.get(
                                "voice_ws_base_text", ""
                            )
                            updated_text = (
                                f"{base_text} {spoken_text}".strip()
                                if base_text and spoken_text
                                else (spoken_text or base_text)
                            )
                        else:
                            # Fallback if an event sends {text, is_final} without session_id.
                            is_final = bool(voice_event.get("is_final"))
                            prev_interim = st.session_state.get(
                                "voice_last_interim", ""
                            )
                            current_text = st.session_state.get("review_text", "")
                            if prev_interim and current_text.endswith(prev_interim):
                                current_text = current_text[
                                    : -len(prev_interim)
                                ].rstrip()
                            updated_text = (
                                f"{current_text} {spoken_text}".strip()
                                if current_text and spoken_text
                                else (spoken_text or current_text)
                            )
                            st.session_state["voice_last_interim"] = (
                                "" if is_final else spoken_text
                            )

                        if updated_text != st.session_state.get("review_text", ""):
                            st.session_state["review_text"] = updated_text
                            st.rerun()

            review = st.text_area(
                "Enter customer review",
                placeholder=(
                    "Example: The food was delicious, but the service was slow "
                    "and the prices were expensive."
                ),
                height=112,
                label_visibility="collapsed",
                key="review_text",
            )
            btn_col, hint_col = st.columns([1.6, 2.2], gap="small")
            with btn_col:
                analyze_clicked = st.button(
                    "Analyze Review",
                    type="primary",
                    width="stretch",
                    key="aiq_analyze_single_btn",
                )
            with hint_col:
                render_html(
                    '<p class="aiq-muted-note" style="margin-top:0.42rem;">'
                    'Extracts aspect terms (ATE) and classifies sentiment (ASC) using DistilBERT.'
                    '</p>'
                )

        with art_col:
            render_html(AI_ROBOT_HEAD_HTML)

    if analyze_clicked:
        if not review.strip():
            st.warning("Please enter a review first.")
        else:
            try:
                with st.spinner("Analyzing your review..."):
                    predictions = analyze_review(review)

                st.session_state["aiq_last_single_review"] = review
                st.session_state["aiq_last_single_results"] = predictions
                record_session_analysis("single", review, predictions)

                if not predictions:
                    st.warning("No aspects were identified in this review.")
                else:
                    st.rerun()

            except Exception as e:
                st.error(f"Error during review analysis: {e}")

    # Analysis Results Card
    last_review = st.session_state.get("aiq_last_single_review", "")
    last_results = st.session_state.get("aiq_last_single_results")

    if last_results:
        _render_single_analysis_results(last_review, last_results)
    else:
        with open_panel("white", "dash_results_empty"):
            render_section_heading("Analysis Results", "check", "green")
            render_html(
                '<div class="aiq-empty-state">'
                '<strong>No review analyzed yet</strong>'
                '<p>Enter a customer review above and click <b>Analyze Review</b> to view '
                'extracted aspects, sentiment labels, confidence scores, inline highlights, '
                'and interactive sentiment charts.</p>'
                '</div>'
            )

    render_bulk_analysis(prefix="dashboard", show_page_header=False)

    # Compact "How AspectIQ Works" strip
    with open_panel("white", "dash_workflow"):
        render_section_heading("How AspectIQ Works", "cpu", "indigo")
        render_html(
            '<div class="aiq-flow">'
            '<div class="aiq-flow-step"><div class="aiq-flow-title"><span class="aiq-flow-num">1</span>Review Input</div>'
            '<p class="aiq-flow-desc">Submit an individual review or upload a CSV/PDF batch of customer feedback.</p></div>'
            '<div class="aiq-flow-step"><div class="aiq-flow-title"><span class="aiq-flow-num">2</span>Aspect Extraction (ATE)</div>'
            '<p class="aiq-flow-desc">DistilBERT token classification identifies exact aspect spans via BIO tagging.</p></div>'
            '<div class="aiq-flow-step"><div class="aiq-flow-title"><span class="aiq-flow-num">3</span>Sentiment (ASC)</div>'
            '<p class="aiq-flow-desc">DistilBERT sequence classification labels each aspect Positive, Negative, or Neutral.</p></div>'
            '<div class="aiq-flow-step"><div class="aiq-flow-title"><span class="aiq-flow-num">4</span>Visual Insights</div>'
            '<p class="aiq-flow-desc">Explore highlighted text, confidence scores, distribution bars, and exportable tables.</p></div>'
            '</div>'
        )


# --------------------------------------------------
# 2. BULK REVIEW ANALYSIS
# --------------------------------------------------

elif page == "Bulk Review Analysis":
    render_bulk_analysis(prefix="bulk")


# --------------------------------------------------
# 3. ABOUT MODEL
# --------------------------------------------------

elif page == "About Model":
    render_about_model()


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

render_footer()
