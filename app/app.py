import sys
from pathlib import Path

import pandas as pd
import streamlit as st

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

_INPUT_TABS_HTML = (
    '<div class="aiq-input-tabs" role="tablist" aria-label="Review input mode">'
    '<button class="aiq-input-tab-pill aiq-input-tab-pill--active" '
    'type="button" role="tab" aria-selected="true" data-aiq-tab="text">'
    f'{ICONS["keyboard"]}<span>Text Input</span>'
    '</button>'
    '<button class="aiq-input-tab-pill aiq-input-tab-pill--voice" '
    'type="button" role="tab" aria-selected="false" data-aiq-tab="voice" '
    'title="Click to start live voice input; click again to stop.">'
    '<span class="aiq-mic-icon" aria-hidden="true"><span></span></span>'
    '<span>Voice Input</span>'
    '</button>'
    '<span class="aiq-voice-status" aria-live="polite" data-aiq-voice-status></span>'
    '</div>'
)

_INPUT_TABS_JS = """
export default function(component) {
  const { parentElement } = component;
  const textBtn = parentElement.querySelector('[data-aiq-tab="text"]');
  const voiceBtn = parentElement.querySelector('[data-aiq-tab="voice"]');
  const statusEl = parentElement.querySelector('[data-aiq-voice-status]');
  if (!textBtn || !voiceBtn) return;

  const SpeechRecognition = window.SpeechRecognition || window.webkitSpeechRecognition;
  const nativeValueSetter = Object.getOwnPropertyDescriptor(
    window.HTMLTextAreaElement.prototype,
    "value"
  ).set;

  let recognition = null;
  let isListening = false;
  let manualStop = false;
  let receivedSpeech = false;
  let baseText = "";
  let latestCombined = "";
  let errorMessage = "";
  let focusTimer = null;

  const findTextarea = () =>
    document.querySelector('[class*="st-key-aiq_white_dash_input"] textarea') ||
    document.querySelector('textarea[aria-label="Enter customer review"]');

  const setStatus = (message, kind = "") => {
    if (!statusEl) return;
    statusEl.textContent = message;
    statusEl.classList.toggle("is-listening", kind === "listening");
    statusEl.classList.toggle("is-error", kind === "error");
  };

  const setActiveMode = (mode, listening = false) => {
    const isText = mode === "text";
    textBtn.classList.toggle("aiq-input-tab-pill--active", isText);
    textBtn.setAttribute("aria-selected", String(isText));
    voiceBtn.classList.toggle("aiq-input-tab-pill--active", !isText);
    voiceBtn.setAttribute("aria-selected", String(!isText));
    voiceBtn.classList.toggle("aiq-input-tab-pill--listening", !isText && listening);
  };

  const setTextareaValue = (textarea, value) => {
    if (!textarea) return;
    nativeValueSetter.call(textarea, value);
    textarea.dispatchEvent(new Event("input", { bubbles: true }));
  };

  const focusTextareaAtEnd = (textarea) => {
    if (!textarea) return;
    textarea.focus({ preventScroll: true });
    try {
      const len = textarea.value.length;
      textarea.setSelectionRange(len, len);
    } catch (_) {}
  };

  const commitTextareaValue = (textarea, value, refocus = true) => {
    if (!textarea) return;
    setTextareaValue(textarea, value);
    textarea.dispatchEvent(new Event("change", { bubbles: true }));
    textarea.blur();
    if (refocus) {
      window.setTimeout(() => focusTextareaAtEnd(textarea), 0);
    }
  };

  const stopVoice = (shouldAbort = false) => {
    if (!recognition) return;
    manualStop = true;
    try {
      if (shouldAbort) {
        recognition.abort();
      } else {
        recognition.stop();
      }
    } catch (_) {}
  };

  const startVoice = () => {
    if (!SpeechRecognition) {
      setActiveMode("text", false);
      setStatus("Live voice input requires Chrome or Edge.", "error");
      return;
    }

    const textarea = findTextarea();
    baseText = textarea ? textarea.value.trimEnd() : "";
    latestCombined = baseText;
    receivedSpeech = false;
    manualStop = false;
    errorMessage = "";

    const rec = new SpeechRecognition();
    rec.lang = document.documentElement.lang || "en-US";
    rec.continuous = false;
    rec.interimResults = true;
    rec.maxAlternatives = 1;

    rec.onstart = () => {
      isListening = true;
      setActiveMode("voice", true);
      setStatus("Listening...", "listening");
    };

    rec.onresult = (event) => {
      let finalPart = "";
      let interimPart = "";
      for (let i = 0; i < event.results.length; i += 1) {
        const chunk = event.results[i][0].transcript;
        if (event.results[i].isFinal) {
          finalPart += chunk;
        } else {
          interimPart += chunk;
        }
      }
      const spoken = (finalPart + interimPart).trimStart();
      if (spoken) {
        receivedSpeech = true;
      }
      const combined = baseText
        ? (spoken ? `${baseText} ${spoken}` : baseText)
        : spoken;
      latestCombined = combined;
      setTextareaValue(findTextarea(), combined);
    };

    rec.onerror = (event) => {
      if (event.error === "aborted" && manualStop) return;
      if (event.error === "no-speech") {
        errorMessage = "No speech detected.";
      } else if (event.error === "not-allowed" || event.error === "service-not-allowed") {
        errorMessage = "Microphone permission denied.";
      } else {
        errorMessage = `Voice error: ${event.error}`;
      }
    };

    rec.onend = () => {
      recognition = null;
      isListening = false;
      setActiveMode("text", false);
      if (errorMessage) {
        setStatus(errorMessage, "error");
        errorMessage = "";
      } else {
        setStatus("");
      }
      const activeTextarea = findTextarea();
      if (receivedSpeech) {
        commitTextareaValue(activeTextarea, latestCombined, true);
      } else {
        focusTextareaAtEnd(activeTextarea);
      }
    };

    recognition = rec;
    try {
      rec.start();
    } catch (_) {
      recognition = null;
      isListening = false;
      setActiveMode("text", false);
      setStatus("Unable to start voice input.", "error");
    }
  };

  textBtn.onclick = () => {
    errorMessage = "";
    if (isListening || recognition) {
      stopVoice(false);
    } else {
      setActiveMode("text", false);
      setStatus("");
      focusTextareaAtEnd(findTextarea());
    }
  };

  voiceBtn.onclick = () => {
    if (isListening || recognition) {
      stopVoice(false);
    } else {
      startVoice();
    }
  };

  const handleAnalyzePointerDown = (event) => {
    if (!isListening && !recognition) return;
    const target = event.target;
    if (target && target.closest && target.closest('[class*="st-key-aiq_analyze_single_btn"]')) {
      stopVoice(false);
      if (receivedSpeech) {
        commitTextareaValue(findTextarea(), latestCombined, false);
      }
    }
  };
  document.addEventListener("pointerdown", handleAnalyzePointerDown, true);

  // Focus the textarea on initial mount so the blinking cursor is visible right away.
  let attempts = 0;
  const focusWhenReady = () => {
    const textarea = findTextarea();
    if (textarea) {
      if (document.activeElement === document.body || document.activeElement === null) {
        focusTextareaAtEnd(textarea);
      }
      return;
    }
    if (attempts < 10) {
      attempts += 1;
      focusTimer = window.setTimeout(focusWhenReady, 40);
    }
  };
  focusWhenReady();

  return () => {
    if (focusTimer !== null) {
      window.clearTimeout(focusTimer);
    }
    document.removeEventListener("pointerdown", handleAnalyzePointerDown, true);
    if (recognition) {
      manualStop = true;
      try {
        recognition.abort();
      } catch (_) {}
      recognition = null;
    }
  };
}
"""

_input_tabs_component = st.components.v2.component(
    "aiq_review_input_tabs",
    html=_INPUT_TABS_HTML,
    js=_INPUT_TABS_JS,
    isolate_styles=False,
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
            _input_tabs_component(key="aiq_review_input_tabs_widget")
            review = st.text_area(
                "Enter customer review",
                value=st.session_state.get("aiq_last_single_review", ""),
                placeholder=(
                    "Example: The food was delicious, but the service was slow "
                    "and the prices were expensive."
                ),
                height=112,
                label_visibility="collapsed",
                key="aiq_review_textarea",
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
