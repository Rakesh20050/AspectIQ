"""Shared About Model and evaluation page."""
from __future__ import annotations

import pandas as pd
import streamlit as st

from app.ui_theme import (
    build_confusion_matrix_figure,
    build_score_bar_figure,
    load_evaluation_metrics,
    open_panel,
    render_eval_stat_card,
    render_html,
    render_page_header,
    render_section_heading,
)


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def render_about_model() -> None:
    """Render the common model, dataset, and evaluation information."""
    eval_data = load_evaluation_metrics()
    ate_metrics = eval_data.get("ATE_exact_span", {})
    asc_metrics = eval_data.get("ASC_gold_aspect", {})
    integrated_metrics = eval_data.get("End_to_end", {})
    per_class = asc_metrics.get("per_class", {})

    ate_precision = ate_metrics.get("precision", 0.8191) * 100
    ate_recall = ate_metrics.get("recall", 0.8704) * 100
    ate_f1 = ate_metrics.get("f1", 0.8440) * 100
    asc_accuracy = asc_metrics.get("accuracy", 0.8446) * 100
    asc_macro_f1 = asc_metrics.get("macro_f1", 0.7691) * 100
    integrated_accuracy = integrated_metrics.get("accuracy", 0.8551) * 100
    integrated_macro_f1 = integrated_metrics.get("macro_f1", 0.7815) * 100
    matched_aspects = int(integrated_metrics.get("matched_aspects", 973))
    predicted_aspects = int(integrated_metrics.get("predicted_aspects", 1205))

    negative_f1 = per_class.get("negative", {}).get("f1", 0.8010) * 100
    neutral_f1 = per_class.get("neutral", {}).get("f1", 0.5899) * 100
    positive_f1 = per_class.get("positive", {}).get("f1", 0.9165) * 100

    render_page_header(
        title="About Model",
        subtitle="Learn about the technology behind AspectIQ",
        icon_key="info",
    )

    row_one_left, row_one_right = st.columns(2, gap="medium")
    with row_one_left:
        with open_panel("white", "about_dataset"):
            render_section_heading("Dataset Information", "database")
            render_html(
                '<ul class="aiq-about-list">'
                '<li><span class="aiq-about-bullet"></span><span><b>Dataset:</b> SemEval-2014 Task 4 &mdash; Restaurant Reviews</span></li>'
                '<li><span class="aiq-about-bullet"></span><span><b>ATE Sentences:</b> 3,841 total (2,736 train &middot; 305 val &middot; 800 gold test)</span></li>'
                '<li><span class="aiq-about-bullet"></span><span><b>ASC Examples:</b> 4,722 total (3,248 train &middot; 354 val &middot; 1,120 gold test; conflict dropped)</span></li>'
                '<li><span class="aiq-about-bullet"></span><span><b>Domain:</b> English restaurant reviews; aspects extracted dynamically via BIO tagging</span></li>'
                '</ul>'
            )

    with row_one_right:
        with open_panel("white", "about_models"):
            render_section_heading("Model Details", "cpu", "indigo")
            render_html(
                '<ul class="aiq-about-list">'
                '<li><span class="aiq-about-bullet"></span><span><b>ATE:</b> DistilBERT token classification (<span class="aiq-code-pill">rakesh5/aspectiq-ate-distilbert</span>), BIO tags, max length 256</span></li>'
                '<li><span class="aiq-about-bullet"></span><span><b>ASC:</b> DistilBERT sequence classification (<span class="aiq-code-pill">satish1231/ASPECTIQ_ASC</span>), max length 384</span></li>'
                '<li><span class="aiq-about-bullet"></span><span><b>Aspect markers:</b> <span class="aiq-code-pill">[unused0]</span> and <span class="aiq-code-pill">[unused1]</span></span></li>'
                '<li><span class="aiq-about-bullet"></span><span><b>Sentiment classes:</b> Positive, Negative, and Neutral</span></li>'
                '</ul>'
            )

    row_two_left, row_two_right = st.columns(2, gap="medium")
    with row_two_left:
        with open_panel("white", "about_metrics"):
            render_section_heading("Evaluation Metrics", "chart")
            render_html(
                '<ul class="aiq-about-list">'
                f'<li><span class="aiq-about-bullet"></span><span><b>ATE:</b> Precision {ate_precision:.2f}% &middot; Recall {ate_recall:.2f}% &middot; F1 {ate_f1:.2f}%</span></li>'
                f'<li><span class="aiq-about-bullet"></span><span><b>ASC:</b> Accuracy {asc_accuracy:.2f}% &middot; Macro F1 {asc_macro_f1:.2f}%</span></li>'
                f'<li><span class="aiq-about-bullet"></span><span><b>Integrated:</b> Accuracy {integrated_accuracy:.2f}% &middot; Macro F1 {integrated_macro_f1:.2f}%</span></li>'
                '<li><span class="aiq-about-bullet"></span><span>Metrics are loaded from <span class="aiq-code-pill">integrated_evaluation.json</span></span></li>'
                '</ul>'
            )

    with row_two_right:
        with open_panel("white", "about_features"):
            render_section_heading("Key Features", "star", "amber")
            render_html(
                '<ul class="aiq-about-list">'
                '<li><span class="aiq-about-bullet green">&#10003;</span><span>ATE returns aspect spans and character offsets</span></li>'
                '<li><span class="aiq-about-bullet green">&#10003;</span><span>ASC returns aspect-level sentiment and confidence scores</span></li>'
                '<li><span class="aiq-about-bullet green">&#10003;</span><span>Single-review highlighting, bulk CSV/PDF analysis, and CSV export</span></li>'
                '</ul>'
            )

    with open_panel("white", "about_arch"):
        render_section_heading("AspectIQ System Architecture", "cpu", "indigo")
        render_html(
            '<div class="aiq-arch-grid">'
            '<div class="aiq-arch-node"><div class="aiq-arch-step">1</div><div class="aiq-arch-lbl">Customer Review</div><div class="aiq-arch-sub">Text / CSV / PDF</div></div>'
            '<div class="aiq-arch-node"><div class="aiq-arch-step">2</div><div class="aiq-arch-lbl">Input Processing</div><div class="aiq-arch-sub">Tokenization</div></div>'
            '<div class="aiq-arch-node highlight"><div class="aiq-arch-step">3</div><div class="aiq-arch-lbl">ATE Model</div><div class="aiq-arch-sub">DistilBERT &middot; BIO</div></div>'
            '<div class="aiq-arch-node highlight"><div class="aiq-arch-step">4</div><div class="aiq-arch-lbl">ASC Model</div><div class="aiq-arch-sub">DistilBERT &middot; 3-Class</div></div>'
            '<div class="aiq-arch-node"><div class="aiq-arch-step">5</div><div class="aiq-arch-lbl">Integration</div><div class="aiq-arch-sub">Spans + Polarity</div></div>'
            '<div class="aiq-arch-node"><div class="aiq-arch-step">6</div><div class="aiq-arch-lbl">AspectIQ UI</div><div class="aiq-arch-sub">Tables &amp; Charts</div></div>'
            '</div>'
            '<p class="aiq-muted-note">ATE extracts aspect spans; ASC classifies sentiment toward each extracted aspect.</p>'
        )

    with open_panel("white", "about_eval"):
        render_section_heading("Official Test-Set Evaluation", "chart")
        ate_col, asc_col, integrated_col = st.columns(3, gap="small")
        with ate_col:
            with open_panel("soft", "about_eval_ate"):
                render_eval_stat_card(
                    "ATE — Exact Span",
                    "800 official test sentences · BIO span match",
                    [
                        ("Precision", f"{ate_precision:.2f}%"),
                        ("Recall", f"{ate_recall:.2f}%"),
                        ("F1-score", f"{ate_f1:.2f}%"),
                    ],
                )
        with asc_col:
            with open_panel("soft", "about_eval_asc"):
                render_eval_stat_card(
                    "ASC — Gold Aspects",
                    "1,120 official test examples · 3 classes",
                    [
                        ("Accuracy", f"{asc_accuracy:.2f}%"),
                        ("Macro F1", f"{asc_macro_f1:.2f}%"),
                    ],
                )
        with integrated_col:
            with open_panel("soft", "about_eval_integrated"):
                render_eval_stat_card(
                    "Integrated Pipeline",
                    f"Conditional on {matched_aspects} of {predicted_aspects} matched spans",
                    [
                        ("Accuracy", f"{integrated_accuracy:.2f}%"),
                        ("Macro F1", f"{integrated_macro_f1:.2f}%"),
                    ],
                )

        chart_left, chart_right = st.columns(2, gap="medium")
        with chart_left:
            with open_panel("soft", "about_cls_chart"):
                figure = build_score_bar_figure(
                    categories=["Negative", "Neutral", "Positive"],
                    scores=[negative_f1, neutral_f1, positive_f1],
                    colors=["#B91C1C", "#475569", "#15803D"],
                    title="ASC F1-score by Class",
                    height=305,
                )
                st.plotly_chart(
                    figure, width="stretch", config=PLOTLY_CONFIG
                )
        with chart_right:
            with open_panel("soft", "about_cm_chart"):
                confusion_matrix = [
                    [155, 26, 15],
                    [23, 105, 68],
                    [13, 29, 686],
                ]
                figure = build_confusion_matrix_figure(
                    confusion_matrix,
                    labels=["Negative", "Neutral", "Positive"],
                    title="ASC Test Confusion Matrix",
                    height=305,
                )
                st.plotly_chart(
                    figure, width="stretch", config=PLOTLY_CONFIG
                )
                render_html(
                    '<p class="aiq-muted-note">Neutral sentiment is most frequently misclassified as positive.</p>'
                )

        comparison_col, explanation_col = st.columns([1.05, 1.2], gap="medium")
        with comparison_col:
            with open_panel("soft", "about_cmp_chart"):
                figure = build_score_bar_figure(
                    categories=["ATE (Span F1)", "ASC (Macro F1)"],
                    scores=[ate_f1, asc_macro_f1],
                    colors=["#0C56C9", "#4338CA"],
                    title="Model F1 Comparison",
                    height=265,
                )
                st.plotly_chart(
                    figure, width="stretch", config=PLOTLY_CONFIG
                )
                render_html(
                    '<p class="aiq-muted-note">ATE and ASC use different tasks and evaluation setups; this is descriptive, not a direct ranking.</p>'
                )
        with explanation_col:
            with open_panel("soft", "about_absa_intro"):
                render_html(
                    '<div class="aiq-eval-card-title" style="margin-bottom:0.35rem;">What is ABSA?</div>'
                    '<p style="color:#334155;font-size:0.84rem;line-height:1.48;margin:0 0 0.6rem 0;">'
                    'ABSA identifies individual aspects and classifies sentiment toward each one, rather than assigning a single label to a review.'
                    '</p>'
                    '<div class="aiq-review-box" style="margin-bottom:0.6rem;">'
                    'Example: &ldquo;The <span class="aiq-hl aiq-hl-positive">camera</span> is excellent, '
                    'but the <span class="aiq-hl aiq-hl-negative">battery life</span> is poor.&rdquo;'
                    '</div>'
                )
                example_df = pd.DataFrame(
                    {
                        "Aspect": ["Camera", "Battery life"],
                        "Sentiment": ["Positive", "Negative"],
                    }
                )
                st.dataframe(example_df, width="stretch", hide_index=True)

        render_html(
            '<p class="aiq-muted-note" style="margin-top:0.55rem;">'
            '<b>Known limitations:</b> Models are trained on English restaurant reviews. '
            'Conflict polarity is excluded from ASC; neutral sentiment is the weakest class. '
            'PDF support is for text-based files only; scanned PDFs are not OCR-supported.'
            '</p>'
        )
