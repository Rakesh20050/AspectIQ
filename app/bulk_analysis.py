"""Shared CSV/PDF bulk review analysis UI."""
from __future__ import annotations

from pathlib import Path

import pandas as pd
import streamlit as st

from app.pdf_utils import extract_pdf_text, split_reviews_from_text
from app.ui_theme import (
    ICONS,
    build_sentiment_by_aspect_figure,
    build_sentiment_donut_figure,
    init_session_state,
    open_panel,
    record_session_analysis,
    render_bulk_sentiment_overview,
    render_html,
    render_page_header,
    render_section_heading,
)
from src.integration import analyze_review


PLOTLY_CONFIG = {"displayModeBar": False, "responsive": True}


def _sentiment_counts(series: pd.Series) -> dict[str, int]:
    normalized = series.astype(str).str.strip().str.lower()
    return {
        "Positive": int((normalized == "positive").sum()),
        "Negative": int((normalized == "negative").sum()),
        "Neutral": int((normalized == "neutral").sum()),
    }


def _read_reviews(uploaded_file) -> tuple[pd.DataFrame, str]:
    extension = Path(uploaded_file.name).suffix.lower()
    if extension == ".csv":
        reviews_df = pd.read_csv(uploaded_file)
        if "review" not in reviews_df.columns:
            raise ValueError("CSV must contain a column named 'review'.")
        if reviews_df.empty:
            raise ValueError("The uploaded CSV contains no review rows.")
        return reviews_df, "CSV"

    if extension == ".pdf":
        pdf_text = extract_pdf_text(uploaded_file)
        reviews = split_reviews_from_text(pdf_text)
        if not reviews:
            raise ValueError(
                "No readable reviews were found. AspectIQ supports text-based PDFs "
                "only; scanned/image PDFs are not OCR-supported."
            )
        return pd.DataFrame({"review": reviews}), "PDF"

    raise ValueError("Unsupported file type. Upload a .csv or .pdf file.")


def _render_results(prefix: str) -> None:
    result_df = st.session_state.get("aiq_bulk_result_df")
    if result_df is None:
        return

    review_count = st.session_state.get("aiq_bulk_review_count", 0)
    if result_df.empty:
        with open_panel("white", f"{prefix}_bulk_no_aspects"):
            render_section_heading("Bulk Analysis Results", "check", "green")
            if review_count:
                st.info(
                    f"Analysis completed for {review_count:,} review(s), but no "
                    "aspects were identified."
                )
            else:
                st.warning("No non-empty reviews were available to analyze.")
        return

    counts = _sentiment_counts(result_df["Sentiment"])
    csv_data = result_df.to_csv(index=False).encode("utf-8")

    with open_panel("white", f"{prefix}_bulk_results"):
        header_col, download_col = st.columns([2.2, 1.0], gap="small")
        with header_col:
            render_section_heading(
                f"Bulk Analysis Results ({len(result_df):,} aspects from "
                f"{review_count:,} reviews)",
                "check",
                "green",
            )
        with download_col:
            st.download_button(
                label="Download Results",
                data=csv_data,
                file_name="aspectiq_bulk_results.csv",
                mime="text/csv",
                width="stretch",
                key=f"aiq_{prefix}_bulk_download_btn",
            )

        overview_col, charts_col = st.columns([1.08, 1.42], gap="medium")
        with overview_col:
            with open_panel("soft", f"{prefix}_bulk_overview"):
                render_bulk_sentiment_overview(counts)
            render_html('<div style="height:0.55rem;"></div>')
            with open_panel("soft", f"{prefix}_bulk_donut"):
                figure = build_sentiment_donut_figure(
                    counts,
                    title="Bulk Sentiment Breakdown",
                    height=225,
                )
                st.plotly_chart(
                    figure, width="stretch", config=PLOTLY_CONFIG
                )

        with charts_col:
            with open_panel("soft", f"{prefix}_bulk_aspect_chart"):
                figure = build_sentiment_by_aspect_figure(
                    result_df,
                    aspect_col="Aspect",
                    sentiment_col="Sentiment",
                    top_n=8,
                    height=385,
                    title="Sentiment by Aspect (Top Mentioned)",
                )
                st.plotly_chart(
                    figure, width="stretch", config=PLOTLY_CONFIG
                )

    with open_panel("white", f"{prefix}_bulk_table"):
        render_section_heading("Aspect-wise Analysis Results", "doc")
        table_config = {}
        if "Confidence" in result_df.columns:
            table_config["Confidence"] = st.column_config.NumberColumn(
                "Confidence", format="%.4f"
            )
        st.dataframe(
            result_df,
            width="stretch",
            hide_index=True,
            column_config=table_config,
        )


def render_bulk_analysis(
    *,
    prefix: str = "bulk",
    show_page_header: bool = True,
) -> None:
    """Render the shared CSV/PDF upload, analysis, and results workflow."""
    init_session_state()
    if show_page_header:
        render_page_header(
            title="Bulk Review Analysis",
            subtitle="Analyze multiple customer reviews at once",
            icon_key="database",
        )

    with open_panel("white", f"{prefix}_bulk_upload"):
        render_html(
            f'<div class="aiq-upload-banner">'
            f'{ICONS["upload"]}'
            f'<h4>Choose a review file</h4>'
            f'<p>Upload CSV reviews or a text-based PDF. Scanned PDFs are not OCR-supported.</p>'
            f'</div>'
        )

        csv_col, pdf_col = st.columns(2, gap="medium")
        with csv_col:
            with open_panel("soft", f"{prefix}_csv_upload"):
                render_section_heading("CSV upload", "doc")
                st.caption("CSV files must include a column named review.")
                csv_file = st.file_uploader(
                    "Choose a CSV file",
                    type=["csv"],
                    key=f"aiq_{prefix}_csv_uploader",
                )

        with pdf_col:
            with open_panel("soft", f"{prefix}_pdf_upload"):
                render_section_heading("PDF upload", "doc")
                st.caption(
                    "Text-based PDFs only. Scanned/image PDFs are not OCR-supported."
                )
                pdf_file = st.file_uploader(
                    "Choose a PDF file",
                    type=["pdf"],
                    key=f"aiq_{prefix}_pdf_uploader",
                )

        if csv_file is not None and pdf_file is not None:
            st.warning("Upload one file at a time. Remove one file to continue.")
            uploaded_file = None
        else:
            uploaded_file = csv_file if csv_file is not None else pdf_file

        if uploaded_file is None:
            render_html(
                '<div class="aiq-empty-state">'
                '<strong>Ready for batch analysis</strong>'
                '<p>Choose one CSV or text-based PDF above to preview reviews, '
                'analyze aspects, and export results.</p>'
                '</div>'
            )
        else:
            try:
                reviews_df, file_type = _read_reviews(uploaded_file)
            except (ValueError, pd.errors.EmptyDataError) as exc:
                st.error(str(exc))
                reviews_df = None
                file_type = ""
            except Exception as exc:
                st.error(f"Could not read the uploaded file: {exc}")
                reviews_df = None
                file_type = ""

            if reviews_df is not None:
                st.success(
                    f"{file_type} loaded successfully — "
                    f"{len(reviews_df):,} review row(s) ready."
                )
                if file_type == "PDF":
                    st.caption(
                        "PDF review boundaries are inferred from extracted text. "
                        "Check the preview before analysis."
                    )

                with st.expander(
                    f"Review preview (first {min(10, len(reviews_df))} rows)",
                    expanded=True,
                ):
                    st.dataframe(
                        reviews_df.head(10),
                        width="stretch",
                        hide_index=True,
                    )

                if st.button(
                    "Analyze All Reviews",
                    type="primary",
                    width="stretch",
                    key=f"aiq_{prefix}_bulk_analyze_btn",
                ):
                    result_rows = []
                    session_records = []
                    processed_reviews = 0
                    progress = st.progress(0)
                    status = st.empty()

                    try:
                        total_rows = len(reviews_df)
                        for row_index, row in reviews_df.iterrows():
                            raw_review = row["review"]
                            review_text = (
                                "" if pd.isna(raw_review) else str(raw_review).strip()
                            )
                            if review_text:
                                predictions = analyze_review(review_text)
                                session_records.append((review_text, predictions))
                                processed_reviews += 1

                                for prediction in predictions:
                                    result = {
                                        "Review": review_text,
                                        "Aspect": prediction["aspect"],
                                        "Sentiment": prediction["sentiment"],
                                    }
                                    confidence = prediction.get("score")
                                    if confidence is not None:
                                        result["Confidence"] = confidence
                                    result_rows.append(result)

                            progress.progress((row_index + 1) / total_rows)
                            status.write(
                                f"Processed {row_index + 1} of {total_rows} rows"
                            )

                        for review_text, predictions in session_records:
                            record_session_analysis(
                                "bulk", review_text, predictions
                            )

                        st.session_state["aiq_bulk_result_df"] = pd.DataFrame(
                            result_rows
                        )
                        st.session_state["aiq_bulk_review_count"] = processed_reviews
                    except Exception as exc:
                        progress.empty()
                        status.empty()
                        st.error(
                            "Bulk analysis failed. Check model availability and "
                            f"review data, then try again. Details: {exc}"
                        )
                    else:
                        progress.empty()
                        status.empty()
                        if processed_reviews == 0:
                            st.warning(
                                "No non-empty reviews were found in the uploaded file."
                            )
                        st.rerun()

    _render_results(prefix)
