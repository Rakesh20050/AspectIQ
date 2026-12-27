
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
import traceback
from pathlib import Path


# --------------------------------------------------
# IMPORT INTEGRATION FUNCTION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.append(str(PROJECT_ROOT))

from src.integration import analyze_review


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AspectIQ | ABSA Dashboard",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.markdown(
    """
    <div style="text-align:center; padding:15px 5px 20px 5px;">
        <div style="font-size:42px;">🧠</div>
        <h1 style="margin:0; color:#4F8BF9;">AspectIQ</h1>
        <p style="font-size:12px; color:gray;">
            Aspect-Based Sentiment Analysis
        </p>
        <p style="font-size:11px; color:gray;">
            AI-Powered Review Intelligence
        </p>
    </div>
    """,
    unsafe_allow_html=True
)

st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Review Analysis",
        "Bulk Review Analysis",
        "About the Model"
    ],
    key="aspectiq_main_nav_radio"
)

st.sidebar.divider()
st.sidebar.caption("AI-powered customer opinion analysis")


# --------------------------------------------------
# 1. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("Welcome to AspectIQ 👋")

    st.markdown(
        """
        ### Understand customer opinions, one aspect at a time.

        AspectIQ uses AI-powered Aspect-Based Sentiment Analysis
        to identify product aspects and understand customer sentiment.
        """
    )

    st.divider()

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    with col1:
        st.metric(
            label="Analysis Type",
            value="ABSA",
            help="Aspect-Based Sentiment Analysis"
        )

    with col2:
        st.metric(
            label="Core Components",
            value="ATE + ASC",
            help="Aspect Term Extraction and Aspect Sentiment Classification"
        )

    with col3:
        st.metric(
            label="Platform",
            value="Streamlit",
            help="Interactive AI-powered dashboard"
        )

    st.info(
        "AspectIQ identifies different aspects mentioned in a review "
        "and determines the sentiment expressed towards each aspect."
    )

    st.divider()

    st.subheader("What can you do with AspectIQ?")

    col1, col2 = st.columns(2)

    with col1:
        st.markdown("### 🔍 Individual Review Analysis")
        st.write(
            "Analyze a single customer review and identify "
            "the sentiment associated with each aspect."
        )

    with col2:
        st.markdown("### 📂 Bulk Review Analysis")
        st.write(
            "Upload a CSV file containing multiple reviews "
            "and analyze customer opinions in bulk."
        )

    st.divider()

    st.subheader("How AspectIQ Works")

    step1, step2, step3, step4 = st.columns(4)

    with step1:
        st.info("📝 **Input**\n\nCustomer review")

    with step2:
        st.info("🔍 **ATE**\n\nExtract aspects")

    with step3:
        st.info("🧠 **ASC**\n\nClassify sentiment")

    with step4:
        st.info("📊 **Output**\n\nAspect-wise results")


# --------------------------------------------------
# 2. INDIVIDUAL REVIEW ANALYSIS
# --------------------------------------------------

elif page == "Review Analysis":

    st.title("🔍 Review Analysis")

    st.write(
        "Enter a customer review to identify its aspects "
        "and understand the sentiment towards each aspect."
    )

    st.divider()

    review = st.text_area(
        "Enter customer review",
        placeholder=(
            "Example: The camera quality is excellent, "
            "but the battery life is disappointing."
        ),
        height=150
    )

    if st.button("Analyze Review", type="primary"):

        if not review.strip():

            st.warning("Please enter a review first.")

        else:

            try:

                with st.spinner("Analyzing your review..."):

                    predictions = analyze_review(review)

                if not predictions:

                    st.warning("No aspects were identified.")

                else:

                    results = pd.DataFrame(predictions)

                    results.columns = [
                        str(col).lower().strip()
                        for col in results.columns
                    ]

                    required_columns = {
                        "aspect",
                        "sentiment"
                    }

                    if not required_columns.issubset(results.columns):

                        st.error(
                            "Integration output must contain "
                            "'aspect' and 'sentiment' columns."
                        )

                    else:

                        st.success("Review analysis completed!")

                        st.subheader("📊 Aspect-wise Results")

                        st.dataframe(
                            results,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.subheader("Sentiment Distribution")

                        sentiment_count = (
                            results["sentiment"]
                            .value_counts()
                            .reset_index()
                        )

                        sentiment_count.columns = [
                            "Sentiment",
                            "Count"
                        ]

                        fig = px.pie(
                            sentiment_count,
                            names="Sentiment",
                            values="Count",
                            title="Sentiment Breakdown",
                            hole=0.4
                        )
                        fig.update_layout(
                            width=700,
                            height=600
                        )
                        st.plotly_chart(
                            fig,
                            use_container_width=False
                        )

            except Exception as e:

                st.error(
                    f"Error during review analysis: {e}"
                )


# --------------------------------------------------
# 3. BULK REVIEW ANALYSIS
# --------------------------------------------------

elif page == "Bulk Review Analysis":

    st.title("📂 Bulk Review Analysis")

    st.write(
        "Upload a CSV file containing customer reviews "
        "to perform aspect-wise sentiment analysis."
    )

    st.divider()

    uploaded_file = st.file_uploader(
        "Upload customer reviews CSV or PDF",
        type=["csv", "pdf"]
    )

    if uploaded_file is not None:

        try:

            ext = uploaded_file.name.lower().rsplit(".", 1)[-1]
            df = None

            if ext == "csv":
                df = pd.read_csv(uploaded_file)
            elif ext == "pdf":
                from app.pdf_utils import extract_pdf_text, split_reviews_from_text
                pdf_text = extract_pdf_text(uploaded_file)
                reviews = split_reviews_from_text(pdf_text)
                if not reviews:
                    st.warning("No readable reviews found in this PDF.")
                    st.stop()
                st.info(f"Detected {len(reviews)} reviews in PDF")
                df = pd.DataFrame({"review": reviews})
            else:
                st.error("Unsupported file type. Upload .csv or .pdf.")
                st.stop()

            if "review" not in df.columns:

                st.error(
                    "CSV must contain a column named 'review'."
                )

            elif df.empty:

                st.warning("The uploaded CSV is empty.")

            else:

                st.success("CSV uploaded successfully!")

                st.subheader("Dataset Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True,
                    hide_index=True
                )

                st.write(f"Total reviews: **{len(df)}**")

                if st.button(
                    "Analyze All Reviews",
                    type="primary"
                ):

                    bulk_results = []

                    progress = st.progress(0)

                    status = st.empty()

                    for index, row in df.iterrows():

                        review_text = str(row["review"])

                        if review_text.strip():

                            predictions = analyze_review(review_text)

                            for prediction in predictions:

                                bulk_results.append({
                                    "Review": review_text,
                                    "Aspect": prediction["aspect"],
                                    "Sentiment": prediction["sentiment"],
                                    "Confidence": prediction.get(
                                        "score",
                                        None
                                    )
                                })

                        progress.progress(
                            (index + 1) / len(df)
                        )

                        status.write(
                            f"Processed {index + 1} of {len(df)} reviews"
                        )

                    status.empty()
                    progress.empty()

                    if bulk_results:

                        result_df = pd.DataFrame(bulk_results)

                        st.success("Bulk analysis completed!")

                        st.subheader("Aspect-wise Analysis Results")

                        st.dataframe(
                            result_df,
                            use_container_width=True,
                            hide_index=True
                        )

                        st.subheader("Overall Sentiment Distribution")

                        sentiment_counts = (
                            result_df["Sentiment"]
                            .value_counts()
                            .reset_index()
                        )

                        sentiment_counts.columns = [
                            "Sentiment",
                            "Count"
                        ]

                        fig = px.pie(
                            sentiment_counts,
                            names="Sentiment",
                            values="Count",
                            title="Bulk Sentiment Breakdown",
                            hole=0.4
                        )

                        st.plotly_chart(
                            fig,
                            use_container_width=True
                        )

                        csv_data = result_df.to_csv(
                            index=False
                        ).encode("utf-8")

                        st.download_button(
                            label="Download Analysis Results",
                            data=csv_data,
                            file_name="aspectiq_bulk_results.csv",
                            mime="text/csv"
                        )

                    else:

                        st.warning(
                            "No aspect predictions were generated."
                        )

        except Exception as e:

            traceback.print_exc()
            st.error(
                f"Bulk analysis failed: {e}"
            )

    else:

        st.info(
            "Upload a CSV file to begin bulk review analysis."
        )


# --------------------------------------------------
# 4. ABOUT THE MODEL
# --------------------------------------------------

elif page == "About the Model":

    st.title("🧠 About AspectIQ")

    st.write(
        "AspectIQ is an Aspect-Based Sentiment Analysis system "
        "that identifies individual aspects in customer reviews "
        "and determines the sentiment associated with each aspect."
    )

    st.divider()

    # ABSA INTRODUCTION

    st.header("What is ABSA?")

    st.write(
        "Traditional sentiment analysis identifies the overall "
        "sentiment of a review. ABSA goes further by identifying "
        "different aspects and analyzing the sentiment towards each one."
    )

    st.subheader("Example")

    st.info(
        "Review: The camera is excellent, but the battery life is poor."
    )

    example = pd.DataFrame({
        "Aspect": [
            "Camera",
            "Battery life"
        ],
        "Sentiment": [
            "Positive",
            "Negative"
        ]
    })

    st.dataframe(
        example,
        use_container_width=True,
        hide_index=True
    )

    st.divider()

    # CORE COMPONENTS

    st.header("Core Components")

    col1, col2 = st.columns(2)

    with col1:

        st.subheader("1. Aspect Term Extraction (ATE)")

        st.write(
            "Identifies the product or service aspects mentioned "
            "in a customer review."
        )

    with col2:

        st.subheader("2. Aspect Sentiment Classification (ASC)")

        st.write(
            "Determines whether the sentiment associated with "
            "each extracted aspect is positive, negative or neutral."
        )

    st.divider()

    # SYSTEM ARCHITECTURE

    st.header("AspectIQ System Architecture")

    st.code(
        """
        CUSTOMER REVIEW
               |
               v
        INPUT PROCESSING
               |
               v
        ASPECT TERM EXTRACTION
              (ATE)
               |
               v
        ASPECT SENTIMENT
          CLASSIFICATION
              (ASC)
               |
               v
        RESULT INTEGRATION
               |
               v
        STREAMLIT DASHBOARD
               |
               v
        ASPECT-WISE SENTIMENT
             RESULTS
        """,
        language="text"
    )

    st.caption(
        "AspectIQ follows a two-stage ABSA architecture "
        "with an integrated dashboard for result visualization."
    )

    st.divider()

    # MODEL EVALUATION

    st.header("Model Evaluation")

    st.write(
        "Both model components were evaluated using their respective "
        "official test datasets from SemEval-2014 Restaurant Reviews."
    )

    # ATE EVALUATION

    st.subheader("ATE – Aspect Term Extraction")

    st.write(
        "Model: DistilBERT | Task: Exact aspect-span extraction"
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Precision", "81.91%")
    col2.metric("Recall", "87.04%")
    col3.metric("F1-score", "84.40%")

    st.caption(
        "Evaluated on 800 official test sentences using exact "
        "aspect-span matching."
    )

    st.divider()

    # ASC EVALUATION

    st.subheader("ASC – Aspect Sentiment Classification")

    st.write(
        "Task: Classifying aspect sentiment into positive, negative and neutral."
    )

    col1, col2 = st.columns(2)

    col1.metric("Accuracy", "84.46%")
    col2.metric("Macro F1-score", "76.91%")

    st.caption(
        "Evaluated on 1,120 official test examples using gold-standard aspects."
    )

    # ASC CLASS-WISE PERFORMANCE

    st.subheader("Class-wise Sentiment Performance")

    asc_df = pd.DataFrame({
        "Sentiment": ["Negative", "Neutral", "Positive"],
        "F1-score": [80.10, 58.99, 91.65]
    })

    fig = px.bar(
        asc_df,
        x="Sentiment",
        y="F1-score",
        text="F1-score",
        title="ASC – F1-score by Sentiment Class",
        labels={
            "F1-score": "F1-score (%)",
            "Sentiment": "Sentiment Class"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_range=[0, 100],
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.divider()

    # ASC CONFUSION MATRIX

    st.subheader("ASC – Confusion Matrix")

    confusion_matrix = [
        [155, 26, 15],
        [23, 105, 68],
        [13, 29, 686]
    ]

    labels = ["Negative", "Neutral", "Positive"]

    fig = px.imshow(
        confusion_matrix,
        x=labels,
        y=labels,
        text_auto=True,
        color_continuous_scale="Blues",
        labels={
            "x": "Predicted Label",
            "y": "True Label",
            "color": "Count"
        },
        title="ASC Test Confusion Matrix"
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "The matrix shows that neutral sentiment is most frequently "
        "misclassified as positive."
    )

    st.divider()

    # INTEGRATED PIPELINE EVALUATION

    st.subheader("Integrated ATE + ASC Performance")

    col1, col2 = st.columns(2)

    col1.metric("Sentiment Accuracy", "85.51%")
    col2.metric("Sentiment Macro F1", "78.15%")

    st.caption(
        "These end-to-end sentiment metrics are calculated on 973 "
        "predicted aspects that exactly matched gold-standard aspect spans. "
        "They are conditional sentiment metrics, not a complete joint ABSA score."
    )

    st.divider()

    # MODEL PERFORMANCE COMPARISON

    st.subheader("Model Performance Comparison")

    comparison_df = pd.DataFrame({
        "Model": ["ATE", "ASC"],
        "F1-score": [84.40, 76.91]
    })

    fig = px.bar(
        comparison_df,
        x="Model",
        y="F1-score",
        text="F1-score",
        title="Individual Model F1-score Comparison",
        labels={
            "F1-score": "F1-score (%)",
            "Model": "Model Component"
        }
    )

    fig.update_traces(
        texttemplate="%{text:.2f}%",
        textposition="outside"
    )

    fig.update_layout(
        yaxis_range=[0, 100],
        showlegend=False
    )

    st.plotly_chart(
        fig,
        use_container_width=True
    )

    st.caption(
        "ATE and ASC perform different tasks and use different "
        "evaluation setups. This chart is a descriptive comparison, "
        "not a direct ranking of model quality."
    )

    st.success(
        "Official test-set evaluation and integrated pipeline evaluation completed."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AspectIQ | AI-powered Aspect-Based Sentiment Analysis"
)
