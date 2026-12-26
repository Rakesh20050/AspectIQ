
import streamlit as st
import pandas as pd
import plotly.express as px
import sys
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
    layout="wide"
)


# --------------------------------------------------
# SIDEBAR NAVIGATION
# --------------------------------------------------

st.sidebar.title("🧠 AspectIQ")
st.sidebar.caption("Aspect-Based Sentiment Analysis")
st.sidebar.divider()

page = st.sidebar.radio(
    "Navigation",
    [
        "Dashboard",
        "Review Analysis",
        "Bulk Review Analysis",
        "About the Model"
    ]
)

st.sidebar.divider()
st.sidebar.caption("AI-powered customer opinion analysis")


# --------------------------------------------------
# 1. DASHBOARD
# --------------------------------------------------

if page == "Dashboard":

    st.title("🧠 AspectIQ")
    st.subheader("Welcome to AspectIQ Dashboard")

    st.write(
        "Analyze customer opinions at an individual aspect level "
        "using Artificial Intelligence."
    )

    st.divider()

    st.header("Project Overview")

    col1, col2, col3 = st.columns(3)

    col1.metric("Analysis Type", "ABSA")
    col2.metric("Core Components", "ATE + ASC")
    col3.metric("Platform", "AI Dashboard")

    st.info(
        "AspectIQ identifies different aspects mentioned in a review "
        "and determines the sentiment expressed towards each aspect."
    )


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

                predictions = analyze_review(review)

                if not predictions:

                    st.warning("No aspects were identified.")

                else:

                    results = pd.DataFrame(predictions)

                    # Standardize column names
                    results.columns = [
                        str(col).lower().strip()
                        for col in results.columns
                    ]

                    # Check required columns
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

                        # Sentiment distribution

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

                        st.plotly_chart(
                            fig,
                            use_container_width=True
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
        "Upload customer reviews CSV",
        type=["csv"]
    )

    if uploaded_file is not None:

        try:

            df = pd.read_csv(uploaded_file)

            if "review" not in df.columns:

                st.error(
                    "CSV must contain a column named 'review'."
                )

            else:

                st.success("CSV uploaded successfully!")

                st.subheader("Dataset Preview")

                st.dataframe(
                    df.head(10),
                    use_container_width=True,
                    hide_index=True
                )

                st.write(f"Total reviews: **{len(df)}**")

                if st.button("Analyze All Reviews", type="primary"):
                    

                    bulk_results = []

                    progress = st.progress(0)

                    for index, row in df.iterrows():

                        review_text = str(row["review"])

                        if review_text.strip():

                            predictions = analyze_review(review_text)
                             
                        

                            for prediction in predictions:

                                bulk_results.append({
                                    "Review": review_text,
                                    "Aspect": prediction["aspect"],
                                    "Sentiment": prediction["sentiment"],
                                    "Confidence": prediction.get("score", None)
                                })

                        progress.progress(
                            (index + 1) / len(df)
                        )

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

    st.code("""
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
    """, language="text")

    st.caption(
        "AspectIQ follows a two-stage ABSA architecture "
        "with an integrated dashboard for result visualization."
    )

    st.divider()

    # MODEL EVALUATION

    st.header("Model Evaluation")

    st.info(
        "Actual model evaluation metrics such as Precision, "
        "Recall, F1-score and Accuracy will be displayed here "
        "after integration with the team's trained models."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AspectIQ | AI-powered Aspect-Based Sentiment Analysis"
)
