import streamlit as st
import pandas as pd
import plotly.express as px
import sys
from pathlib import Path


# --------------------------------------------------
# IMPORT INTEGRATION FUNCTION
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parent.parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.append(str(PROJECT_ROOT))

from src.integration import analyze_review


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AspectIQ | Bulk Review Analysis",
    page_icon="📂",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# BULK REVIEW ANALYSIS
# --------------------------------------------------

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

        st.error(
            f"Bulk analysis failed: {e}"
        )

else:

    st.info(
        "Upload a CSV file to begin bulk review analysis."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "AspectIQ | AI-powered Aspect-Based Sentiment Analysis"
)
