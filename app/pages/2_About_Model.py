import streamlit as st
import pandas as pd
import plotly.express as px


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="AspectIQ | About the Model",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# ABOUT THE MODEL
# --------------------------------------------------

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
