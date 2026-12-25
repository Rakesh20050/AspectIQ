# AspectIQ – Aspect-Based Sentiment Analysis

**AspectIQ** is an Aspect-Based Sentiment Analysis (ABSA) system that identifies individual aspects mentioned in a review and determines the sentiment expressed towards each aspect.

Instead of assigning a single sentiment to an entire review, AspectIQ provides aspect-wise sentiment predictions, allowing users to understand what customers appreciate or dislike about a product or service.

---

## 1. Problem Statement

Traditional sentiment analysis systems generally classify an entire review as positive, negative, or neutral. However, a single review can express different opinions about multiple aspects.

For example:

> "The camera quality is excellent, but the battery backup is poor."

A conventional sentiment analysis system may classify this review as mixed or neutral, failing to capture the individual opinions.

The actual sentiment is:

| Aspect | Sentiment |
|---|---|
| Camera quality | Positive |
| Battery backup | Negative |

Therefore, there is a need for a system that can identify individual aspects within a review and accurately determine the sentiment associated with each aspect.

AspectIQ addresses this problem through Aspect Term Extraction and Aspect Sentiment Classification.

## 2. Project Objectives

The primary objectives of AspectIQ are:

1. **Aspect Term Extraction (ATE):** Identify and extract aspect terms explicitly mentioned in customer reviews.
2. **Aspect Sentiment Classification (ASC):** Determine whether the sentiment associated with each extracted aspect is positive, negative, or neutral.
3. **Integrated ABSA Pipeline:** Combine aspect extraction and sentiment classification into a unified prediction pipeline.
4. **Model Training and Evaluation:** Fine-tune pretrained transformer models and evaluate their performance using appropriate machine learning metrics.
5. **Interactive Dashboard:** Develop a Streamlit application that accepts reviews and displays aspect-wise sentiment predictions.
6. **Analytical Insights:** Present sentiment distributions and aspect-level results to help users understand customer feedback.

## 3. Project Scope

AspectIQ focuses on two core ABSA tasks:

### 3.1 Aspect Term Extraction (ATE)

ATE identifies specific product or service aspects mentioned in a review.

Example:

**Input:**
"The food was delicious, but the service was slow."

**Extracted aspects:**
- food
- service

The task is treated as a token-level sequence labelling problem using BIO tagging.

| Tag | Meaning |
|---|---|
| B-ASP | Beginning of an aspect term |
| I-ASP | Inside an aspect term |
| O | Outside an aspect term |

### 3.2 Aspect Sentiment Classification (ASC)

ASC determines the sentiment expressed towards a particular aspect.

The model receives the review and an aspect as input and predicts the corresponding sentiment.

Example:

| Review | Aspect | Predicted Sentiment |
|---|---|---|
| The food was delicious, but service was slow. | food | Positive |
| The food was delicious, but service was slow. | service | Negative |

**Sentiment classes:**
- Positive
- Negative
- Neutral

Conflict-labelled examples from the original dataset will be handled according to the documented preprocessing policy. The current implementation targets three sentiment classes.

### 3.3 Integrated ABSA Pipeline

The two models are connected to form a complete pipeline:

1. The user submits a review.
2. The ATE model extracts aspect terms.
3. Each extracted aspect is passed to the ASC model along with the original review.
4. The ASC model predicts sentiment for each aspect.
5. The pipeline returns structured aspect-wise results.
6. The Streamlit dashboard displays the predictions.

**Example output:**

```json
{
  "review": "The camera quality is excellent, but battery backup is poor.",
  "results": [
    {
      "aspect": "camera quality",
      "sentiment": "positive"
    },
    {
      "aspect": "battery backup",
      "sentiment": "negative"
    }
  ]
}
```

---

## 4. Technology Stack

| Category | Technologies |
|---|---|
| Programming Language | Python |
| Development Environment | Visual Studio Code |
| Model Training | Google Colab |
| Deep Learning Framework | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Dataset Processing | Hugging Face Datasets, Pandas |
| NLP Preprocessing | Python, Tokenizers |
| Model Architecture | Pretrained Transformer Models |
| Machine Learning Evaluation | Scikit-learn |
| Application Framework | Streamlit |
| Data Visualization | Plotly / Streamlit Charts |
| Version Control | Git and GitHub |
| Model Storage | Hugging Face Hub |
| Data Format | XML, CSV, JSON |
| Project Configuration | JSON |

*The exact model checkpoints, tokenizer versions and library versions will be recorded after finalisation.*

---

## 5. Dataset

### SemEval 2014 – Task 4: Restaurant Reviews

AspectIQ is planned to use the original SemEval 2014 Task 4 Restaurant Reviews dataset.

The original XML annotations provide information required for both ATE and ASC.

**Important annotation fields:**

| Field | Description |
|---|---|
| text | Original review sentence |
| term | Annotated aspect term |
| polarity | Sentiment associated with the aspect |
| from | Starting character offset |
| to | Ending character offset |

### Dataset Usage

The original XML files will be obtained and processed programmatically using Python in Google Colab.

The preprocessing stage will:

1. Load the original XML files.
2. Extract review sentences and aspect annotations.
3. Preserve aspect-term character offsets.
4. Convert aspect annotations into BIO labels for ATE.
5. Prepare review-aspect-sentiment examples for ASC.
6. Handle unsupported or conflict sentiment labels according to the agreed preprocessing policy.
7. Prepare training, validation and testing data.

### Dataset Source

- Dataset: SemEval 2014 Task 4 – Restaurant Reviews
- Source: [SemEval 2014 Task 4](https://alt.qcri.org/semeval2014/task4/)
- Original format: XML
- Domain: Restaurant reviews

**Note:** The dataset source, applicable licence, redistribution restrictions and annotation structure must be verified before final dataset preparation. Raw restricted dataset files must not be uploaded to the public GitHub repository.

---

## 6. Machine Learning Lifecycle

AspectIQ follows the major stages of the machine learning lifecycle.

| Stage | Description |
|---|---|
| 1. Problem Definition | Define the ABSA problem and identify ATE and ASC tasks. |
| 2. Data Acquisition | Obtain the original SemEval 2014 Restaurant XML dataset. |
| 3. Data Understanding | Inspect annotations, sentiment distribution and aspect terms. |
| 4. Data Preprocessing | Clean data, tokenize text, align labels and prepare datasets. |
| 5. Model Development | Select and fine-tune pretrained transformer models. |
| 6. Model Validation | Evaluate models on validation data and improve configurations. |
| 7. Model Evaluation | Measure performance using task-specific evaluation metrics. |
| 8. Model Integration | Connect ATE and ASC into one ABSA pipeline. |
| 9. Application Development | Build the Streamlit dashboard. |
| 10. Testing
