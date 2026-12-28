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

**Example:**

Input:

"The food was delicious, but the service was slow."

Extracted aspects:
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

**Example:**

| Review | Aspect | Predicted Sentiment |
|---|---|---|
| The food was delicious, but service was slow. | food | Positive |
| The food was delicious, but service was slow. | service | Negative |

**Sentiment classes:**
- Positive
- Negative
- Neutral

Conflict-labelled examples are excluded from the three-class ASC dataset during preprocessing.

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
| Dataset Processing | Pandas, Python |
| NLP Preprocessing | Python, Tokenizers |
| Model Architecture | DistilBERT |
| Machine Learning Evaluation | Scikit-learn |
| Application Framework | Streamlit |
| Data Visualization | Plotly |
| Version Control | Git and GitHub |
| Model Storage | Hugging Face Hub |
| Data Format | XML, CSV, JSON |
| Project Configuration | JSON |

**Trained model checkpoints:**

- ATE: [rakesh5/aspectiq-ate-distilbert](https://huggingface.co/rakesh5/aspectiq-ate-distilbert)
- ASC: [satish1231/ASPECTIQ_ASC](https://huggingface.co/satish1231/ASPECTIQ_ASC)

---

## 5. Dataset

### SemEval 2014 – Task 4: Restaurant Reviews

AspectIQ uses the SemEval 2014 Task 4 Restaurant Reviews dataset for training and evaluating its Aspect Term Extraction (ATE) and Aspect Sentiment Classification (ASC) models.

The original XML annotations contain review sentences, aspect terms, sentiment polarities and character offsets.

### Dataset Preprocessing

The preprocessing pipeline converts the original annotations into two task-specific datasets:

1. **ATE dataset:** Review sentences with BIO sequence labels for identifying aspect terms.
2. **ASC dataset:** Review sentences paired with individual aspect terms and their corresponding sentiment labels.

The preprocessing pipeline performs the following operations:

- Extracts review sentences and aspect annotations.
- Preserves aspect-term character offsets.
- Generates BIO labels for ATE.
- Creates review–aspect–sentiment examples for ASC.
- Excludes conflict-labelled examples from the three-class ASC task.
- Creates training, validation and testing splits.
- Generates tokenized JSON files for model training.

### Processed Dataset

| Dataset | Training | Validation | Testing |
|---|---:|---:|---:|
| ATE | 2,736 | 305 | 800 |
| ASC | 3,248 | 354 | 1,120 |

The processed CSV and tokenized JSON files are stored under `dataset/processed/`.

### Dataset Source

- **Dataset:** SemEval 2014 Task 4 – Restaurant Reviews
- **Source:** [SemEval 2014 Task 4](https://alt.qcri.org/semeval2014/task4/)
- **Original format:** XML
- **Domain:** Restaurant reviews

Raw dataset files are not included in the public repository. Refer to the dataset source and applicable usage restrictions before obtaining or redistributing the original data.

---

## 6. Machine Learning Lifecycle

AspectIQ follows the machine learning lifecycle through the following stages:

| Stage | Description | Status |
|---|---|---|
| 1. Problem Definition | Defined aspect-level sentiment analysis using ATE and ASC. | Completed |
| 2. Data Acquisition | Prepared the SemEval 2014 Restaurant Reviews dataset for model development. | Completed |
| 3. Data Understanding | Analysed aspect annotations, sentiment labels and data distribution. | Completed |
| 4. Data Preprocessing | Generated task-specific datasets, BIO labels and tokenized inputs. | Completed |
| 5. Model Development | Fine-tuned DistilBERT-based ATE and ASC models. | Completed |
| 6. Model Validation | Used validation data to assess model performance during development. | Completed |
| 7. Model Evaluation | Evaluated both models using task-specific metrics and analysed classification errors. | Completed |
| 8. Model Integration | Integrated ATE and ASC into a unified ABSA pipeline. | Completed |
| 9. Application Development | Developed the Streamlit dashboard for individual and bulk review analysis. | Completed |
| 10. Testing | Tested model inference, integrated predictions and dashboard functionality. | Completed |

---

## 7. Model Architecture and Implementation

AspectIQ uses two independently trained DistilBERT-based models that work together to perform Aspect-Based Sentiment Analysis.

### 7.1 Aspect Term Extraction (ATE)

- **Architecture:** DistilBERT for token classification.
- **Base Model:** `distilbert/distilbert-base-uncased`
- **Task:** Token-level aspect extraction using BIO tagging.
- **Maximum Sequence Length:** 256 tokens.
- **Output:** Aspect terms, character offsets and extraction confidence scores.

**Trained Model:**

[rakesh5/aspectiq-ate-distilbert](https://huggingface.co/rakesh5/aspectiq-ate-distilbert)

### 7.2 Aspect Sentiment Classification (ASC)

- **Architecture:** DistilBERT for sequence classification.
- **Base Model:** `distilbert/distilbert-base-uncased`
- **Task:** Three-class aspect sentiment classification.
- **Maximum Sequence Length:** 384 tokens.
- **Input:** Original review and the corresponding aspect term.
- **Aspect Marking:** `[unused0]` and `[unused1]` markers identify the target aspect.
- **Output:** Positive, negative or neutral sentiment with a confidence score.

**Trained Model:**

[satish1231/ASPECTIQ_ASC](https://huggingface.co/satish1231/ASPECTIQ_ASC)

### 7.3 Integrated Architecture

The complete system follows this workflow:

```text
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
              EXTRACTED ASPECTS
                     |
                     v
        ASPECT SENTIMENT CLASSIFICATION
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
```

---

## 8. Model Evaluation

The two model components are evaluated independently using their respective test datasets.

### 8.1 ATE Performance

| Metric | Score |
|---|---:|
| Precision | 81.91% |
| Recall | 87.04% |
| F1-score | 84.40% |

Evaluation was performed on 800 test sentences using exact aspect-span matching.

### 8.2 ASC Performance

| Metric | Score |
|---|---:|
| Accuracy | 84.46% |
| Macro F1-score | 76.91% |

Evaluation was performed on 1,120 test examples using gold-standard aspect terms.

**Class-wise F1-score:**

| Sentiment | F1-score |
|---|---:|
| Negative | 80.10% |
| Neutral | 58.99% |
| Positive | 91.65% |

### 8.3 Integrated Pipeline Evaluation

| Metric | Score |
|---|---:|
| Sentiment Accuracy | 85.51% |
| Sentiment Macro F1-score | 78.15% |

These integrated sentiment metrics are calculated on 973 predicted aspects that exactly matched gold-standard aspect spans. They represent conditional sentiment performance and are not a complete joint ABSA score.

ATE and ASC metrics use different evaluation setups and should not be interpreted as a direct ranking of the two models.

---

## 9. Dashboard Features

AspectIQ provides an interactive Streamlit dashboard with four main sections.

### 9.1 Dashboard

- Introduction to AspectIQ.
- Overview of the ABSA system.
- Explanation of the ATE and ASC components.

### 9.2 Review Analysis

- Accepts an individual customer review.
- Extracts aspect terms automatically.
- Predicts sentiment for each extracted aspect.
- Displays aspect-wise sentiment and confidence scores.
- Presents sentiment distribution visually.

### 9.3 Bulk Review Analysis

- Supports CSV file uploads containing multiple reviews.
- Supports text-based PDF uploads with heuristic review splitting; scanned PDFs are not OCR-supported.
- Processes multiple reviews through the integrated pipeline.
- Displays aspect-level predictions.
- Provides sentiment distribution and downloadable results.

### 9.4 About the Model

- Explains the system architecture.
- Presents ATE and ASC evaluation metrics.
- Displays class-wise performance and the ASC confusion matrix.
- Shows integrated pipeline evaluation results.

---

## 10. Project Structure
```text
AspectIQ/
│
├── .gitignore
├── .streamlit/
│   └── config.toml
│
├── app/
│   ├── .gitignore
│   ├── __init__.py
│   ├── app.py
│   ├── about_model.py
│   ├── bulk_analysis.py
│   ├── pdf_utils.py
│   ├── ui_theme.py
│   └── pages/
│
├── assets/
├── contracts/
│
├── dataset/
│   ├── processed/
│   │   ├── ate_train.csv
│   │   ├── ate_validation.csv
│   │   ├── ate_test.csv
│   │   ├── ate_train_tokenized.json
│   │   ├── ate_validation_tokenized.json
│   │   ├── ate_test_tokenized.json
│   │   ├── ate_label_map.json
│   │   ├── asc_train.csv
│   │   ├── asc_validation.csv
│   │   ├── asc_test.csv
│   │   ├── asc_train_tokenized.json
│   │   ├── asc_validation_tokenized.json
│   │   └── asc_test_tokenized.json
│   │
│   ├── raw/
│   ├── README.md
│   └── sample_reviews.csv
│
├── evaluation/
│   └── results/
│       └── integrated_evaluation.json
│
├── models/
│   ├── aspect_model/
│   └── sentiment_model/
│       └── sentiment.py
│
├── notebooks/
│   ├── 03_sentiment_classification.ipynb
│   └── 04_evaluation.ipynb
│
├── src/
│   ├── preprocessing.py
│   ├── aspect_extraction.py
│   ├── absa_pipeline.py
│   └── integration.py
│
├── evaluation_integrated.py
├── requirements.txt
├── README.md
└── LICENSE

## 11. Installation and Execution

### Prerequisites

- Python 3.10 or later.
- Git.
- Internet connection for downloading the pretrained model checkpoints.

### Step 1: Clone the repository

```bash
git clone https://github.com/Rakesh20050/AspectIQ.git
cd AspectIQ
```

### Step 2: Create a virtual environment

```bash
python -m venv .venv
```

Activate the environment:

**Windows:**

```bash
.venv\Scripts\activate
```

**Linux/macOS:**

```bash
source .venv/bin/activate
```

### Step 3: Install dependencies

```bash
pip install -r requirements.txt
```

### Step 4: Run the Streamlit application

```bash
streamlit run app/app.py
```

The application will open in your default browser.

---

## 12. Future Enhancements

Potential improvements for AspectIQ include:

- Improving neutral sentiment classification.
- Exploring additional transformer architectures.
- Extending the system to more review domains.
- Adding aspect-wise sentiment trend analysis.
- Improving aspect extraction for implicit and context-dependent opinions.
- Deploying the application as a publicly accessible web service.

---

## 13. Team Contributions

AspectIQ was developed collaboratively, with different team members contributing to the major components:

| Responsibility | Contribution |
|---|---|
| Dataset and Preprocessing | Dataset preparation, annotation processing and tokenization. |
| Aspect Term Extraction | ATE model development and inference implementation. |
| Aspect Sentiment Classification | ASC model training, evaluation and inference. |
| Pipeline Integration | Connecting ATE and ASC into a unified ABSA pipeline. |
| Dashboard and Evaluation | Streamlit dashboard development, integrated evaluation and result presentation. |

---

## 14. Conclusion

AspectIQ demonstrates how Aspect-Based Sentiment Analysis can provide more detailed insights into customer opinions than conventional document-level sentiment classification.

By combining Aspect Term Extraction and Aspect Sentiment Classification, the system identifies individual aspects in customer reviews and determines the sentiment associated with each aspect.

The integrated pipeline and interactive dashboard provide a practical approach to analysing customer feedback at the aspect level.