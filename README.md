# AspectIQ | Aspect-Based Sentiment Analysis

![AI](https://img.shields.io/badge/Artificial_Intelligence-NLP-blue?style=for-the-badge)
![Model](https://img.shields.io/badge/Model-DistilBERT-orange?style=for-the-badge)
![Framework](https://img.shields.io/badge/Framework-PyTorch-red?style=for-the-badge)
![Dashboard](https://img.shields.io/badge/Dashboard-Streamlit-FF4B4B?style=for-the-badge)

### Turning Customer Reviews into Meaningful Aspect-Level Insights

AspectIQ is an AI-powered Aspect-Based Sentiment Analysis (ABSA) system that extracts individual aspects from customer reviews and determines the sentiment associated with each aspect.

Instead of assigning one sentiment to an entire review, AspectIQ understands what customers like or dislike about specific features.

---

## ✦ 01. Project Overview

Traditional sentiment analysis identifies whether an entire review is positive, negative, or neutral. However, a single review can contain multiple opinions about different features.

**AspectIQ solves this problem by combining two NLP tasks:**

- **Aspect Term Extraction (ATE):** Identifies specific aspects mentioned in a review.
- **Aspect Sentiment Classification (ASC):** Predicts the sentiment associated with each extracted aspect.

### See the Difference

**Input Review**

> "The camera quality is excellent, but the battery backup is poor."

**AspectIQ Analysis**

| Extracted Aspect | Predicted Sentiment |
|:---|:---|
| Camera quality | 🟢 Positive |
| Battery backup | 🔴 Negative |

This provides a more detailed understanding of customer opinions than conventional sentiment classification.

---

## ✦ 02. Problem Statement

A customer review may express satisfaction with one feature while expressing dissatisfaction with another.

Traditional review-level sentiment classification cannot adequately capture these differences.

AspectIQ aims to identify individual aspects within a review and classify the sentiment associated with each aspect independently.

### Project Objectives

- Extract meaningful aspect terms from customer reviews.
- Identify sentiment at the individual aspect level.
- Classify sentiments into positive, negative, and neutral categories.
- Integrate aspect extraction and sentiment classification.
- Provide an interactive interface for analysing customer feedback.

---

## ✦ 03. System Architecture

AspectIQ follows a two-stage transformer-based architecture.

### End-to-End Workflow

```mermaid
flowchart TD
    A["Customer Review"] --> B["Text Preprocessing"]
    B --> C["Aspect Term Extraction"]
    C --> D["Extracted Aspect Terms"]
    D --> E["Review-Aspect Pair Generation"]
    E --> F["Aspect Sentiment Classification"]
    F --> G["Sentiment Prediction"]
    G --> H["Integrated ABSA Results"]
    H --> I["Interactive Dashboard"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style C fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style F fill:#ffedd5,stroke:#ea5800,color:#7c2d12
    style I fill:#dcfce7,stroke:#16a34a,color:#14532d
```

### Two-Stage Model Pipeline

```mermaid
flowchart LR
    A["Input Review"] --> B["DistilBERT ATE"]
    B --> C["BIO Tagging"]
    C --> D["Aspect Extraction"]
    D --> E["Review + Aspect Pair"]
    E --> F["DistilBERT ASC"]
    F --> G["Positive"]
    F --> H["Negative"]
    F --> I["Neutral"]

    style B fill:#ede9fe,stroke:#7c3aed,color:#4c1d95
    style F fill:#ffedd5,stroke:#ea5800,color:#7c2d12
```

---

## ✦ 04. Core Components

### 4.1 Aspect Term Extraction (ATE)

ATE identifies specific features or attributes mentioned in customer reviews.

| Configuration | Details |
|:---|:---|
| Base Model | DistilBERT |
| Architecture | Token Classification |
| Pretrained Model | `distilbert/distilbert-base-uncased` |
| Labelling Scheme | BIO Tagging |

**BIO Labels**

| Label | Meaning |
|:---|:---|
| `B-ASP` | Beginning of an aspect term |
| `I-ASP` | Inside an aspect term |
| `O` | Outside an aspect term |

The model predicts token-level labels to identify aspect boundaries and extract the corresponding terms.

### 4.2 Aspect Sentiment Classification (ASC)

ASC determines the sentiment expressed towards an individual aspect.

| Configuration | Details |
|:---|:---|
| Base Model | DistilBERT |
| Architecture | Sequence Classification |
| Pretrained Model | `distilbert/distilbert-base-uncased` |
| Input | Review-aspect text pairs |
| Output | Three sentiment classes |

**Sentiment Categories**

- 🟢 Positive
- 🔴 Negative
- 🟡 Neutral

Unlike ordinary review-level classification, ASC considers the context of a review in relation to a particular aspect.

### 4.3 Integrated ABSA Pipeline

The two trained models work together:

1. Receive a customer review.
2. Extract aspect terms using ATE.
3. Generate review-aspect pairs.
4. Predict sentiment using ASC.
5. Combine the results into structured aspect-level output.

---

## ✦ 05. Dataset and Preprocessing

### Dataset Used

**SemEval 2014 Task 4 — Restaurant Reviews Dataset**

The project focuses on the restaurant domain and uses annotated customer reviews containing aspect terms and sentiment polarities.

### Preprocessing Pipeline

```mermaid
flowchart TD
    A["Raw Restaurant Review Dataset"] --> B["XML Parsing"]
    B --> C["Annotation Extraction"]
    C --> D["Data Quality Validation"]
    D --> E["ATE Dataset Preparation"]
    D --> F["ASC Dataset Preparation"]
    E --> G["BIO Token Alignment"]
    F --> H["Sentiment Encoding"]
    G --> I["DistilBERT Tokenization"]
    H --> I
    I --> J["Train / Validation / Test Splits"]
    J --> K["Processed CSV and JSON Files"]

    style A fill:#dbeafe,stroke:#2563eb,color:#1e3a8a
    style D fill:#fef3c7,stroke:#d97706,color:#78350f
    style K fill:#dcfce7,stroke:#16a34a,color:#14532d
```

### Dataset Statistics

| Dataset | Training | Validation | Testing |
|:---|---:|---:|---:|
| ATE | 2,736 | 305 | 800 |
| ASC | 3,248 | 354 | 1,120 |

**ASC Sentiment Encoding**

| Sentiment | Label |
|:---|---:|
| Negative | 0 |
| Neutral | 1 |
| Positive | 2 |

**Note:** Conflict-labelled examples were excluded from ASC because the implemented classifier supports three sentiment classes.

---

## ✦ 06. Technology Stack

| Category | Technologies |
|:---|:---|
| Programming Language | Python |
| Deep Learning | PyTorch |
| NLP Framework | Hugging Face Transformers |
| Pretrained Architecture | DistilBERT |
| Data Processing | Pandas, NumPy |
| Tokenization | Hugging Face Tokenizer |
| Development | Google Colab, Jupyter Notebook |
| Dashboard | Streamlit |
| Version Control | Git, GitHub |

---

## ✦ 07. Model Training and Evaluation

Both models were fine-tuned using the prepared restaurant review dataset.

### ATE Performance

Evaluation uses exact aspect-span matching on the test dataset.

| Metric | Score |
|:---|---:|
| Precision | **81.91%** |
| Recall | **87.04%** |
| F1-Score | **84.40%** |

### ASC Performance

Evaluation uses gold-standard review-aspect pairs.

| Metric | Score |
|:---|---:|
| Accuracy | **84.46%** |
| Macro F1-Score | **76.91%** |

### Sentiment-wise F1 Scores

| Sentiment | F1-Score |
|:---|---:|
| Negative | 80.10% |
| Neutral | 58.99% |
| Positive | 91.65% |

### Integrated Pipeline Performance

| Metric | Score |
|:---|---:|
| Accuracy | **85.51%** |
| Macro F1-Score | **78.15%** |

The integrated evaluation was calculated on 973 exact-match predicted aspects. This is a conditional sentiment evaluation on successfully matched aspects, not a joint end-to-end ABSA score.

---

## ✦ 08. Dashboard Features

AspectIQ provides an interactive interface for analysing customer reviews.

**Key Features**

### 8.1 Dashboard

- Introduction to AspectIQ.
- Overview of the ABSA system.
- Explanation of the ATE and ASC components.
- Accepts customer review input.
- Extracts aspect terms automatically.
- Predicts sentiment for each aspect.
- Displays structured aspect-wise results.
- Presents positive, negative, and neutral sentiment results interactively.

### 8.2 Review Analysis

- Accepts an individual customer review.
- Extracts aspect terms automatically.
- Predicts sentiment for each extracted aspect.
- Displays aspect-wise sentiment and confidence scores.
- Presents sentiment distribution visually.

### 8.3 Bulk Review Analysis

- Supports CSV file uploads containing multiple reviews.
- Supports text-based PDF uploads with heuristic review splitting; scanned PDFs are not OCR-supported.
- Processes multiple reviews through the integrated pipeline.
- Displays aspect-level predictions.
- Provides sentiment distribution and downloadable results.

### 8.4 About the Model

- Explains the system architecture.
- Presents ATE and ASC evaluation metrics.
- Displays class-wise performance and the ASC confusion matrix.
- Shows integrated pipeline evaluation results.

---

## ✦ 09. Project Structure

```text
AspectIQ/
│
├── .streamlit/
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
├── dataset/
├── evaluation/
├── models/
│
├── notebooks/
│   ├── 01_preprocessing.ipynb
│   ├── 02_aspect_extraction.ipynb
│   ├── 03_sentiment_classification.ipynb
│   └── 04_evaluation.ipynb
│
├── src/
├── evaluation_integrated.py
├── requirements.txt
├── LICENSE
└── README.md
```

---

## ✦ 10. Installation and Execution

### Step 1 — Clone the Repository

```bash
git clone https://github.com/Rakesh20050/AspectIQ.git
cd AspectIQ
```

### Step 2 — Create a Virtual Environment

```bash
python -m venv venv
```

Activate it:

**Windows**

```bash
venv\Scripts\activate
```

**Linux / macOS**

```bash
source venv/bin/activate
```

### Step 3 — Install Dependencies

```bash
pip install -r requirements.txt
```

### Step 4 — Launch the Dashboard

```bash
streamlit run app/main.py
```

Use the actual Streamlit entry-point path in the repository if it differs from `app/main.py`.

---

## ✦ 11. Future Enhancements

- Expansion to additional domains such as electronics, healthcare and travel.
- Improved handling of neutral and conflicting sentiments.
- Multilingual aspect-based sentiment analysis.
- Real-time customer feedback analysis.
- Advanced sentiment visualizations and trend tracking.
- Deployment as a scalable web application.

---

## ✦ 12. Conclusion

AspectIQ demonstrates the application of transformer-based Natural Language Processing to fine-grained sentiment analysis.

By combining Aspect Term Extraction and Aspect Sentiment Classification, the system moves beyond general review sentiment and identifies opinions associated with individual features.

It provides a structured approach to understanding customer feedback and extracting more meaningful insights from natural language reviews.

---

### AspectIQ

**Beyond Sentiment. Understanding Every Aspect.**
