# AspectIQ Dataset Documentation

## 1. Dataset Name
**SemEval-2014 Task 4 — Aspect-Based Sentiment Analysis (Restaurants domain)**

## 2. Dataset Source URL / Hugging Face Repository ID
- **Hugging Face mirror repository:** `alexcadillon/SemEval2014Task4`
- **Pinned revision:** `3517760e02062cfa4382950ed4a8da64ad10aaa1`
- **Files used from the repository:**
  - Train: `SemEval'14-ABSA-TrainData_v2 & AnnotationGuidelines/Restaurants_Train_v2.xml`
  - Test: `ABSA_Gold_TestData/Restaurants_Test_Gold.xml`
- **Original release:** [SemEval-2014 Task 4 (Aspect Based Sentiment Analysis)](https://alt.qcri.org/semeval2014/task4/) by Maria Pontiki, Dimitris Galanis, John Pavlopoulos, Harris Papageorgiou, Ion Androutsopoulos, and Suresh Manandhar (2014).

## 3. Licence and Usage Restrictions
- **Original SemEval-2014 Task 4 dataset:** Released for academic/research use with attribution to the original task organizers and authors. Confirm redistribution permissions before committing raw or derived dataset files to a public repository.
- **Hugging Face mirror (`alexcadillon/SemEval2014Task4`):** Mirror terms/license are **not explicitly verified** here beyond public hosting on Hugging Face Hub. Treat as research-use only unless verified otherwise, and do not publish raw XML files in public Git repositories without confirming licensing compliance.

## 4. Annotation Format for ATE
The raw SemEval-2014 XML stores one review per `<sentence>` element containing `<text>` and an optional `<aspectTerms>` block of `<aspectTerm>` elements:

```xml
<sentence id="3121">
  <text>But the staff was so horrible to us.</text>
  <aspectTerms>
    <aspectTerm term="staff" polarity="negative" from="8" to="13"/>
  </aspectTerms>
</sentence>
```

- `from` and `to` are 0-based character offsets into `<text>` (half-open interval `[from, to)`).
- Sentences without `<aspectTerms>` or with an empty `<aspectTerms>` block receive `aspects = []`.
- Offset integrity check (`text[from:to] == term`): **0 invalid offsets** across both train (3,693 aspects) and test (1,134 aspects).
- Overlapping aspect spans check: **0 overlapping spans** across train, val, and test splits.

## 5. Annotation Format for ASC
ASC examples are derived by expanding each `<aspectTerm>` annotation into an individual `(review, aspect, polarity)` training example:

- Input pair: `(text, aspect)`
- Target: `polarity` (`positive`, `negative`, `neutral`)
- Original character offsets (`start`, `end`) and `sentence_id` are retained for traceability.
- **Conflict handling:** `conflict` polarity annotations are **dropped for ASC** (not part of the 3-class sentiment schema), while **all** aspects—including `conflict`—are **kept for ATE**, since span extraction does not depend on sentiment.

## 6. Sentiment and Tag Label Mapping
- **ASC (`SENTIMENT2ID`):**
  ```json
  {"negative": 0, "neutral": 1, "positive": 2}
  ```
- **ATE (`ATE_LABEL2ID`):**
  ```json
  {"O": 0, "B-ASP": 1, "I-ASP": 2}
  ```
  Saved alongside tokenizer metadata (`id2label`, `model_name`, `max_length`) in `dataset/processed/ate_label_map.json`.

## 7. Number of Training, Validation, and Testing Samples
The official training XML (3,041 sentences) is split **90% / 10% at the sentence level** (`random_state=42`, `shuffle=True`). The official gold test XML (800 sentences) is **never** used for validation and remains strictly held out as the test set.

| Task | Unit | Train | Validation | Test |
|---|---|---:|---:|---:|
| **ATE** | Sentences | 2,736 | 305 | 800 |
| **ASC** | Aspect-sentiment examples | 3,248 | 354 | 1,120 |

*(Combined ATE train+val = 3,041 sentences, 3,693 aspects; 1,020 train+val sentences and 194 test sentences have no annotated aspects. Combined ASC train+val = 3,602 examples after dropping 91 conflict aspects; test = 1,120 after dropping 14 conflict aspects.)*

## 8. Class Distribution (Positive, Negative, Neutral, Conflict)

| Subset | Positive | Negative | Neutral | Conflict | Total |
|---|---:|---:|---:|---:|---:|
| **Raw Train+Val (all aspects, ATE)** | 2,164 | 805 | 633 | 91 | 3,693 |
| **Train+Val (ASC, conflict dropped)** | 2,164 (60.1%) | 805 (22.3%) | 633 (17.6%) | — | 3,602 |
| **Train Split (ASC, conflict dropped)** | 1,959 (60.3%) | 722 (22.2%) | 567 (17.5%) | — | 3,248 |
| **Val Split (ASC, conflict dropped)** | 205 (57.9%) | 83 (23.4%) | 66 (18.6%) | — | 354 |
| **Raw Test (all aspects, ATE)** | 728 | 196 | 196 | 14 | 1,134 |
| **Test Split (ASC, conflict dropped)** | 728 (65.0%) | 196 (17.5%) | 196 (17.5%) | — | 1,120 |

*Split-level conflict counts (kept in ATE, dropped in ASC):* `train=76`, `val=15`, `test=14`.

**Evaluation implication:** Because `positive` accounts for ~60.3% of ASC training examples and ~65.0% of ASC test examples (with `neutral` and `negative` each around ~17.5% on test), raw accuracy can mask poor minority-class performance. Models should be evaluated primarily with **macro-F1** and **per-class F1** alongside confusion matrices.

## 9. Data Preprocessing Steps
All steps are implemented in [preprocessing.py](file:///c:/sic/AspectIQ/src/preprocessing.py):

1. **Download & cache:** Fetch train/test XMLs from Hugging Face Hub at the pinned revision and save to `dataset/raw/Restaurants_train.xml` and `dataset/raw/Restaurants_test.xml`.
2. **Parse XML:** Parse sentences and aspect terms using `xml.etree.ElementTree`.
3. **Quality validation:** Check missing texts (0), duplicate sentence IDs (0), sentences without aspects (1,020 train+val, 194 test), and character offset alignment `text[start:end] == term` (0 invalid offsets).
4. **Split:** 90/10 sentence-level split (`train_test_split`, `shuffle=True`, `random_state=42`). No sentence appears in both train and val.
5. **Task formatting:**
   - **ATE:** Keep all sentences and all aspects (including `conflict`) for BIO sequence tagging.
   - **ASC:** Expand to aspect-level rows and drop `conflict` polarity.
6. **Tokenization:** Fast DistilBERT tokenizer (`distilbert/distilbert-base-uncased`, `use_fast=True`, `max_length=256`).
   - **ATE:** Subword alignment via character offset mapping; special tokens (`start == end`) receive label `-100`. Verified on train: token counts `O=40,430`, `B-ASP=3,324`, `I-ASP=2,570`, `-100=5,472` (`B-ASP` count `3,324` matches exact aspect count `3,324`).
   - **ASC:** Sentence-pair input `[CLS] review [SEP] aspect [SEP]` via `tokenizer(review, aspect, truncation="only_first", max_length=256, padding=False)`.
7. **Serialization:** Export 6 CSVs (with JSON-stringified `aspects` for ATE), 6 tokenized JSONs (including `ate_test_tokenized.json`), and `ate_label_map.json` to `dataset/processed/`.

## 10. Known Dataset Limitations
- **Single domain (Restaurants):** Trained models may not generalize directly to other domains (e.g., laptops, phones, electronics) without domain adaptation or additional fine-tuning.
- **Subword offset alignment heuristic:** Character-level aspect boundaries are aligned to WordPiece tokens using `tok_start <= aspect.start < tok_end` for `B-ASP` and overlap for `I-ASP`. Punctuation-attached tokens or unusual Unicode characters can occasionally affect exact span boundaries.
- **Conflict polarity dropped for ASC:** 91 train+val examples (`76` train, `15` val) and 14 test examples are excluded from ASC training/evaluation, so mixed-sentiment aspects cannot be predicted as `conflict`.
- **Class imbalance:** `positive` dominates (~60.3% ASC train, ~65.0% ASC test). Always report macro-F1 and per-class metrics rather than accuracy alone.
- **Truncation limit (`max_length=256`):** Longer reviews would be truncated beyond 256 tokens. On this dataset, **0** sequences are truncated — observed max lengths are:
  - ATE: `train=88`, `val=60`, `test=76` tokens
  - ASC: `train=92`, `val=64`, `test=79` tokens
- **Overlapping aspect annotations:** Checked directly across all processed splits — **0 overlapping aspect spans** exist in train, val, or test.
- **Language:** English-only reviews.
- **Sample test set (`dataset/sample_reviews.csv`):** Drawn deterministically from the official test split; useful for Member 4's integration/edge-case testing, **not** for model training or hyperparameter tuning.
