"""Dataset downloading, XML parsing, and data-quality checks for AspectIQ."""

from collections import Counter
import json
import logging
import os
import shutil
import xml.etree.ElementTree as ET

import pandas as pd

RAW_DIR = "dataset/raw"
PROCESSED_DIR = "dataset/processed"
SAMPLE_PATH = "dataset/sample_reviews.csv"

HF_REPO_ID = "alexcadillon/SemEval2014Task4"
HF_REVISION = "3517760e02062cfa4382950ed4a8da64ad10aaa1"
HF_FILES = {
    "train": "SemEval'14-ABSA-TrainData_v2 & AnnotationGuidelines/Restaurants_Train_v2.xml",
    "test": "ABSA_Gold_TestData/Restaurants_Test_Gold.xml",
}

TRAIN_XML = "dataset/raw/Restaurants_train.xml"
TEST_XML = "dataset/raw/Restaurants_test.xml"

MODEL_NAME = "distilbert/distilbert-base-uncased"
MAX_LENGTH = 256
ATE_LABEL2ID = {"O": 0, "B-ASP": 1, "I-ASP": 2}
ATE_ID2LABEL = {v: k for k, v in ATE_LABEL2ID.items()}
SENTIMENT2ID = {"negative": 0, "neutral": 1, "positive": 2}
VALIDATION_SIZE = 0.10
RANDOM_STATE = 42

logger = logging.getLogger(__name__)


def download_raw_data(raw_dir: str = RAW_DIR, force: bool = False) -> dict:
    """
    Ensure raw XML files exist in raw_dir.
    If missing (or force=True), download from HF Hub using hf_hub_download.
    Copy/move to raw_dir with stable names Restaurants_train.xml and Restaurants_test.xml.
    Returns dict: {"train": path, "test": path}
    Raises RuntimeError with clear message if download fails.
    """
    os.makedirs(raw_dir, exist_ok=True)
    paths: dict[str, str] = {}

    for split, filename in HF_FILES.items():
        dest_path = os.path.join(raw_dir, f"Restaurants_{split}.xml")
        paths[split] = dest_path

        if not force and os.path.exists(dest_path):
            logger.info("Using existing raw %s file: %s", split, dest_path)
            continue

        try:
            from huggingface_hub import hf_hub_download

            cached_path = hf_hub_download(
                repo_id=HF_REPO_ID,
                filename=filename,
                repo_type="dataset",
                revision=HF_REVISION,
            )
            shutil.copy(cached_path, dest_path)
            logger.info("Downloaded raw %s file to: %s", split, dest_path)
        except Exception as exc:
            raise RuntimeError(
                f"Failed to download '{split}' split ('{filename}') from "
                f"{HF_REPO_ID}@{HF_REVISION}: {exc}"
            ) from exc

    return paths


def parse_xml_dataset(file_path: str) -> pd.DataFrame:
    """
    Parse SemEval-2014 XML into a DataFrame with columns:
        - sentence_id : str
        - text        : str (review text)
        - aspects     : list of dicts, each {"term": str, "polarity": str, "start": int, "end": int}
    Sentences with no <aspectTerms> or empty <aspectTerms> get aspects = [].
    Raise FileNotFoundError if file_path does not exist.
    """
    if not os.path.exists(file_path):
        raise FileNotFoundError(f"XML file not found: {file_path}")

    tree = ET.parse(file_path)
    root = tree.getroot()

    rows: list[dict] = []
    for sentence in root.findall(".//sentence"):
        sentence_id = sentence.attrib.get("id", "")
        text_elem = sentence.find("text")
        text = text_elem.text if (text_elem is not None and text_elem.text is not None) else ""

        aspects: list[dict] = []
        aspect_terms_elem = sentence.find("aspectTerms")
        if aspect_terms_elem is not None:
            for aspect_elem in aspect_terms_elem.findall("aspectTerm"):
                aspects.append(
                    {
                        "term": aspect_elem.attrib["term"],
                        "polarity": aspect_elem.attrib["polarity"],
                        "start": int(aspect_elem.attrib["from"]),
                        "end": int(aspect_elem.attrib["to"]),
                    }
                )

        rows.append(
            {
                "sentence_id": sentence_id,
                "text": text,
                "aspects": aspects,
            }
        )

    return pd.DataFrame(rows, columns=["sentence_id", "text", "aspects"])


def load_raw_data(raw_dir: str = RAW_DIR) -> tuple:
    """
    Ensure raw files exist (via download_raw_data) and return (train_df, test_df).
    """
    paths = download_raw_data(raw_dir=raw_dir)
    train_df = parse_xml_dataset(paths["train"])
    test_df = parse_xml_dataset(paths["test"])
    return train_df, test_df


def check_data_quality(df: pd.DataFrame, name: str = "data") -> dict:
    """
    Return a dict with quality metrics:
        - total_sentences
        - total_aspects
        - missing_texts (count)
        - duplicate_sentence_ids (count)
        - sentences_without_aspects (count)
        - invalid_offsets (count): aspects where text[start:end] != term
        - polarity_counts: dict of polarity -> count
    Log a short summary at INFO level. Do not raise on issues — just report.
    """
    total_sentences = int(len(df))
    total_aspects = 0
    missing_texts = 0
    sentences_without_aspects = 0
    invalid_offsets = 0
    polarity_counter: Counter[str] = Counter()

    duplicate_sentence_ids = (
        int(df["sentence_id"].duplicated().sum()) if "sentence_id" in df.columns else 0
    )

    for _, row in df.iterrows():
        text = row["text"] if "text" in df.columns else None
        is_missing_text = pd.isna(text) or not str(text).strip()
        if is_missing_text:
            missing_texts += 1

        aspects = row["aspects"] if "aspects" in df.columns else []
        if not isinstance(aspects, list) or len(aspects) == 0:
            sentences_without_aspects += 1
            continue

        for asp in aspects:
            total_aspects += 1
            polarity_counter[str(asp.get("polarity", ""))] += 1

            term = asp.get("term", "")
            start = asp.get("start")
            end = asp.get("end")
            if (
                is_missing_text
                or not isinstance(start, int)
                or not isinstance(end, int)
                or start < 0
                or end > len(str(text))
                or start >= end
                or str(text)[start:end] != term
            ):
                invalid_offsets += 1

    metrics = {
        "total_sentences": total_sentences,
        "total_aspects": total_aspects,
        "missing_texts": missing_texts,
        "duplicate_sentence_ids": duplicate_sentence_ids,
        "sentences_without_aspects": sentences_without_aspects,
        "invalid_offsets": invalid_offsets,
        "polarity_counts": dict(polarity_counter),
    }

    logger.info(
        "[%s] sentences=%d aspects=%d missing_texts=%d dup_ids=%d "
        "no_aspects=%d invalid_offsets=%d polarities=%s",
        name,
        total_sentences,
        total_aspects,
        missing_texts,
        duplicate_sentence_ids,
        sentences_without_aspects,
        invalid_offsets,
        dict(polarity_counter),
    )
    return metrics


def prepare_ate(df: pd.DataFrame) -> pd.DataFrame:
    """
    Keep sentence-level rows for ATE.
    Returns DataFrame with columns: sentence_id, text, aspects.
    ALL aspects are kept (including conflict polarity) because ATE only cares
    about span extraction, not sentiment.
    """
    ate_df = df[["sentence_id", "text", "aspects"]].copy().reset_index(drop=True)
    ate_df["aspects"] = ate_df["aspects"].apply(lambda items: [dict(a) for a in items])
    return ate_df


def prepare_asc(df: pd.DataFrame) -> pd.DataFrame:
    """
    Expand sentence-level rows to aspect-level rows for ASC.
    Drop aspects with polarity == 'conflict' (not a valid sentiment class in the
    3-class negative/neutral/positive ASC schema).
    Returns DataFrame with columns:
        sentence_id, text, aspect, sentiment, start, end
    """
    rows: list[dict] = []
    for _, row in df.iterrows():
        for asp in row["aspects"]:
            # Conflict polarity is intentionally excluded from 3-class ASC.
            if asp["polarity"] == "conflict":
                continue
            rows.append(
                {
                    "sentence_id": row["sentence_id"],
                    "text": row["text"],
                    "aspect": asp["term"],
                    "sentiment": asp["polarity"],
                    "start": int(asp["start"]),
                    "end": int(asp["end"]),
                }
            )
    return pd.DataFrame(
        rows,
        columns=["sentence_id", "text", "aspect", "sentiment", "start", "end"],
    )


def split_sentences(
    df: pd.DataFrame,
    test_size: float = VALIDATION_SIZE,
    random_state: int = RANDOM_STATE,
) -> tuple:
    """
    Split sentence-level DataFrame into (train_df, val_df) using sklearn train_test_split.
    Deterministic (random_state=42).
    """
    from sklearn.model_selection import train_test_split

    train_df, val_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        shuffle=True,
    )
    return train_df.reset_index(drop=True), val_df.reset_index(drop=True)


def tokenize_and_align(
    row,
    tokenizer,
    label2id: dict = ATE_LABEL2ID,
    max_length: int = MAX_LENGTH,
) -> dict:
    """
    Tokenize a single ATE row (row has 'text' and 'aspects') and produce BIO labels aligned
    to subword tokens.

    Rules:
    - Use tokenizer(row['text'], truncation=True, max_length=max_length, return_offsets_mapping=True)
    - For each token:
        - if offset start == end (special token): label = -100
        - else: check if any aspect span overlaps this token:
            - if token start <= aspect['start'] < token end: label = 'B-ASP' (start of span)
            - elif token overlaps aspect but not at start: label = 'I-ASP' (continuation)
            - else: label = 'O'
        - break on first matching aspect
    - Convert label string to label2id
    - Return dict with keys: input_ids, attention_mask, labels
      (drop offset_mapping, drop token_type_ids if present — DistilBERT doesn't use it)
    """
    enc = tokenizer(
        row["text"],
        truncation=True,
        max_length=max_length,
        return_offsets_mapping=True,
    )
    offsets = enc.pop("offset_mapping")
    enc.pop("token_type_ids", None)

    aspects = row["aspects"]
    labels: list[int] = []
    for tok_start, tok_end in offsets:
        if tok_start == tok_end:
            labels.append(-100)
            continue

        label = "O"
        for asp in aspects:
            asp_start = asp["start"]
            asp_end = asp["end"]
            if tok_end > asp_start and tok_start < asp_end:
                if tok_start <= asp_start < tok_end:
                    label = "B-ASP"
                else:
                    label = "I-ASP"
                break

        labels.append(label2id[label])

    return {
        "input_ids": enc["input_ids"],
        "attention_mask": enc["attention_mask"],
        "labels": labels,
    }


def tokenize_ate_dataset(df: pd.DataFrame, tokenizer) -> list[dict]:
    """Apply tokenize_and_align to every row. Returns list of encoded dicts."""
    return [tokenize_and_align(row, tokenizer) for _, row in df.iterrows()]


def tokenize_asc(
    df: pd.DataFrame,
    tokenizer,
    max_length: int = MAX_LENGTH,
) -> list[dict]:
    """
    Tokenize ASC aspect-level rows as sentence pairs: review + aspect.
    Use: tokenizer(row['text'], row['aspect'], truncation='only_first', max_length=max_length, padding=False)
    Attach:
        - labels: SENTIMENT2ID[row['sentiment']]
        - sentence_id, review, aspect, sentiment, start, end (metadata for traceability)
    Returns list of dicts.
    """
    encoded: list[dict] = []
    for _, row in df.iterrows():
        enc = tokenizer(
            row["text"],
            row["aspect"],
            truncation="only_first",
            max_length=max_length,
            padding=False,
        )
        encoded.append(
            {
                "input_ids": enc["input_ids"],
                "attention_mask": enc["attention_mask"],
                "labels": SENTIMENT2ID[row["sentiment"]],
                "sentence_id": row["sentence_id"],
                "review": row["text"],
                "aspect": row["aspect"],
                "sentiment": row["sentiment"],
                "start": int(row["start"]),
                "end": int(row["end"]),
            }
        )
    return encoded


def save_processed(
    output_dir: str,
    ate_train,
    ate_val,
    ate_test,
    asc_train,
    asc_val,
    asc_test,
    ate_train_tok,
    ate_val_tok,
    ate_test_tok,
    asc_train_tok,
    asc_val_tok,
    asc_test_tok,
) -> dict:
    """
    Save CSVs and tokenized JSONs to output_dir (default 'dataset/processed').
    CSV: save ATE/ASC DataFrames. For ATE, aspects column must be JSON-stringified.
    JSON: save tokenized lists as JSON (list of dicts).
    Return dict mapping name -> file path.
    """
    os.makedirs(output_dir, exist_ok=True)
    paths: dict[str, str] = {}

    ate_dfs = {
        "ate_train": ate_train,
        "ate_val": ate_val,
        "ate_test": ate_test,
    }
    for name, df in ate_dfs.items():
        path = os.path.join(output_dir, f"{name}.csv")
        out_df = df.copy()
        out_df["aspects"] = out_df["aspects"].apply(
            lambda items: json.dumps(items, ensure_ascii=False)
        )
        out_df.to_csv(path, index=False)
        paths[f"{name}_csv"] = path

    asc_dfs = {
        "asc_train": asc_train,
        "asc_val": asc_val,
        "asc_test": asc_test,
    }
    for name, df in asc_dfs.items():
        path = os.path.join(output_dir, f"{name}.csv")
        df.to_csv(path, index=False)
        paths[f"{name}_csv"] = path

    tokenized = {
        "ate_train_tokenized": ate_train_tok,
        "ate_val_tokenized": ate_val_tok,
        "ate_test_tokenized": ate_test_tok,
        "asc_train_tokenized": asc_train_tok,
        "asc_val_tokenized": asc_val_tok,
        "asc_test_tokenized": asc_test_tok,
    }
    for name, items in tokenized.items():
        path = os.path.join(output_dir, f"{name}.json")
        with open(path, "w", encoding="utf-8") as f:
            json.dump(items, f, ensure_ascii=False)
        paths[f"{name}_json"] = path

    label_map_path = os.path.join(output_dir, "ate_label_map.json")
    with open(label_map_path, "w", encoding="utf-8") as f:
        json.dump(
            {
                "label2id": dict(ATE_LABEL2ID),
                "id2label": {str(k): v for k, v in ATE_ID2LABEL.items()},
                "model_name": MODEL_NAME,
                "max_length": MAX_LENGTH,
            },
            f,
            indent=2,
        )
    paths["ate_label_map_json"] = label_map_path

    return paths


def run_preprocessing_pipeline(
    raw_dir: str = RAW_DIR,
    output_dir: str = PROCESSED_DIR,
) -> dict:
    """
    Orchestrate the full pipeline:
      1. Load raw data (download_raw_data + parse_xml_dataset)
      2. check_data_quality on train and test
      3. Split train into (train, val) at sentence level
      4. prepare_ate on train/val/test
      5. prepare_asc on train/val/test
      6. Load tokenizer
      7. Tokenize all six (ate train/val/test, asc train/val/test)
      8. Save processed files
      9. Print summary:
         - ATE train/val/test sentence counts
         - ASC train/val/test example counts
         - ASC sentiment distribution per split
         - ATE label counts (O, B-ASP, I-ASP, -100) on train
         - Verification: B-ASP count in train tokenized == sum of len(aspects) in ate_train
      10. Return dict of all DataFrames / lists / file paths
    """
    from transformers import AutoTokenizer

    # 1. Load raw data
    train_raw, test_raw = load_raw_data(raw_dir=raw_dir)

    # 2. Data-quality checks
    train_quality = check_data_quality(train_raw, "train")
    test_quality = check_data_quality(test_raw, "test")

    # 3. Split train into train/val at sentence level (official test stays untouched)
    train_split, val_split = split_sentences(
        train_raw,
        test_size=VALIDATION_SIZE,
        random_state=RANDOM_STATE,
    )

    # 4. Prepare ATE DataFrames (keeps all aspects including conflict)
    ate_train = prepare_ate(train_split)
    ate_val = prepare_ate(val_split)
    ate_test = prepare_ate(test_raw)

    # 5. Prepare ASC DataFrames (drops conflict polarity)
    asc_train = prepare_asc(train_split)
    asc_val = prepare_asc(val_split)
    asc_test = prepare_asc(test_raw)

    # 6. Load fast tokenizer
    tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME, use_fast=True)

    # 7. Tokenize all six splits
    ate_train_tok = tokenize_ate_dataset(ate_train, tokenizer)
    ate_val_tok = tokenize_ate_dataset(ate_val, tokenizer)
    ate_test_tok = tokenize_ate_dataset(ate_test, tokenizer)

    asc_train_tok = tokenize_asc(asc_train, tokenizer)
    asc_val_tok = tokenize_asc(asc_val, tokenizer)
    asc_test_tok = tokenize_asc(asc_test, tokenizer)

    # 8. Save processed files
    paths = save_processed(
        output_dir,
        ate_train,
        ate_val,
        ate_test,
        asc_train,
        asc_val,
        asc_test,
        ate_train_tok,
        ate_val_tok,
        ate_test_tok,
        asc_train_tok,
        asc_val_tok,
        asc_test_tok,
    )

    # 9. Summary and verification
    ate_label_counts: Counter[int] = Counter()
    for item in ate_train_tok:
        ate_label_counts.update(item["labels"])

    b_asp_count = ate_label_counts[ATE_LABEL2ID["B-ASP"]]
    expected_aspect_count = int(ate_train["aspects"].apply(len).sum())
    b_asp_match = b_asp_count == expected_aspect_count

    print(
        f"ATE sentence counts: train={len(ate_train)}, val={len(ate_val)}, test={len(ate_test)}"
    )
    print(
        f"ASC example counts:  train={len(asc_train)}, val={len(asc_val)}, test={len(asc_test)}"
    )
    print("ASC sentiment distribution:")
    for split_name, split_df in (
        ("train", asc_train),
        ("val", asc_val),
        ("test", asc_test),
    ):
        dist = split_df["sentiment"].value_counts().to_dict()
        print(f"  {split_name}: {dist}")

    label_summary = {
        "O": ate_label_counts[ATE_LABEL2ID["O"]],
        "B-ASP": b_asp_count,
        "I-ASP": ate_label_counts[ATE_LABEL2ID["I-ASP"]],
        "-100": ate_label_counts[-100],
    }
    print(f"ATE train token label counts: {label_summary}")
    print(
        f"B-ASP verification: tokenized={b_asp_count} vs expected={expected_aspect_count} "
        f"-> {'PASS' if b_asp_match else 'MISMATCH'}"
    )
    if not b_asp_match:
        logger.warning(
            "B-ASP count mismatch in train: tokenized=%d vs expected=%d",
            b_asp_count,
            expected_aspect_count,
        )

    # 10. Return all artifacts
    return {
        "train_quality": train_quality,
        "test_quality": test_quality,
        "ate_train": ate_train,
        "ate_val": ate_val,
        "ate_test": ate_test,
        "asc_train": asc_train,
        "asc_val": asc_val,
        "asc_test": asc_test,
        "ate_train_tok": ate_train_tok,
        "ate_val_tok": ate_val_tok,
        "ate_test_tok": ate_test_tok,
        "asc_train_tok": asc_train_tok,
        "asc_val_tok": asc_val_tok,
        "asc_test_tok": asc_test_tok,
        "paths": paths,
    }


def create_sample_reviews(
    test_df: pd.DataFrame,
    output_path: str = SAMPLE_PATH,
    n: int = 30,
) -> str:
    """
    Create dataset/sample_reviews.csv with diverse test cases for Member 4's pipeline testing.
    Selection: pick up to n diverse rows from the official test set covering:
        - single-aspect reviews
        - multi-aspect reviews
        - reviews with no aspects
        - positive, negative, neutral polarities
        - conflict polarity (edge case)
    Deterministic: use a fixed random_state.
    Columns:
        - review_id : str (unique)
        - text      : str
        - aspects   : JSON string — list of {"term": str, "polarity": str, "start": int, "end": int}
        - num_aspects : int
        - has_aspects : bool
    Write to output_path (dataset/sample_reviews.csv). Create parent dirs if needed.
    Return output_path.
    """
    if n <= 0 or test_df.empty:
        parent = os.path.dirname(output_path)
        if parent:
            os.makedirs(parent, exist_ok=True)
        pd.DataFrame(
            columns=["review_id", "text", "aspects", "num_aspects", "has_aspects"]
        ).to_csv(output_path, index=False)
        return output_path

    def _has_polarity(aspects: list[dict], polarity: str) -> bool:
        return any(a.get("polarity") == polarity for a in aspects)

    shuffled = test_df.sample(frac=1.0, random_state=RANDOM_STATE).reset_index(drop=True)
    selected_indices: list[int] = []
    seen_ids: set[str] = set()

    def _pick(mask_fn, limit: int) -> None:
        picked = 0
        for idx, row in shuffled.iterrows():
            if len(selected_indices) >= n or picked >= limit:
                break
            rid = str(row["sentence_id"])
            if rid in seen_ids:
                continue
            if mask_fn(row["aspects"]):
                selected_indices.append(idx)
                seen_ids.add(rid)
                picked += 1

    # Prioritize diverse edge cases and polarity coverage first.
    _pick(lambda a: _has_polarity(a, "conflict"), 4)
    _pick(lambda a: len(a) == 0, 5)
    _pick(lambda a: _has_polarity(a, "negative"), 5)
    _pick(lambda a: _has_polarity(a, "neutral"), 5)
    _pick(lambda a: _has_polarity(a, "positive") and len(a) == 1, 5)
    _pick(lambda a: len(a) >= 2, 6)
    # Fill remaining slots if any category had fewer rows than its quota.
    _pick(lambda _: True, n)

    rows: list[dict] = []
    for idx in selected_indices[:n]:
        row = shuffled.iloc[idx]
        aspects = row["aspects"]
        rows.append(
            {
                "review_id": str(row["sentence_id"]),
                "text": row["text"],
                "aspects": json.dumps(aspects, ensure_ascii=False),
                "num_aspects": len(aspects),
                "has_aspects": len(aspects) > 0,
            }
        )

    out_df = pd.DataFrame(
        rows,
        columns=["review_id", "text", "aspects", "num_aspects", "has_aspects"],
    )
    parent = os.path.dirname(output_path)
    if parent:
        os.makedirs(parent, exist_ok=True)
    out_df.to_csv(output_path, index=False)
    logger.info("Created sample reviews dataset (%d rows): %s", len(out_df), output_path)
    return output_path


def verify_processed_outputs(output_dir: str = PROCESSED_DIR) -> dict:
    """
    Verify all Part 2 outputs exist and pass basic sanity checks:
    - All 12 expected files exist (6 CSVs + 6 JSONs + ate_label_map.json = 13)
    - ATE train tokenized B-ASP count == sum of len(aspects) in ate_train.csv
    - No invalid labels in any ATE JSON (labels must be in {-100, 0, 1, 2})
    - No invalid labels in any ASC JSON (labels must be in {0, 1, 2})
    - ASC train/val/test label values are only {0, 1, 2}
    - ate_label_map.json contains label2id, id2label, model_name, max_length
    Return dict of verification results. Print PASS/FAIL per check.
    Raise AssertionError if any check fails.
    """
    expected_files = [
        "ate_train.csv",
        "ate_val.csv",
        "ate_test.csv",
        "asc_train.csv",
        "asc_val.csv",
        "asc_test.csv",
        "ate_train_tokenized.json",
        "ate_val_tokenized.json",
        "ate_test_tokenized.json",
        "asc_train_tokenized.json",
        "asc_val_tokenized.json",
        "asc_test_tokenized.json",
        "ate_label_map.json",
    ]

    checks: dict[str, bool] = {}
    details: dict[str, object] = {}

    def _record(name: str, passed: bool, info: str = "") -> None:
        checks[name] = passed
        status = "PASS" if passed else "FAIL"
        suffix = f" ({info})" if info else ""
        print(f"[{status}] {name}{suffix}")

    # 1. All 13 expected files exist
    missing_files = [
        fname
        for fname in expected_files
        if not os.path.exists(os.path.join(output_dir, fname))
    ]
    details["missing_files"] = missing_files
    _record(
        "all_13_files_exist",
        len(missing_files) == 0,
        f"missing={missing_files}" if missing_files else f"{len(expected_files)}/13 found",
    )
    if missing_files:
        raise AssertionError(f"Missing processed files in {output_dir}: {missing_files}")

    # 2. ate_label_map.json schema & contents
    with open(os.path.join(output_dir, "ate_label_map.json"), "r", encoding="utf-8") as f:
        label_map = json.load(f)
    required_keys = {"label2id", "id2label", "model_name", "max_length"}
    missing_keys = sorted(required_keys - set(label_map.keys()))
    label_map_ok = (
        not missing_keys
        and label_map["label2id"] == ATE_LABEL2ID
        and {str(k): v for k, v in label_map["id2label"].items()}
        == {str(k): v for k, v in ATE_ID2LABEL.items()}
        and label_map["model_name"] == MODEL_NAME
        and label_map["max_length"] == MAX_LENGTH
    )
    details["ate_label_map"] = label_map
    _record(
        "ate_label_map_valid",
        label_map_ok,
        f"missing_keys={missing_keys}" if missing_keys else f"model={label_map['model_name']}, max_length={label_map['max_length']}",
    )

    # 3. ATE train B-ASP count == sum of len(aspects) in ate_train.csv
    ate_train_df = pd.read_csv(os.path.join(output_dir, "ate_train.csv"))
    expected_aspects = int(ate_train_df["aspects"].apply(lambda x: len(json.loads(x))).sum())
    with open(os.path.join(output_dir, "ate_train_tokenized.json"), "r", encoding="utf-8") as f:
        ate_train_tok = json.load(f)
    b_asp_count = sum(
        1 for item in ate_train_tok for lbl in item["labels"] if lbl == ATE_LABEL2ID["B-ASP"]
    )
    details["b_asp_count"] = b_asp_count
    details["expected_aspects"] = expected_aspects
    _record(
        "ate_train_b_asp_matches_aspects",
        b_asp_count == expected_aspects,
        f"tokenized={b_asp_count}, expected={expected_aspects}",
    )

    # 4. ATE JSON labels strictly in {-100, 0, 1, 2}
    valid_ate_labels = {-100, 0, 1, 2}
    bad_ate_labels: dict[str, list] = {}
    for split in ("train", "val", "test"):
        fname = f"ate_{split}_tokenized.json"
        with open(os.path.join(output_dir, fname), "r", encoding="utf-8") as f:
            items = json.load(f)
        invalid = sorted({lbl for item in items for lbl in item["labels"] if lbl not in valid_ate_labels})
        if invalid:
            bad_ate_labels[split] = invalid
    details["bad_ate_labels"] = bad_ate_labels
    _record(
        "ate_json_labels_valid",
        len(bad_ate_labels) == 0,
        f"bad={bad_ate_labels}" if bad_ate_labels else "all in {-100, 0, 1, 2}",
    )

    # 5. ASC JSON labels strictly in {0, 1, 2}
    valid_asc_labels = {0, 1, 2}
    bad_asc_labels: dict[str, list] = {}
    for split in ("train", "val", "test"):
        fname = f"asc_{split}_tokenized.json"
        with open(os.path.join(output_dir, fname), "r", encoding="utf-8") as f:
            items = json.load(f)
        invalid = sorted({item["labels"] for item in items if item["labels"] not in valid_asc_labels})
        if invalid:
            bad_asc_labels[split] = invalid
    details["bad_asc_labels"] = bad_asc_labels
    _record(
        "asc_json_labels_valid",
        len(bad_asc_labels) == 0,
        f"bad={bad_asc_labels}" if bad_asc_labels else "all in {0, 1, 2}",
    )

    # 6. ASC CSV sentiment values map strictly to {0, 1, 2} (no conflict/unknown)
    bad_asc_csv: dict[str, list] = {}
    for split in ("train", "val", "test"):
        fname = f"asc_{split}.csv"
        df = pd.read_csv(os.path.join(output_dir, fname))
        invalid = sorted(
            {
                str(s)
                for s in df["sentiment"].unique()
                if s not in SENTIMENT2ID or SENTIMENT2ID[s] not in valid_asc_labels
            }
        )
        if invalid:
            bad_asc_csv[split] = invalid
    details["bad_asc_csv_sentiments"] = bad_asc_csv
    _record(
        "asc_csv_labels_valid",
        len(bad_asc_csv) == 0,
        f"bad={bad_asc_csv}" if bad_asc_csv else "all map to {0, 1, 2}",
    )

    failed = [name for name, ok in checks.items() if not ok]
    if failed:
        raise AssertionError(f"Verification failed for check(s): {failed}")

    return {"checks": checks, "details": details}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    pipeline_out = run_preprocessing_pipeline()
    sample_path = create_sample_reviews(pipeline_out["ate_test"])
    print("\nVerification:")
    verify_processed_outputs()
    sample_df = pd.read_csv(sample_path)
    print(f"\nSample reviews ({len(sample_df)} rows) -> {sample_path}")
    print("First 3 sample rows:")
    for i in range(min(3, len(sample_df))):
        print(f"  {i + 1}. {sample_df.iloc[i].to_dict()}")
