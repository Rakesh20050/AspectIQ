
import csv
import json
from pathlib import Path

from src.aspect_extraction import extract_aspects
from models.sentiment_model.sentiment import predict_sentiment


BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "dataset" / "experimental"
RESULTS_DIR = BASE_DIR / "evaluation" / "results"

ATE_FILE = DATA_DIR / "ate_test_official.csv"
ASC_FILE = DATA_DIR / "asc_test_official.csv"

RESULTS_DIR.mkdir(parents=True, exist_ok=True)

LABELS = ["negative", "neutral", "positive"]


def load_csv(path):
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


def get_spans(aspects):
    return {
        (int(a["start"]), int(a["end"]))
        for a in json.loads(aspects)
    }


def calculate_metrics(gold, predicted):
    tp = len(gold & predicted)
    fp = len(predicted - gold)
    fn = len(gold - predicted)

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    return {
        "TP": tp,
        "FP": fp,
        "FN": fn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


def classification_metrics(y_true, y_pred):
    total = len(y_true)
    correct = sum(a == p for a, p in zip(y_true, y_pred))

    per_class = {}
    f1_scores = []

    for label in LABELS:
        tp = sum(a == label and p == label for a, p in zip(y_true, y_pred))
        fp = sum(a != label and p == label for a, p in zip(y_true, y_pred))
        fn = sum(a == label and p != label for a, p in zip(y_true, y_pred))

        precision = tp / (tp + fp) if tp + fp else 0.0
        recall = tp / (tp + fn) if tp + fn else 0.0
        f1 = (
            2 * precision * recall / (precision + recall)
            if precision + recall else 0.0
        )

        per_class[label] = {
            "precision": precision,
            "recall": recall,
            "f1": f1,
        }
        f1_scores.append(f1)

    return {
        "accuracy": correct / total if total else 0.0,
        "macro_f1": sum(f1_scores) / len(LABELS),
        "per_class": per_class,
    }


def evaluate_ate(rows):
    gold_all = set()
    predicted_all = set()

    for row in rows:
        sid = row["sentence_id"]

        gold_all.update(
            (sid, start, end)
            for start, end in get_spans(row["aspects"])
        )

        predicted_all.update(
            (sid, item["start"], item["end"])
            for item in extract_aspects(row["text"])
        )

    return calculate_metrics(gold_all, predicted_all)


def evaluate_asc(rows):
    y_true = []
    y_pred = []

    for row in rows:
        result = predict_sentiment(
            review=row["text"],
            aspect=row["aspect"],
            start=int(row["start"]),
        )

        y_true.append(row["sentiment"].lower())
        y_pred.append(result["sentiment"].lower())

    return classification_metrics(y_true, y_pred)


def evaluate_end_to_end(ate_rows, asc_rows):
    gold_sentiments = {}

    for row in asc_rows:
        key = (
            row["sentence_id"],
            int(row["start"]),
            int(row["end"]),
        )
        gold_sentiments[key] = row["sentiment"].lower()

    y_true = []
    y_pred = []

    matched = 0
    predicted_count = 0

    for row in ate_rows:
        sid = row["sentence_id"]
        text = row["text"]

        for item in extract_aspects(text):
            predicted_count += 1

            key = (sid, item["start"], item["end"])

            if key not in gold_sentiments:
                continue

            result = predict_sentiment(
                review=text,
                aspect=item["aspect"],
                start=item["start"],
            )

            matched += 1
            y_true.append(gold_sentiments[key])
            y_pred.append(result["sentiment"].lower())

    metrics = classification_metrics(y_true, y_pred)

    return {
        "matched_aspects": matched,
        "predicted_aspects": predicted_count,
        **metrics,
    }


def main():
    print("Loading official test datasets...")

    ate_rows = load_csv(ATE_FILE)
    asc_rows = load_csv(ASC_FILE)

    print("ATE sentences:", len(ate_rows))
    print("ASC examples:", len(asc_rows))

    print("\nEvaluating ATE...")
    ate_metrics = evaluate_ate(ate_rows)

    print("\nEvaluating ASC using gold aspects...")
    asc_metrics = evaluate_asc(asc_rows)

    print("\nEvaluating end-to-end pipeline...")
    e2e_metrics = evaluate_end_to_end(ate_rows, asc_rows)

    results = {
        "ATE_exact_span": ate_metrics,
        "ASC_gold_aspect": asc_metrics,
        "End_to_end": e2e_metrics,
    }

    output_file = RESULTS_DIR / "integrated_evaluation.json"

    with open(output_file, "w", encoding="utf-8") as f:
        json.dump(results, f, indent=4)

    print("\n========== FINAL RESULTS ==========")

    print("\nATE:")
    print(json.dumps(ate_metrics, indent=4))

    print("\nASC:")
    print(json.dumps(asc_metrics, indent=4))

    print("\nEND-TO-END:")
    print(json.dumps(e2e_metrics, indent=4))

    print("\nSaved results to:", output_file)


if __name__ == "__main__":
    main()
