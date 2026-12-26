"""Aspect Sentiment Classification inference (Member 3)."""
import json
import os
from functools import lru_cache
from pathlib import Path

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

DEFAULT_DIR = Path(__file__).resolve().parents[1] / "models" / "sentiment_model"


@lru_cache(maxsize=1)
def _load():
    """Load the trained model once, on the first prediction."""
    model_dir = Path(os.getenv("ASPECTIQ_ASC_MODEL", DEFAULT_DIR))
    if not (model_dir / "config.json").exists():
        raise FileNotFoundError(f"No trained sentiment model in {model_dir}")

    tokenizer = AutoTokenizer.from_pretrained(model_dir)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model = AutoModelForSequenceClassification.from_pretrained(model_dir).to(device)
    model.eval()  # turns dropout off

    max_length = 256
    config_file = model_dir / "training_config.json"
    if config_file.exists():
        max_length = json.loads(config_file.read_text())["max_length"]
    return tokenizer, model, device, max_length


def predict_sentiment(review: str, aspect: str) -> dict:
    """Return {"sentiment": str, "score": float} for one aspect of a review."""
    if not review or not review.strip():
        raise ValueError("review must be a non-empty string")
    if not aspect or not aspect.strip():
        raise ValueError("aspect must be a non-empty string")

    tokenizer, model, device, max_length = _load()
    inputs = tokenizer(review, aspect, truncation="only_first",
                       max_length=max_length, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = model(**inputs).logits.softmax(dim=-1)[0]

    best = int(probs.argmax())
    return {"sentiment": model.config.id2label[best], "score": float(probs[best])}


if __name__ == "__main__":
    text = "The food was excellent, but the service was terrible."
    for term in ("food", "service"):
        print(term, predict_sentiment(text, term))
    print("menu", predict_sentiment("The menu has ten pasta dishes.", "menu"))
