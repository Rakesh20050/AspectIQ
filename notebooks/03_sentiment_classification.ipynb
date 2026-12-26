"""Aspect Sentiment Classification inference (Member 3)."""
import os
import re
from functools import lru_cache

import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

HF_MODEL = "satish1231/ASPECTIQ_ASC"
HF_REVISION = "c2f96d19e0d4446de3490501f28eb7655a76f720"  # update after retraining
MAX_LENGTH = 384  # same as training


@lru_cache(maxsize=1)
def _load():
    """Load once, on the first prediction. Downloads from Hugging Face, then caches."""
    local = os.getenv("ASPECTIQ_ASC_MODEL")  # optional local folder
    source = local or HF_MODEL
    revision = None if local else HF_REVISION

    tokenizer = AutoTokenizer.from_pretrained(source, revision=revision)
    model = AutoModelForSequenceClassification.from_pretrained(source, revision=revision)
    device = "cuda" if torch.cuda.is_available() else "cpu"
    model.to(device)
    model.eval()
    return tokenizer, model, device


def predict_sentiment(review: str, aspect: str, start: int = None) -> dict:
    """Return {"sentiment": str, "score": float} for one aspect of a review.

    start is the aspect's character offset. Pass it when the term repeats.
    """
    if not review or not review.strip():
        raise ValueError("review must be a non-empty string")
    if not aspect or not aspect.strip():
        raise ValueError("aspect must be a non-empty string")
    if start is None or review[start:start + len(aspect)].lower() != aspect.lower():
        found = re.search(re.escape(aspect), review, re.IGNORECASE)
        if not found:
            raise ValueError("aspect must appear in the review")
        start = found.start()

    # Mark the aspect exactly as in training
    end = start + len(aspect)
    marked = review[:start] + "[unused0] " + review[start:end] + " [unused1]" + review[end:]

    tokenizer, model, device = _load()
    inputs = tokenizer(marked, aspect, truncation="only_first",
                       max_length=MAX_LENGTH, return_tensors="pt").to(device)
    with torch.no_grad():
        probs = model(**inputs).logits.softmax(dim=-1)[0]

    best = int(probs.argmax())
    return {"sentiment": model.config.id2label[best], "score": float(probs[best])}


if __name__ == "__main__":
    text = "The food was excellent, but the service was terrible."
    for term in ("food", "service"):
        print(term, predict_sentiment(text, term))
    print("menu", predict_sentiment("The menu has ten pasta dishes.", "menu"))
