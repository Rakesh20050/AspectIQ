"""Inference module for Aspect Term Extraction (ATE) using DistilBERT."""

import logging
import os

try:
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:
    pass

DEFAULT_MODEL_ID = "rakesh5/aspectiq-ate-distilbert"
MAX_LENGTH = 256
LABEL2ID = {"O": 0, "B-ASP": 1, "I-ASP": 2}
ID2LABEL = {v: k for k, v in LABEL2ID.items()}

# Module-level cache (populated lazily on first load_ate_model() call)
_tokenizer = None
_model = None
_device = None
_loaded_model_id = None

logger = logging.getLogger(__name__)


def load_ate_model(model_id: str | None = None) -> tuple:
    """
    Load and cache the ATE tokenizer and model.
    Returns (tokenizer, model, id2label) where id2label = {0:'O', 1:'B-ASP', 2:'I-ASP'}.

    Resolution order for model_id:
      1. explicit argument
      2. environment variable ATE_MODEL_ID
      3. DEFAULT_MODEL_ID constant

    - Caches at module level. Same resolved model_id does not reload.
    - Reloads if model_id changes.
    - GPU if available, else CPU. Model in .eval() mode.
    - Supports both HF Hub repo ID and local folder path.
    - Raises RuntimeError with model_id in message on failure.
    - Logs once: "Loaded ATE model: <model_id> on <device>"
    """
    global _tokenizer, _model, _device, _loaded_model_id

    resolved_id = (
        model_id.strip()
        if model_id and model_id.strip()
        else (os.environ.get("ATE_MODEL_ID", "").strip() or DEFAULT_MODEL_ID)
    )

    if (
        _tokenizer is not None
        and _model is not None
        and _loaded_model_id == resolved_id
    ):
        return _tokenizer, _model, dict(ID2LABEL)

    import torch
    from transformers import AutoModelForTokenClassification, AutoTokenizer

    try:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        tokenizer = AutoTokenizer.from_pretrained(resolved_id, use_fast=True)
        model = AutoModelForTokenClassification.from_pretrained(
            resolved_id,
            num_labels=3,
            id2label=dict(ID2LABEL),
            label2id=dict(LABEL2ID),
        )
        model.to(device)
        model.eval()
    except Exception as exc:
        raise RuntimeError(
            f"Failed to load ATE model '{resolved_id}': {exc}"
        ) from exc

    _tokenizer = tokenizer
    _model = model
    _device = device
    _loaded_model_id = resolved_id

    logger.info("Loaded ATE model: %s on %s", resolved_id, device)
    return _tokenizer, _model, dict(ID2LABEL)


def _bio_to_spans(
    pred_ids: list[int],
    offsets: list[list[int]],
    max_probs: list[float],
) -> list[dict]:
    """Convert BIO tag IDs, character offsets, and token probabilities into raw spans."""
    spans: list[dict] = []
    current: dict | None = None

    b_id = LABEL2ID["B-ASP"]
    i_id = LABEL2ID["I-ASP"]

    for label_id, (start, end), prob in zip(pred_ids, offsets, max_probs):
        # Skip special/padding tokens where offset start == end
        if start == end:
            continue

        if label_id == b_id:
            if current is not None:
                spans.append(current)
            current = {"start": start, "end": end, "probs": [prob]}
        elif label_id == i_id:
            if current is not None:
                current["end"] = end
                current["probs"].append(prob)
            else:
                # Defensive: treat orphan I-ASP with no open span as starting a new span
                current = {"start": start, "end": end, "probs": [prob]}
        else:
            # O (0): close any open span
            if current is not None:
                spans.append(current)
                current = None

    if current is not None:
        spans.append(current)

    return spans


def extract_aspects(review: str, score_threshold: float | None = None) -> list[dict]:
    """
    Extract aspect spans from a single review.

    Returns a list of dicts, each with:
        {
            "aspect": str,          # review[start:end]
            "start": int,           # character offset in original review
            "end": int,             # character offset in original review
            "score": float | None,  # mean token max softmax probability (rounded to 4 decimals)
        }
    """
    # Step 1: Empty guard (do not load model for empty/whitespace-only reviews)
    if not review or not review.strip():
        return []

    # Step 2: Load cached tokenizer and model
    tokenizer, model, _ = load_ate_model()
    import torch

    # Step 3: Tokenize with character offset mapping
    enc = tokenizer(
        review,
        return_offsets_mapping=True,
        return_tensors="pt",
        truncation=True,
        max_length=MAX_LENGTH,
    )
    offsets = enc.pop("offset_mapping")[0].tolist()
    enc.pop("token_type_ids", None)

    # Step 4: Forward pass (inference only)
    model.eval()
    with torch.no_grad():
        inputs = {k: v.to(model.device) for k, v in enc.items()}
        logits = model(**inputs).logits[0]
    probs = torch.softmax(logits, dim=-1)
    pred_ids = logits.argmax(dim=-1).tolist()
    max_probs = probs.max(dim=-1).values.tolist()

    # Step 5: BIO-to-span conversion
    raw_spans = _bio_to_spans(pred_ids, offsets, max_probs)

    # Step 6 & 7: Whitespace trimming and score computation.
    # Score is the mean of per-token max softmax probabilities in the span,
    # rounded to 4 decimal places (None if a span somehow contains zero tokens).
    spans: list[dict] = []
    for s in raw_spans:
        raw = review[s["start"]:s["end"]]
        stripped = raw.strip()
        if not stripped:
            continue
        leading_ws = len(raw) - len(raw.lstrip())
        trailing_ws = len(raw) - len(raw.rstrip())
        start = s["start"] + leading_ws
        end = s["end"] - trailing_ws
        token_probs = s["probs"]
        score = round(sum(token_probs) / len(token_probs), 4) if token_probs else None
        spans.append(
            {
                "start": start,
                "end": end,
                "aspect": review[start:end],
                "score": score,
            }
        )

    # Step 8: Apply score threshold (drop spans with score < threshold)
    if score_threshold is not None:
        spans = [
            s
            for s in spans
            if s["score"] is not None and s["score"] >= score_threshold
        ]

    # Step 9: Overlap resolution.
    # Sort by start ascending; when prev["end"] > curr["start"], keep the span
    # with the higher score. If scores are equal, keep the longer span.
    spans.sort(key=lambda s: s["start"])
    resolved: list[dict] = []
    for curr in spans:
        if not resolved or resolved[-1]["end"] <= curr["start"]:
            resolved.append(curr)
            continue

        prev = resolved[-1]
        prev_score = prev["score"] if prev["score"] is not None else float("-inf")
        curr_score = curr["score"] if curr["score"] is not None else float("-inf")
        prev_len = prev["end"] - prev["start"]
        curr_len = curr["end"] - curr["start"]

        if curr_score > prev_score or (
            curr_score == prev_score and curr_len > prev_len
        ):
            resolved[-1] = curr

    # Step 10 & 11: Final sort by start ascending and offset alignment check
    resolved.sort(key=lambda s: s["start"])
    for s in resolved:
        assert review[s["start"]:s["end"]] == s["aspect"], f"Span mismatch: {s}"

    return resolved


def extract_aspects_batch(
    reviews: list[str], score_threshold: float | None = None
) -> list[list[dict]]:
    """Convenience wrapper over extract_aspects for multiple reviews."""
    return [extract_aspects(r, score_threshold=score_threshold) for r in reviews]


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s: %(message)s")
    sample_reviews = [
        "The camera quality is excellent, but the battery backup is poor.",
        "The display is bright, but the battery drains quickly.",
        "Great food but terrible service.",
        "",
        "   ",
    ]
    tokenizer, model, id2label = load_ate_model()
    print(f"Loaded model ID: {_loaded_model_id}")
    print(f"Loaded id2label: {id2label}")
    print(f"Device: {model.device}")
    print("=" * 60)
    for r in sample_reviews:
        print(f"Review: {r!r}")
        results = extract_aspects(r)
        print(f"  -> {len(results)} aspect(s): {results}")
        for s in results:
            assert r[s["start"]:s["end"]] == s["aspect"], f"Mismatch in {s}"
            assert s["start"] < s["end"], f"Invalid span {s}"
        starts = [s["start"] for s in results]
        assert starts == sorted(starts), "Spans not sorted by start"
        for i in range(len(results) - 1):
            assert results[i]["end"] <= results[i + 1]["start"], f"Overlap: {results[i]} vs {results[i + 1]}"
        print()
    print("Threshold test (0.9):")
    for r in sample_reviews:
        print(f"  {r!r} -> {extract_aspects(r, score_threshold=0.9)}")
    print("Batch test:")
    batch = extract_aspects_batch(sample_reviews)
    assert len(batch) == len(sample_reviews), "Batch size mismatch"
    print(f"  returned {len(batch)} result lists")
    print("All self-tests passed.")
