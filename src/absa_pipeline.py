
from src.aspect_extraction import extract_aspects
from models.sentiment_model.sentiment import predict_sentiment


def analyze_review(review: str) -> list[dict]:
    """
    Complete ABSA pipeline:
    1. Extract aspect terms using ATE.
    2. Predict sentiment for each aspect using ASC.
    3. Return aspect-wise predictions.
    """

    if not review or not review.strip():
        return []

    # Step 1: Extract aspects
    aspects = extract_aspects(review)

    results = []

    # Step 2: Predict sentiment for every extracted aspect
    for item in aspects:
        aspect = item["aspect"]
        start = item["start"]

        sentiment_result = predict_sentiment(
            review=review,
            aspect=aspect,
            start=start
        )

        # Step 3: Store the combined result
        results.append({
            "aspect": aspect,
            "sentiment": sentiment_result["sentiment"],
            "score": sentiment_result["score"],
            "aspect_score": item.get("score"),
            "start": item["start"],
            "end": item["end"]
        })

    return results
