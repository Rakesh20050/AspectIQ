
from src.absa_pipeline import analyze_review as run_pipeline


def analyze_review(text: str) -> list[dict]:
    """
    Dashboard-compatible function.
    Receives a review and returns aspect-wise sentiment predictions.
    """
    return run_pipeline(text)
