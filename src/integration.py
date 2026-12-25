
def analyze_review(text):
    """
    Temporary interface for the AspectIQ ABSA pipeline.

    This function will later be replaced or connected
    to Member 4's actual integrated ATE + ASC pipeline.
    """

    if not text or not text.strip():
        return []

    # Temporary demonstration output
    return [
        {
            "aspect": "Camera quality",
            "sentiment": "positive",
            "score": 0.94
        },
        {
            "aspect": "Battery life",
            "sentiment": "negative",
            "score": 0.91
        }
    ]
