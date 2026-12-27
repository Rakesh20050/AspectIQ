"""
Public ASC inference module for AspectIQ.
Re-exports from models.sentiment_model.sentiment to satisfy the project layout.
"""
from models.sentiment_model.sentiment import (
    predict_sentiment,
)

# If the underlying module has a model-loading helper, re-export it too.
try:
    from models.sentiment_model.sentiment import load_asc_model
except ImportError:
    pass

__all__ = ["predict_sentiment"]
