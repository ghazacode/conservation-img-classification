from .base import BaseClassifier
from .timm_classifier import TimmClassifier

# CLI name -> classifier class. Add a new backend here to make it available everywhere.
MODEL_REGISTRY: dict[str, type[BaseClassifier]] = {
    TimmClassifier.name: TimmClassifier,
}

__all__ = ["BaseClassifier", "TimmClassifier", "MODEL_REGISTRY"]
