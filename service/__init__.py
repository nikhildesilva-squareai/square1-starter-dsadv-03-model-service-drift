"""Model-as-a-Service with a Drift Monitor — Square 1 AI starter."""
from .model import train_model, load_model
from .drift import psi, detect_drift

__all__ = ["train_model", "load_model", "psi", "detect_drift"]
