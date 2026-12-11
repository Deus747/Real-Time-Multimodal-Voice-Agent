"""Real-Time Multimodal Voice Agent backend package."""

from backend.config import MODELS_DIR, REPO_ROOT, ensure_local_model_env

ensure_local_model_env()

__all__ = ["MODELS_DIR", "REPO_ROOT", "ensure_local_model_env"]
