"""
Model loader — handles loading serialized models from disk.

Supports:
- .joblib (scikit-learn / XGBoost)
- .onnx  (ONNX Runtime — preferred for production)
"""

import logging
from pathlib import Path

logger = logging.getLogger(__name__)

# TODO: Implement the following:
#
# class ModelLoader:
#     """Load and cache ML models for inference."""
#
#     _cache: dict = {}
#
#     @classmethod
#     def load(cls, model_path: str):
#         """
#         Load a model from disk. Returns cached instance if already loaded.
#
#         Supported formats:
#             .joblib → joblib.load()
#             .onnx   → onnxruntime.InferenceSession()
#         """
#         if model_path in cls._cache:
#             return cls._cache[model_path]
#
#         path = Path(model_path)
#         if not path.exists():
#             raise FileNotFoundError(f"Model not found: {model_path}")
#
#         if path.suffix == ".joblib":
#             import joblib
#             model = joblib.load(path)
#         elif path.suffix == ".onnx":
#             import onnxruntime as ort
#             model = ort.InferenceSession(str(path))
#         else:
#             raise ValueError(f"Unsupported model format: {path.suffix}")
#
#         cls._cache[model_path] = model
#         logger.info(f"Loaded model from {model_path}")
#         return model
