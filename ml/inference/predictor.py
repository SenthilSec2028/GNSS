"""
Predictor — runs inference on GNSS feature vectors.

This is the module imported by the FastAPI backend to classify
GNSS trace points at serving time.
"""

import logging
import numpy as np

logger = logging.getLogger(__name__)

# TODO: Implement the following:
#
# class GNSSPredictor:
#     """
#     High-level inference API for GNSS road classification.
#
#     Usage:
#         predictor = GNSSPredictor("ml/models/classifier.onnx")
#         results = predictor.predict(feature_matrix)
#     """
#
#     CLASSES = ["highway", "service_road"]
#
#     def __init__(self, model_path: str):
#         from ml.inference.model_loader import ModelLoader
#         self.model = ModelLoader.load(model_path)
#         self._is_onnx = model_path.endswith(".onnx")
#
#     def predict(self, features: np.ndarray) -> list[dict]:
#         """
#         Run classification on a feature matrix.
#
#         Args:
#             features: numpy array of shape (n_points, n_features)
#
#         Returns:
#             List of dicts: [{"class": "highway", "confidence": 0.92}, ...]
#         """
#         if self._is_onnx:
#             return self._predict_onnx(features)
#         else:
#             return self._predict_sklearn(features)
#
#     def _predict_onnx(self, features: np.ndarray) -> list[dict]:
#         """ONNX Runtime inference."""
#         ...
#
#     def _predict_sklearn(self, features: np.ndarray) -> list[dict]:
#         """scikit-learn / XGBoost inference."""
#         ...
