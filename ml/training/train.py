"""
Model training orchestration.

Usage:
    python -m ml.training.train --data data/processed --output ml/models/

Trains multiple classifiers, selects the best, and exports to ONNX.
"""

import argparse
import logging

logger = logging.getLogger(__name__)

# TODO: Implement the training pipeline:
#
# def train(data_dir: str, output_dir: str, model_type: str = "xgboost"):
#     """
#     Full training pipeline:
#         1. Load dataset
#         2. Build feature matrix
#         3. Train classifier (Logistic Regression / RF / XGBoost / MLP)
#         4. Evaluate on validation set
#         5. Save best model (.joblib + .onnx)
#     """
#     ...
#
# def export_to_onnx(model, feature_names: list, output_path: str):
#     """Convert a scikit-learn / XGBoost model to ONNX format."""
#     ...


def main():
    parser = argparse.ArgumentParser(description="Train GNSS road classifier")
    parser.add_argument("--data", required=True, help="Path to processed data directory")
    parser.add_argument("--output", default="ml/models/", help="Path to save trained models")
    parser.add_argument(
        "--model-type",
        choices=["logistic", "random_forest", "xgboost", "lightgbm", "mlp"],
        default="xgboost",
        help="Classifier type to train",
    )
    parser.add_argument("--epochs", type=int, default=100, help="Training rounds (boosting)")
    args = parser.parse_args()

    logger.info(f"Training {args.model_type} model with data from {args.data}")
    # TODO: train(args.data, args.output, args.model_type)
    logger.warning("Training pipeline not yet implemented")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
