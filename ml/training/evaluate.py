"""
Model evaluation — metrics, plots, and explainability.

Usage:
    python -m ml.training.evaluate --model ml/models/classifier.joblib

Generates:
- Classification report (precision, recall, F1)
- Confusion matrix
- SHAP feature importance plots
- ROC / PR curves
"""

import argparse
import logging

logger = logging.getLogger(__name__)

# TODO: Implement the following:
#
# def evaluate_model(model_path: str, test_data_path: str):
#     """
#     Load model and test data, compute metrics, generate plots.
#     """
#     ...
#
# def plot_confusion_matrix(y_true, y_pred, output_path: str):
#     ...
#
# def plot_shap_summary(model, X_test, output_path: str):
#     """Generate SHAP summary plot for feature importance."""
#     ...
#
# def plot_roc_pr_curves(y_true, y_scores, output_path: str):
#     ...


def main():
    parser = argparse.ArgumentParser(description="Evaluate trained classifier")
    parser.add_argument("--model", required=True, help="Path to .joblib model file")
    parser.add_argument("--test-data", default="data/processed/test.csv", help="Test dataset")
    parser.add_argument("--output-dir", default="ml/reports/", help="Directory for reports")
    args = parser.parse_args()

    logger.info(f"Evaluating model: {args.model}")
    # TODO: evaluate_model(args.model, args.test_data)
    logger.warning("Evaluation pipeline not yet implemented")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
