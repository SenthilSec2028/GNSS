"""
Dataset loading and preparation for model training.

Responsibilities:
- Load labelled GNSS traces from CSV / database
- Split into train / validation / test sets
- Handle class imbalance (SMOTE or class weights)
"""

# TODO: Implement the following:
#
# class GNSSDataset:
#     """Load and prepare GNSS trace data for training."""
#
#     def __init__(self, data_dir: str):
#         self.data_dir = data_dir
#
#     def load(self) -> pd.DataFrame:
#         """Load all labelled traces into a single DataFrame."""
#         ...
#
#     def split(self, test_size=0.2, val_size=0.1):
#         """Stratified train/val/test split."""
#         ...
#
#     def get_class_weights(self) -> dict:
#         """Compute class weights for imbalanced datasets."""
#         ...
