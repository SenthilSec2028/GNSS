"""
Classification service.

Loads a trained ML model and classifies matched GNSS points
as highway or service-road travel.
"""

# TODO: Implement the following:
#
# 1. FeatureExtractor
#    - Extract kinematic features (speed, acceleration, heading change)
#    - Extract geometric features (snap distance, road curvature)
#    - Extract contextual features (OSM road type, lane count)
#
# 2. Classifier
#    - Load ONNX model
#    - Run inference on extracted features
#    - Return classification + confidence per point


class ClassificationService:
    """Loads ML model and classifies GNSS trace points."""

    def __init__(self, model_path: str | None = None):
        self._model = None
        self._model_path = model_path
        # TODO: Load model on init

    async def classify(self, matched_points: list) -> list:
        """
        Classify each matched point as highway or service road.

        Args:
            matched_points: Points with map-matching results attached

        Returns:
            List of ClassifiedPoint objects
        """
        # TODO: Implement feature extraction + model inference
        raise NotImplementedError
