"""
Feature engineering for highway vs service-road classification.

Three feature families:
1. Kinematic   — speed, acceleration, jerk, heading rate of change
2. Geometric   — snap distance, perpendicular offset, road curvature
3. Contextual  — OSM road type, lane count, speed limit, ramp proximity
"""

# TODO: Implement the following feature extractors:
#
# class KinematicFeatures:
#     """Extract motion-based features from GNSS time series."""
#
#     @staticmethod
#     def compute(df: pd.DataFrame) -> pd.DataFrame:
#         """
#         Add columns: speed_mps, acceleration, jerk,
#         heading_rate, speed_rolling_mean, speed_rolling_std
#         """
#         ...
#
# class GeometricFeatures:
#     """Extract road-geometry features from map-matching results."""
#
#     @staticmethod
#     def compute(df: pd.DataFrame) -> pd.DataFrame:
#         """
#         Add columns: snap_distance_m, perpendicular_offset,
#         road_curvature, segment_length
#         """
#         ...
#
# class ContextualFeatures:
#     """Extract OSM-derived contextual features."""
#
#     @staticmethod
#     def compute(df: pd.DataFrame) -> pd.DataFrame:
#         """
#         Add columns: highway_type_encoded, lane_count,
#         max_speed_kmh, is_oneway, ramp_distance_m
#         """
#         ...
#
# def build_feature_matrix(df: pd.DataFrame) -> pd.DataFrame:
#     """Run all feature extractors and return the combined feature matrix."""
#     ...
