"""
Geospatial utility functions.

Reusable helpers for coordinate transforms, distance calculations,
and geometric operations used across services.
"""

import math

# Earth radius in meters (WGS-84 mean)
EARTH_RADIUS_M = 6_371_008.8


def haversine_distance(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Calculate the great-circle distance between two points (in meters).

    Args:
        lat1, lon1: First point (decimal degrees)
        lat2, lon2: Second point (decimal degrees)

    Returns:
        Distance in meters
    """
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlat = lat2 - lat1
    dlon = lon2 - lon1
    a = math.sin(dlat / 2) ** 2 + math.cos(lat1) * math.cos(lat2) * math.sin(dlon / 2) ** 2
    return 2 * EARTH_RADIUS_M * math.asin(math.sqrt(a))


def compute_bearing(lat1: float, lon1: float, lat2: float, lon2: float) -> float:
    """
    Compute the initial bearing from point 1 to point 2 (in degrees, 0–360).

    Args:
        lat1, lon1: Origin point (decimal degrees)
        lat2, lon2: Destination point (decimal degrees)

    Returns:
        Bearing in degrees [0, 360)
    """
    lat1, lon1, lat2, lon2 = map(math.radians, [lat1, lon1, lat2, lon2])
    dlon = lon2 - lon1
    x = math.sin(dlon) * math.cos(lat2)
    y = math.cos(lat1) * math.sin(lat2) - math.sin(lat1) * math.cos(lat2) * math.cos(dlon)
    bearing = math.degrees(math.atan2(x, y))
    return (bearing + 360) % 360


def heading_difference(h1: float, h2: float) -> float:
    """
    Compute the minimum angular difference between two headings (in degrees).

    Returns a value in [0, 180].
    """
    diff = abs(h1 - h2) % 360
    return min(diff, 360 - diff)
