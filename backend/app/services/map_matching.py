"""
Map-matching service.

Matches raw GNSS points to road segments using a Hidden Markov Model
with Viterbi decoding (Newson & Krumm, 2009).
"""

# TODO: Implement the following components:
#
# 1. CandidateFinder
#    - Build an R-tree spatial index over road segments
#    - For each GPS fix, find k-nearest road segments within radius
#
# 2. HMMMapMatcher
#    - Emission probability: Gaussian based on snap distance
#    - Transition probability: ratio of route distance to great-circle distance
#    - Viterbi algorithm to find the most likely road sequence
#
# 3. MapMatchingService
#    - Orchestrates: clean trace → find candidates → run HMM → return matched trace


class MapMatchingService:
    """Orchestrates the full map-matching pipeline."""

    def __init__(self):
        # TODO: Initialize spatial index, road graph
        pass

    async def match_trace(self, points: list) -> list:
        """
        Match a sequence of GNSS points to road segments.

        Args:
            points: List of GNSSPoint objects

        Returns:
            List of matched results with road segment info
        """
        # TODO: Implement
        raise NotImplementedError
