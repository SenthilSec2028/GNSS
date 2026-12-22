"""
Download OSM road network for a target region.

Usage:
    python scripts/download_osm.py --place "Mumbai, India" --output data/osm/mumbai.graphml

Downloads the driveable road network using OSMnx and saves it
as a GraphML file for use by the map-matching engine.
"""

import argparse
import logging

logger = logging.getLogger(__name__)


def download_road_network(place: str, output_path: str):
    """
    Download the road network for a given place name.

    Args:
        place: Geocodable place name (e.g., "Mumbai, India")
        output_path: Path to save the GraphML file
    """
    # TODO: Implement using osmnx
    #
    # import osmnx as ox
    #
    # G = ox.graph_from_place(place, network_type="drive")
    # ox.save_graphml(G, output_path)
    # logger.info(f"Saved {len(G.edges)} road segments to {output_path}")

    logger.warning("OSM download not yet implemented")


def main():
    parser = argparse.ArgumentParser(description="Download OSM road network")
    parser.add_argument("--place", required=True, help="Place name (e.g., 'Mumbai, India')")
    parser.add_argument("--output", default="data/osm/roads.graphml", help="Output file path")
    args = parser.parse_args()

    download_road_network(args.place, args.output)


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    main()
