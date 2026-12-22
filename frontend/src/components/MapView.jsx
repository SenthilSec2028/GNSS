import React from 'react'
import { MapContainer, TileLayer, Polyline, CircleMarker, Popup } from 'react-leaflet'

/**
 * Interactive map component that displays GNSS traces
 * with highway (blue) vs service road (orange) color coding.
 */

// Default center — will be overridden by trace data
const DEFAULT_CENTER = [20.5937, 78.9629] // India center
const DEFAULT_ZOOM = 5

// Color scheme for classification
const COLORS = {
  highway: '#3b82f6',      // blue
  service_road: '#f97316',  // orange
  unclassified: '#6b7280',  // grey
}

function MapView({ traceData, classifiedData }) {
  // TODO: Compute map center and zoom from trace bounds

  return (
    <MapContainer
      center={DEFAULT_CENTER}
      zoom={DEFAULT_ZOOM}
      style={{ height: '100%', width: '100%' }}
    >
      <TileLayer
        attribution='&copy; <a href="https://www.openstreetmap.org/copyright">OpenStreetMap</a>'
        url="https://{s}.tile.openstreetmap.org/{z}/{x}/{y}.png"
      />

      {/* TODO: Render raw trace as grey polyline */}
      {/* TODO: Render classified trace with color-coded segments */}
      {/* TODO: Add markers for transition points (highway ↔ service road) */}
    </MapContainer>
  )
}

export default MapView
