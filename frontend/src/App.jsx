import React from 'react'
import MapView from './components/MapView'
import TraceUploader from './components/TraceUploader'
import './App.css'

function App() {
  const [traceData, setTraceData] = React.useState(null)
  const [classifiedData, setClassifiedData] = React.useState(null)

  return (
    <div className="app-container">
      {/* Header */}
      <header className="app-header">
        <h1>🛰️ GNSS Map-Matching</h1>
        <p>Highway vs Service Road Classification</p>
      </header>

      {/* Main Layout */}
      <main className="app-main">
        {/* Sidebar */}
        <aside className="sidebar">
          <TraceUploader
            onTraceLoaded={setTraceData}
            onClassified={setClassifiedData}
          />

          {/* TODO: Classification results panel */}
          {classifiedData && (
            <div className="results-panel">
              <h3>Classification Results</h3>
              <p>Highway points: {classifiedData?.highway_count ?? '—'}</p>
              <p>Service road points: {classifiedData?.service_road_count ?? '—'}</p>
            </div>
          )}
        </aside>

        {/* Map */}
        <section className="map-container">
          <MapView
            traceData={traceData}
            classifiedData={classifiedData}
          />
        </section>
      </main>
    </div>
  )
}

export default App
