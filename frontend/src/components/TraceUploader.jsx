import React, { useRef } from 'react'
import { classifyTrace } from '../services/api'

/**
 * File upload component for GNSS trace files (CSV / GPX).
 * Sends the trace to the backend for classification.
 */
function TraceUploader({ onTraceLoaded, onClassified }) {
  const fileInputRef = useRef(null)
  const [fileName, setFileName] = React.useState(null)
  const [isLoading, setIsLoading] = React.useState(false)
  const [error, setError] = React.useState(null)

  const handleFileSelect = (e) => {
    const file = e.target.files[0]
    if (!file) return

    setFileName(file.name)
    setError(null)

    // TODO: Parse file client-side and pass to onTraceLoaded
    // For now, just store the file reference
    onTraceLoaded?.({ file, name: file.name })
  }

  const handleClassify = async () => {
    if (!fileName) return
    setIsLoading(true)
    setError(null)

    try {
      // TODO: Send file to backend /classify endpoint
      // const result = await classifyTrace(file)
      // onClassified?.(result)
      setError('Classification endpoint not implemented yet')
    } catch (err) {
      setError(err.message || 'Classification failed')
    } finally {
      setIsLoading(false)
    }
  }

  return (
    <div>
      <h3 style={{ marginBottom: '1rem' }}>Upload GNSS Trace</h3>

      <div className="upload-area" onClick={() => fileInputRef.current?.click()}>
        <input
          ref={fileInputRef}
          type="file"
          accept=".csv,.gpx,.nmea,.txt"
          onChange={handleFileSelect}
        />
        <p>{fileName || 'Click to select a GPS trace file'}</p>
        <p style={{ fontSize: '0.75rem', color: '#64748b', marginTop: '0.5rem' }}>
          Supports: CSV, GPX, NMEA
        </p>
      </div>

      <button
        className="btn-classify"
        disabled={!fileName || isLoading}
        onClick={handleClassify}
      >
        {isLoading ? 'Classifying…' : '🛰️ Classify Trace'}
      </button>

      {error && (
        <p style={{ color: '#ef4444', marginTop: '0.75rem', fontSize: '0.875rem' }}>
          ⚠️ {error}
        </p>
      )}
    </div>
  )
}

export default TraceUploader
