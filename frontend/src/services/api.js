import axios from 'axios'

/**
 * API client for the GNSS Map-Matching backend.
 */

const API_BASE = import.meta.env.VITE_API_BASE_URL || '/api/v1'

const apiClient = axios.create({
  baseURL: API_BASE,
  headers: { 'Content-Type': 'application/json' },
})

/**
 * Check backend health.
 */
export async function checkHealth() {
  const { data } = await apiClient.get('/health')
  return data
}

/**
 * Upload and classify a GNSS trace file.
 */
export async function classifyTrace(file) {
  const formData = new FormData()
  formData.append('file', file)

  const { data } = await apiClient.post('/trace/upload', formData, {
    headers: { 'Content-Type': 'multipart/form-data' },
  })
  return data
}

/**
 * Classify a trace from JSON point array.
 */
export async function classifyPoints(points) {
  const { data } = await apiClient.post('/classify', { trace: points })
  return data
}

/**
 * Retrieve a stored trace by ID.
 */
export async function getTrace(traceId) {
  const { data } = await apiClient.get(`/trace/${traceId}`)
  return data
}

/**
 * Query nearby road segments.
 */
export async function getNearbyRoads(lat, lon, radiusM = 100) {
  const { data } = await apiClient.get('/roads/nearby', {
    params: { lat, lon, radius_m: radiusM },
  })
  return data
}
