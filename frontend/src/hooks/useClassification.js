import { useState, useCallback } from 'react'
import { classifyPoints } from '../services/api'

/**
 * Custom hook for managing classification state.
 *
 * Usage:
 *   const { classify, result, isLoading, error } = useClassification()
 */
export function useClassification() {
  const [result, setResult] = useState(null)
  const [isLoading, setIsLoading] = useState(false)
  const [error, setError] = useState(null)

  const classify = useCallback(async (points) => {
    setIsLoading(true)
    setError(null)
    try {
      const data = await classifyPoints(points)
      setResult(data)
      return data
    } catch (err) {
      const message = err.response?.data?.detail || err.message
      setError(message)
      throw err
    } finally {
      setIsLoading(false)
    }
  }, [])

  const reset = useCallback(() => {
    setResult(null)
    setError(null)
  }, [])

  return { classify, result, isLoading, error, reset }
}
