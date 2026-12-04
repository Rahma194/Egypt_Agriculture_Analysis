import { useCallback, useEffect, useState } from 'react'

export type RequestState<T> =
  | { status: 'idle'; data: null; error: null; retry: () => void }
  | { status: 'loading'; data: null; error: null; retry: () => void }
  | { status: 'success'; data: T; error: null; retry: () => void }
  | { status: 'error'; data: null; error: Error; retry: () => void }

type SettledRequest<T> =
  | { key: string; status: 'success'; data: T }
  | { key: string; status: 'error'; error: Error }

export function useApiRequest<T>(
  key: string,
  loader: (signal: AbortSignal) => Promise<T>,
): RequestState<T> {
  const [settled, setSettled] = useState<SettledRequest<T> | null>(null)
  const [attempt, setAttempt] = useState(0)
  const requestKey = `${key}#${attempt}`

  useEffect(() => {
    if (!key) return
    const controller = new AbortController()
    loader(controller.signal).then(
      (data) => {
        if (!controller.signal.aborted) setSettled({ key: requestKey, status: 'success', data })
      },
      (reason: unknown) => {
        if (controller.signal.aborted) return
        const error = reason instanceof Error ? reason : new Error('The request failed unexpectedly.')
        setSettled({ key: requestKey, status: 'error', error })
      },
    )
    return () => controller.abort()
  }, [key, loader, requestKey])

  const retry = useCallback(() => setAttempt((value) => value + 1), [])
  if (!key) return { status: 'idle', data: null, error: null, retry }
  if (settled?.key !== requestKey) return { status: 'loading', data: null, error: null, retry }
  if (settled.status === 'error') return { status: 'error', data: null, error: settled.error, retry }
  return { status: 'success', data: settled.data, error: null, retry }
}
