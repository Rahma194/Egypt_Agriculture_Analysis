import { createContext, useContext } from 'react'
import type { DatasetMetadata } from './api'
import type { RequestState } from './useApiRequest'

export const MetadataContext = createContext<RequestState<DatasetMetadata> | null>(null)

export function useMetadataState(): RequestState<DatasetMetadata> {
  const context = useContext(MetadataContext)
  if (!context) throw new Error('useMetadataState must be used inside MetadataContext.Provider.')
  return context
}
