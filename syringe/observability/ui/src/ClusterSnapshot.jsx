import React from 'react'
import { api } from './api'
import { Eyebrow, Id, Empty } from './components'

// Tier-1 cluster state AS IT WAS after `turnCount` turns — the answer to
// "what did the clusters look like at turn N". Scrubs as you move the timeline.
export function ClusterSnapshot({ sessionId, turnCount }) {
  const [snap, setSnap] = React.useState(null)
  const [loading, setLoading] = React.useState(true)

  React.useEffect(() => {
    let live = true
    setLoading(true)
    api.snapshotAt(sessionId, turnCount)
      .then((s) => { if (live) { setSnap(s); setLoading(false) } })
      .catch(() => { if (live) { setSnap(null); setLoading(false) } })
    return () => { live = false }
  }, [sessionId, turnCount])

  const clusters = snap?.clusters || []
  return (
    <div className="p-3">
      <div className="flex items-center justify-between mb-3">
        <Eyebrow>Tier 1 · Clusters</Eyebrow>
        <span className="text-[10px] text-muted mono tabular-nums">
          after {turnCount} turn{turnCount === 1 ? '' : 's'}
        </span>
      </div>

      {loading && <Empty>…</Empty>}
      {!loading && clusters.length === 0 && <Empty>No clusters yet.</Empty>}

      <div className="space-y-2">
        {clusters.map((c) => (
          <div key={c.cluster_id} className="border border-line rounded-lg bg-surface overflow-hidden">
            <div className="px-2.5 py-2 border-b border-line flex items-center justify-between gap-2">
              <div className="min-w-0">
                <div className="text-[12px] font-medium text-ink truncate">{c.label || 'Cluster'}</div>
                <Id dim>{c.cluster_id}</Id>
              </div>
              <span className="text-[10px] text-muted mono tabular-nums shrink-0">
                {(c.turn_ids || []).length} turns
              </span>
            </div>
            {c.summary && (
              <p className="px-2.5 py-2 text-[12px] text-ink leading-relaxed">{c.summary}</p>
            )}
            {c.turn_ids?.length ? (
              <div className="px-2.5 pb-2 flex flex-wrap gap-1">
                {c.turn_ids.map((t) => (
                  <span key={t} className="text-[10px] mono px-1 py-0.5 rounded bg-raised text-muted">t{t}</span>
                ))}
              </div>
            ) : null}
          </div>
        ))}
      </div>
    </div>
  )
}
