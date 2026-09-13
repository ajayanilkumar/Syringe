import React from 'react'
import { Eyebrow, Id, Empty, Pre } from './components'
import { clusterColor } from './ClusterCanvas'

// ---------------------------------------------------------------------------
// The drill-down ladder beneath the bubble canvas:
//
//     cluster bubble  ->  the raw turns inside it  ->  the tool output one produced
//
// Each rung shows the stored bytes, not a rendering of a summary. That is the
// whole point of the demo: a viewer can follow any token in the assembled
// context back to the turn that produced it, and read the artifact verbatim.
// ---------------------------------------------------------------------------

/** One retrieved tool output, rendered as stored. */
function ArtifactCard({ art }) {
  const [open, setOpen] = React.useState(false)
  const raw = art.raw_content
  // Stored shape in the capture is {sql, rows: [[v, ...], ...]} -- positional
  // rows, no column names. row_count is authoritative (raw rows may be capped).
  const rows = Array.isArray(raw?.rows) ? raw.rows : (Array.isArray(raw) ? raw : null)
  const nRows = art.row_count ?? (Array.isArray(rows) ? rows.length : null)

  return (
    <div className="border border-line rounded-md bg-raised/60 overflow-hidden">
      <button onClick={() => setOpen((o) => !o)}
        className="w-full text-left px-2.5 py-2 flex items-center justify-between gap-2
          hover:bg-raised transition-colors">
        <div className="min-w-0">
          <Eyebrow>Tier 3 · Artifact · verbatim</Eyebrow>
          <Id dim>{art.artifact_id}</Id>
        </div>
        <span className="text-[10px] mono text-muted tabular-nums shrink-0">
          {nRows !== null ? `${nRows} row${nRows === 1 ? '' : 's'}` : (art.artifact_type || '')} {open ? '▾' : '▸'}
        </span>
      </button>
      {open && (
        <div className="px-2.5 pb-2.5 space-y-2">
          {(raw?.sql || art.compact_repr) && <Pre>{raw?.sql || art.compact_repr}</Pre>}
          {/* Cap the rendered rows: one artifact in the capture has 2775. */}
          {Array.isArray(rows) && rows.length > 0 && (
            <div className="overflow-x-auto">
              <table className="text-[11px] mono w-full">
                <tbody>
                  {rows.slice(0, 50).map((r, i) => (
                    <tr key={i} className="border-b border-line/50">
                      {(Array.isArray(r) ? r : [r]).slice(0, 8).map((v, j) => (
                        <td key={j} className="px-1.5 py-0.5 text-ink tabular-nums">
                          {v === null ? '∅' : String(v)}
                        </td>
                      ))}
                    </tr>
                  ))}
                </tbody>
              </table>
              {rows.length > 50 && (
                <div className="text-[10px] text-muted mono pt-1">
                  … {nRows - 50} more rows stored
                </div>
              )}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

/** One turn inside a cluster; expands to its exchange and its artifacts. */
function TurnRow({ turn, artifacts, slot, highlighted }) {
  const [open, setOpen] = React.useState(false)
  const mine = (artifacts || []).filter((a) => a.turn_id === turn.turn_id)

  return (
    <div className={`border rounded-md overflow-hidden transition-colors
      ${highlighted ? 'border-accent/60 bg-accent/5' : 'border-line bg-surface'}`}>
      <button onClick={() => setOpen((o) => !o)}
        className="w-full text-left px-2.5 py-2 flex items-start gap-2 hover:bg-raised/50
          transition-colors">
        <span className="mono text-[10px] px-1.5 py-0.5 rounded shrink-0 mt-0.5"
          style={{ background: clusterColor(slot, { l: 52, a: 0.22 }),
                   color: 'rgb(var(--ink))' }}>
          t{turn.turn_id}
        </span>
        <span className="text-[12px] text-ink leading-snug min-w-0 flex-1">
          {turn.turn_summary || turn.resolved_text || '(no summary)'}
        </span>
        <span className="text-[10px] mono text-muted shrink-0 mt-0.5">
          {mine.length ? `${mine.length}◆` : ''} {open ? '▾' : '▸'}
        </span>
      </button>

      {open && (
        <div className="px-2.5 pb-2.5 space-y-2 border-t border-line pt-2">
          {turn.resolved_text && (
            <div>
              <Eyebrow>Tier 2 · Resolved paraphrase</Eyebrow>
              <p className="text-[12px] text-ink leading-relaxed">{turn.resolved_text}</p>
            </div>
          )}
          {Array.isArray(turn.messages) && turn.messages.length > 0 && (
            <div>
              <Eyebrow>Raw exchange · source of truth</Eyebrow>
              <div className="space-y-1 mt-1">
                {turn.messages.map((m, i) => (
                  <div key={i} className="text-[12px] leading-relaxed">
                    <span className="mono text-[10px] text-muted">{m.role}: </span>
                    <span className="text-ink">{String(m.content).slice(0, 600)}</span>
                  </div>
                ))}
              </div>
            </div>
          )}
          {mine.length > 0 && (
            <div className="space-y-1.5">
              {mine.map((a) => <ArtifactCard key={a.artifact_id} art={a} />)}
            </div>
          )}
        </div>
      )}
    </div>
  )
}

/**
 * The panel under the canvas: everything inside the selected cluster.
 *
 * @param cluster    the selected cluster object from a snapshot
 * @param slot       its stable colour slot (so the panel matches the bubble)
 * @param turns      all turns for the session
 * @param artifacts  all artifacts for the session
 * @param highlight  turn ids to flag (the turns a draw pulled in)
 */
export function ClusterDrill({ cluster, slot, turns, artifacts, highlight = [] }) {
  if (!cluster) {
    return <Empty>Select a topic bubble to read the turns inside it.</Empty>
  }
  const ids = new Set(cluster.turn_ids || [])
  const mine = (turns || []).filter((t) => ids.has(t.turn_id))
  const hi = new Set(highlight)

  return (
    <div className="p-3 space-y-2">
      <div className="flex items-start gap-2">
        <span className="w-3 h-3 rounded-full shrink-0 mt-1"
          style={{ background: clusterColor(slot, { l: 55 }) }} />
        <div className="min-w-0">
          <div className="text-[13px] font-semibold text-ink">{cluster.label || 'Topic'}</div>
          <Id dim>{cluster.cluster_id}</Id>
        </div>
      </div>

      {cluster.summary && (
        <p className="text-[12px] text-muted leading-relaxed">{cluster.summary}</p>
      )}

      <div className="pt-1">
        <Eyebrow>Tier 2 · {mine.length} turn{mine.length === 1 ? '' : 's'} in this topic</Eyebrow>
      </div>

      <div className="space-y-1.5">
        {mine.map((t) => (
          <TurnRow key={t.turn_id} turn={t} artifacts={artifacts} slot={slot}
            highlighted={hi.has(t.turn_id)} />
        ))}
        {!mine.length && <Empty>No stored turns for this cluster.</Empty>}
      </div>
    </div>
  )
}
