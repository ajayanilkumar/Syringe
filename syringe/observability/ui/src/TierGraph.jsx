import React from 'react'
import { Eyebrow, Id, Empty } from './components'
import { clusterColor } from './ClusterCanvas'

// ---------------------------------------------------------------------------
// The bird's-eye view of one topic cluster, showing all three Syringe tiers at
// once. Clicking a bubble lands here, and everything is already open:
//
//   Tier 1   the cluster itself, with its routing summary
//   Tier 2   every turn in it, each with its resolved paraphrase
//   Tier 3   the tool output each turn produced, with real values on screen
//
// The design rule is that NOTHING requires a second click to reveal. A reviewer
// watching a five-minute video cannot be asked to expand twenty accordions, and
// the claim being made -- that the structure is inspectable and artifacts are
// kept verbatim -- is only persuasive if the data is visible, not merely
// reachable. Long tables are clipped with an explicit "+N more rows" marker
// rather than hidden behind a toggle, so what is on screen is honest about what
// is stored.
// ---------------------------------------------------------------------------

/** Values from one stored tool output, laid out to be read at a glance. */
function ArtifactBody({ art, tint }) {
  const raw = art.raw_content
  const rows = Array.isArray(raw?.rows) ? raw.rows : (Array.isArray(raw) ? raw : [])
  const total = art.row_count ?? rows.length
  // Wide-but-short and tall-but-narrow results both occur; cap both axes so one
  // artifact can never push the rest of the tier off screen.
  const shown = rows.slice(0, 6)

  return (
    <div className="rounded-md border px-2 py-1.5 bg-ground/60"
      style={{ borderColor: tint(0.35) }}>
      <div className="flex items-baseline justify-between gap-2 mb-1">
        <span className="text-[9px] uppercase tracking-wider font-semibold"
          style={{ color: tint(0.95) }}>
          Tier 3 · artifact
        </span>
        <span className="text-[9px] mono text-muted tabular-nums">
          {total} row{total === 1 ? '' : 's'}
        </span>
      </div>

      {raw?.sql && (
        <div className="mono text-[10px] leading-snug text-ink/90 break-all mb-1">
          {raw.sql}
        </div>
      )}

      {shown.length > 0 ? (
        <div className="mono text-[10px] leading-tight">
          {shown.map((r, i) => (
            <div key={i} className="flex gap-2 text-muted tabular-nums truncate">
              {(Array.isArray(r) ? r : [r]).slice(0, 6).map((v, j) => (
                <span key={j} className="text-ink/80">{v === null ? '∅' : String(v)}</span>
              ))}
            </div>
          ))}
          {total > shown.length && (
            <div className="text-muted/70 text-[9px] pt-0.5">
              + {total - shown.length} more row{total - shown.length === 1 ? '' : 's'} stored
            </div>
          )}
        </div>
      ) : (
        <div className="text-[10px] text-muted/70 italic">no rows returned</div>
      )}
    </div>
  )
}

/** One Tier-2 turn with its Tier-3 artifact already expanded beneath it. */
function TurnCard({ turn, artifacts, tint, highlighted, refTargets }) {
  const mine = (artifacts || []).filter((a) => a.turn_id === turn.turn_id)
  const refs = refTargets || []

  return (
    <div className={`rounded-lg border p-2 transition-colors
      ${highlighted ? 'ring-1 ring-accent/70' : ''}`}
      style={{
        borderColor: highlighted ? undefined : tint(0.3),
        background: highlighted ? 'rgb(var(--accent) / 0.07)' : 'rgb(var(--surface))',
      }}>
      <div className="flex items-start gap-2">
        <span className="mono text-[10px] font-semibold px-1.5 py-0.5 rounded shrink-0"
          style={{ background: tint(0.22), color: 'rgb(var(--ink))' }}>
          t{turn.turn_id}
        </span>
        <div className="min-w-0 flex-1">
          <div className="text-[9px] uppercase tracking-wider text-muted font-semibold">
            Tier 2 · turn
          </div>
          <p className="text-[11px] text-ink leading-snug mt-0.5">
            {turn.turn_summary || turn.resolved_text || '(no summary)'}
          </p>
          {refs.length > 0 && (
            <div className="text-[9px] mono text-accent mt-1">
              ↳ references t{refs.join(', t')}
            </div>
          )}
        </div>
      </div>

      {mine.length > 0 && (
        <div className="mt-1.5 space-y-1.5 pl-6">
          {mine.map((a) => <ArtifactBody key={a.artifact_id} art={a} tint={tint} />)}
        </div>
      )}
    </div>
  )
}

/**
 * The whole cluster, all three tiers, expanded.
 *
 * @param cluster    selected cluster from the snapshot
 * @param slot       stable colour slot (matches the bubble)
 * @param turns      all session turns
 * @param artifacts  all session artifacts
 * @param highlight  turn ids a selected retrieval pulled in
 */
export function TierGraph({ cluster, slot, turns, artifacts, highlight = [] }) {
  if (!cluster) {
    return <Empty>Click a topic bubble to open its three tiers.</Empty>
  }

  const tint = (a) => clusterColor(slot, { l: 58, a })
  const ids = new Set(cluster.turn_ids || [])
  const mine = (turns || []).filter((t) => ids.has(t.turn_id))
  const hi = new Set(highlight)

  const artOf = (t) => (artifacts || []).filter((a) => a.turn_id === t.turn_id)
  const nArtifacts = mine.reduce((n, t) => n + artOf(t).length, 0)
  const nRows = mine.reduce(
    (n, t) => n + artOf(t).reduce((m, a) => m + (a.row_count || 0), 0), 0)

  // Cross-cluster reference edges, drawn as a note on the source turn. Only the
  // links stored at write time count here -- not the turns a retrieval happened
  // to co-select.
  const refsOf = (t) => {
    const r = t.reference_turn_ids
    const list = Array.isArray(r) ? r : (typeof r === 'string' && r.startsWith('[')
      ? JSON.parse(r) : [])
    return list.filter((x) => !ids.has(x))   // only show links that LEAVE this topic
  }

  return (
    <div className="p-3">
      {/* Tier 1 header: the cluster and what it routes on */}
      <div className="rounded-lg border p-2.5 mb-3"
        style={{ borderColor: tint(0.45), background: tint(0.07) }}>
        <div className="flex items-start gap-2">
          <span className="w-3 h-3 rounded-full shrink-0 mt-1"
            style={{ background: tint(1) }} />
          <div className="min-w-0 flex-1">
            <Eyebrow>Tier 1 · topic cluster</Eyebrow>
            <div className="text-[13px] font-semibold text-ink">{cluster.label || 'Topic'}</div>
            <Id dim>{cluster.cluster_id}</Id>
          </div>
          <div className="text-right shrink-0 text-[10px] mono text-muted tabular-nums leading-relaxed">
            <div>{mine.length} turns</div>
            <div>{nArtifacts} artifacts</div>
            <div>{nRows} rows</div>
          </div>
        </div>
        {cluster.summary && (
          <p className="text-[11px] text-muted leading-relaxed mt-1.5">{cluster.summary}</p>
        )}
      </div>

      {/* Tiers 2 and 3, every turn already open. Two columns on a wide screen so
          a twenty-turn topic still reads as one view rather than a long scroll. */}
      <div className="grid grid-cols-1 2xl:grid-cols-2 gap-2 items-start">
        {mine.map((t) => (
          <TurnCard key={t.turn_id} turn={t} artifacts={artifacts} tint={tint}
            highlighted={hi.has(t.turn_id)} refTargets={refsOf(t)} />
        ))}
      </div>

      {!mine.length && <Empty>No stored turns in this topic yet.</Empty>}
    </div>
  )
}
