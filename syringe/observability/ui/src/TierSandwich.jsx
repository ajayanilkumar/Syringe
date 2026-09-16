import React from 'react'
import { clusterColor } from './ClusterCanvas'

// ---------------------------------------------------------------------------
// The three-tier sandwich: what a topic cluster opens into when you click it.
//
// This is a STRUCTURE, not a list. Three stacked bands, drawn as one SVG, with
// the graph's real edges between them:
//
//     Tier 1   ( topic )                      one node, the cluster
//                 |  |  |                     cluster assignment edges
//     Tier 2   [] [] [] [] [] []              one node per turn, in time order
//                 |     |                     artifact lineage edges
//     Tier 3   ◆  ◆  ◆  ◆                     one node per stored tool output
//
// Clicking any node opens its contents in the panel below the diagram -- so the
// whole topic is visible at a glance, and detail is one click away rather than
// thirty rows of pre-expanded text. Nothing scrolls to be understood.
//
// Layout is deliberately hand-drawn rather than force-directed: the tiers are
// the point, so nodes sit on fixed rows, ordered by turn id. A force layout
// would scramble exactly the structure the figure exists to show.
// ---------------------------------------------------------------------------

const BAND = { one: 46, two: 150, three: 258 }   // y centres of the three tiers
const H = 320

/** Compact value preview for a stored tool output. */
function artifactRows(art) {
  const raw = art?.raw_content
  return Array.isArray(raw?.rows) ? raw.rows : (Array.isArray(raw) ? raw : [])
}

/** Detail for whichever node is selected, beneath the diagram. */
function NodeDetail({ node, tint, onJump, drawSeq }) {
  if (!node) {
    return (
      <div className="text-[11px] text-muted text-center py-6">
        Click any node in the sandwich to read it.
      </div>
    )
  }

  if (node.kind === 'cluster') {
    const c = node.data
    return (
      <div className="space-y-1.5">
        <div className="text-[9px] uppercase tracking-wider font-semibold"
          style={{ color: tint(0.95) }}>Tier 1 · topic cluster</div>
        <div className="text-[13px] font-semibold text-ink">{c.label}</div>
        <p className="text-[11px] text-muted leading-relaxed">{c.summary}</p>
      </div>
    )
  }

  if (node.kind === 'turn') {
    const t = node.data
    // The whole block is the target, not just the small buttons: after clicking
    // a node in the diagram, the next click a viewer makes is somewhere in this
    // panel, and it should take them to the operations that produced it.
    const open = (kind, id) => (e) => { e.stopPropagation(); onJump?.(kind, id) }
    return (
      <div
        onClick={onJump ? open('turn', t.turn_id) : undefined}
        className={`space-y-1.5 rounded-lg -mx-1.5 px-1.5 py-1 transition-colors
          ${onJump ? 'cursor-pointer hover:bg-accent/5' : ''}`}>
        <div className="flex items-center gap-2">
          <span className="text-[9px] uppercase tracking-wider font-semibold"
            style={{ color: tint(0.95) }}>Tier 2 &middot; turn</span>
          <span className="mono text-[10px] text-muted">t{t.turn_id}</span>
          {onJump && (
            <span className="ml-auto flex items-center gap-1">
              <button onClick={open('turn', t.turn_id)}
                className="text-[10px] mono px-1.5 py-0.5 rounded border border-line
                  text-muted hover:text-accent hover:border-accent/50 transition-colors">
                inject &rarr;
              </button>
              {drawSeq != null && (
                <button onClick={open('draw', drawSeq)}
                  className="text-[10px] mono px-1.5 py-0.5 rounded border border-line
                    text-muted hover:text-accent hover:border-accent/50 transition-colors">
                  draw &rarr;
                </button>
              )}
            </span>
          )}
        </div>
        {t.user_query && (
          <p className="text-[12px] text-ink leading-relaxed">{t.user_query}</p>
        )}
        {t.turn_summary && (
          <p className="text-[11px] text-muted leading-relaxed">{t.turn_summary}</p>
        )}
        {onJump && (
          <p className="text-[10px] text-muted/70 italic">
            Click to see the inject and draw for this turn.
          </p>
        )}
      </div>
    )
  }

  // Tier 3 -- the stored tool output, rendered from the stored bytes.
  const a = node.data
  const rows = artifactRows(a)
  const total = a.row_count ?? rows.length
  return (
    <div
      onClick={onJump ? (e) => { e.stopPropagation(); onJump('turn', a.turn_id) } : undefined}
      className={`space-y-1.5 rounded-lg -mx-1.5 px-1.5 py-1 transition-colors
        ${onJump ? 'cursor-pointer hover:bg-accent/5' : ''}`}>
      <div className="flex items-center justify-between gap-2">
        <span className="text-[9px] uppercase tracking-wider font-semibold"
          style={{ color: tint(0.95) }}>Tier 3 · artifact · stored verbatim</span>
        <span className="mono text-[10px] text-muted tabular-nums">
          from t{a.turn_id} · {total} row{total === 1 ? '' : 's'}
        </span>
      </div>
      {a.raw_content?.sql && (
        <div className="mono text-[11px] leading-snug text-ink bg-ground/70 rounded p-2
          break-all">{a.raw_content.sql}</div>
      )}
      {rows.length > 0 ? (
        <div className="mono text-[11px] max-h-32 overflow-y-auto">
          {rows.slice(0, 40).map((r, i) => (
            <div key={i} className="flex gap-3 text-ink/85 tabular-nums">
              {(Array.isArray(r) ? r : [r]).slice(0, 8).map((v, j) => (
                <span key={j}>{v === null ? '∅' : String(v)}</span>
              ))}
            </div>
          ))}
          {total > 40 && (
            <div className="text-muted/70 text-[10px] pt-1">
              + {total - 40} more rows stored
            </div>
          )}
        </div>
      ) : (
        <div className="text-[11px] text-muted/70 italic">no rows returned</div>
      )}
    </div>
  )
}

/**
 * The sandwich for one cluster.
 *
 * @param cluster    the selected cluster
 * @param slot       stable colour slot (matches its bubble)
 * @param turns      all session turns
 * @param artifacts  all session artifacts
 * @param highlight  turn ids a selected retrieval pulled in
 * @param onBack     return to the bubble canvas
 */
export function TierSandwich({ cluster, slot, turns, artifacts, highlight = [],
                              onBack, onJump, drawSeq }) {
  const [sel, setSel] = React.useState(null)

  const tint = React.useCallback(
    (a) => clusterColor(slot, { l: 58, a }), [slot])

  const ids = React.useMemo(
    () => new Set(cluster?.turn_ids || []), [cluster])
  const myTurns = React.useMemo(
    () => (turns || []).filter((t) => ids.has(t.turn_id)).sort((a, b) => a.turn_id - b.turn_id),
    [turns, ids])
  const myArts = React.useMemo(
    () => (artifacts || []).filter((a) => ids.has(a.turn_id)).sort((a, b) => a.turn_id - b.turn_id),
    [artifacts, ids])

  // Reset the selection when the topic changes, so the panel never shows a node
  // from a cluster that is no longer open.
  React.useEffect(() => { setSel(null) }, [cluster?.cluster_id])

  if (!cluster) return null

  const hi = new Set(highlight)
  const W = 640
  // Nodes are spread across a fixed width; with 26 turns worst case they stay
  // above ~14px apart, which is still clickable.
  const spread = (i, n, pad = 40) =>
    n <= 1 ? W / 2 : pad + (i * (W - 2 * pad)) / (n - 1)

  const turnX = (t) => spread(myTurns.findIndex((x) => x.turn_id === t.turn_id), myTurns.length)
  const artX = (a, i) => spread(i, myArts.length, 56)

  const isSel = (kind, id) => sel?.kind === kind && sel?.id === id
  const nRows = myArts.reduce((n, a) => n + (a.row_count || 0), 0)

  return (
    <div className="flex flex-col h-full min-h-0">
      {/* header: which topic is open, and the way back */}
      <div className="flex items-start gap-2 px-3 pt-3 pb-2">
        <button onClick={onBack}
          className="text-[11px] mono px-2 py-1 rounded border border-line text-muted
            hover:text-ink hover:border-accent/50 transition-colors shrink-0">
          ← topics
        </button>
        <div className="min-w-0 flex-1">
          <div className="text-[9px] uppercase tracking-wider text-muted font-semibold">
            Tier 1 · topic cluster
          </div>
          <div className="text-[14px] font-semibold text-ink truncate">{cluster.label}</div>
        </div>
        <div className="text-right shrink-0 text-[10px] mono text-muted tabular-nums leading-relaxed">
          <div>{myTurns.length} turns</div>
          <div>{myArts.length} artifacts · {nRows} rows</div>
        </div>
      </div>

      {/* Legend: the dashed rings are the only encoded mark on the canvas, and
          without this line a viewer has no way to know what they mean. */}
      {highlight.length > 0 && (
        <div className="px-3 pb-1.5 flex items-center gap-1.5 text-[10px] text-muted">
          <svg width="14" height="14" className="shrink-0">
            <circle cx="7" cy="7" r="5.5" fill="none" stroke="rgb(var(--accent))"
              strokeWidth="1.2" strokeDasharray="2 2" />
          </svg>
          <span>dashed = pulled in by the selected retrieval</span>
        </div>
      )}

      {/* the sandwich */}
      <div className="px-3">
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" style={{ maxHeight: 340 }}>
          <defs>
            <radialGradient id={`glow-${slot}`}>
              <stop offset="0%" stopColor={tint(0.30)} />
              <stop offset="100%" stopColor={tint(0)} />
            </radialGradient>
          </defs>

          {/* tier bands, so the three layers read as layers */}
          {[['one', 'TIER 1 · TOPIC'], ['two', 'TIER 2 · TURNS'], ['three', 'TIER 3 · ARTIFACTS']]
            .map(([k, label]) => (
              <g key={k}>
                <line x1="0" y1={BAND[k] + 34} x2={W} y2={BAND[k] + 34}
                  stroke="rgb(var(--line))" strokeWidth="1" strokeDasharray="2 4" opacity="0.5" />
                <text x="4" y={BAND[k] - 26} style={{
                  fontSize: 8, letterSpacing: 1, fontWeight: 700,
                  fill: 'rgb(var(--muted))', textTransform: 'uppercase',
                }}>{label}</text>
              </g>
            ))}

          {/* Tier 1 -> Tier 2: cluster assignment */}
          {myTurns.map((t) => (
            <line key={`e1-${t.turn_id}`}
              x1={W / 2} y1={BAND.one + 16} x2={turnX(t)} y2={BAND.two - 13}
              stroke={tint(hi.has(t.turn_id) ? 0.75 : 0.28)}
              strokeWidth={hi.has(t.turn_id) ? 1.6 : 0.9} />
          ))}

          {/* Tier 2 -> Tier 3: artifact lineage */}
          {myArts.map((a, i) => {
            const t = myTurns.find((x) => x.turn_id === a.turn_id)
            if (!t) return null
            return (
              <line key={`e2-${a.artifact_id}`}
                x1={turnX(t)} y1={BAND.two + 13} x2={artX(a, i)} y2={BAND.three - 11}
                stroke={tint(hi.has(a.turn_id) ? 0.7 : 0.24)}
                strokeWidth={hi.has(a.turn_id) ? 1.5 : 0.9} />
            )
          })}

          {/* Tier 1 node */}
          <g onClick={() => setSel({ kind: 'cluster', id: cluster.cluster_id, data: cluster })}
            className="cursor-pointer">
            <circle cx={W / 2} cy={BAND.one} r="42" fill={`url(#glow-${slot})`} />
            <circle cx={W / 2} cy={BAND.one} r="16"
              fill={tint(isSel('cluster', cluster.cluster_id) ? 0.5 : 0.25)}
              stroke={tint(1)} strokeWidth={isSel('cluster', cluster.cluster_id) ? 2.5 : 1.5} />
            <text x={W / 2} y={BAND.one + 3.5} textAnchor="middle"
              className="pointer-events-none select-none tabular-nums"
              style={{ fontSize: 10, fontWeight: 700, fill: 'rgb(var(--ink))' }}>
              {myTurns.length}
            </text>
          </g>

          {/* Tier 2 nodes: one per turn, in time order */}
          {myTurns.map((t) => {
            const x = turnX(t)
            const on = isSel('turn', t.turn_id)
            const lit = hi.has(t.turn_id)
            return (
              <g key={`t-${t.turn_id}`} className="cursor-pointer"
                onClick={() => setSel({ kind: 'turn', id: t.turn_id, data: t })}>
                {lit && <circle cx={x} cy={BAND.two} r="17" fill="none"
                  stroke="rgb(var(--accent))" strokeWidth="1.2" strokeDasharray="2 2" />}
                <rect x={x - 12} y={BAND.two - 12} width="24" height="24" rx="6"
                  fill={tint(on ? 0.55 : 0.2)}
                  stroke={on ? 'rgb(var(--ink))' : tint(0.9)} strokeWidth={on ? 2 : 1.2} />
                <text x={x} y={BAND.two + 3.5} textAnchor="middle"
                  className="pointer-events-none select-none tabular-nums"
                  style={{ fontSize: 9, fontWeight: 600, fill: 'rgb(var(--ink))' }}>
                  {t.turn_id}
                </text>
              </g>
            )
          })}

          {/* Tier 3 nodes: one diamond per stored tool output */}
          {myArts.map((a, i) => {
            const x = artX(a, i), y = BAND.three
            const on = isSel('artifact', a.artifact_id)
            const lit = hi.has(a.turn_id)
            return (
              <g key={`a-${a.artifact_id}`} className="cursor-pointer"
                onClick={() => setSel({ kind: 'artifact', id: a.artifact_id, data: a })}>
                {lit && <circle cx={x} cy={y} r="15" fill="none"
                  stroke="rgb(var(--accent))" strokeWidth="1.2" strokeDasharray="2 2" />}
                <rect x={x - 8} y={y - 8} width="16" height="16" rx="2"
                  transform={`rotate(45 ${x} ${y})`}
                  fill={tint(on ? 0.6 : 0.22)}
                  stroke={on ? 'rgb(var(--ink))' : tint(0.9)} strokeWidth={on ? 2 : 1.2} />
                <text x={x} y={y + 25} textAnchor="middle"
                  className="pointer-events-none select-none tabular-nums"
                  style={{ fontSize: 8, fill: 'rgb(var(--muted))' }}>
                  {a.row_count ?? 0}
                </text>
              </g>
            )
          })}
        </svg>
      </div>

      {/* detail for the selected node */}
      <div className="flex-1 min-h-0 overflow-y-auto border-t border-line mx-3 mt-2 pt-2 pb-3">
        <NodeDetail node={sel} tint={tint} onJump={onJump} drawSeq={drawSeq} />
      </div>
    </div>
  )
}
