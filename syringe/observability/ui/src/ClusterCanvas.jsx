import React from 'react'
import { api } from './api'
import { Eyebrow, Empty } from './components'

// ---------------------------------------------------------------------------
// The live cluster builder: Tier-1 topic clusters as bubbles that grow as turns
// arrive. Scrub the turn counter and watch the session's topic structure form.
//
// Two design constraints drove this, both learned from watching real sessions:
//
//  1. POSITIONS MUST BE STABLE ACROSS SCRUBBING. A force simulation re-solves
//     every frame, so bubbles jump and the growth reads as noise instead of
//     structure. Instead each cluster is assigned a fixed slot from a
//     deterministic golden-angle spiral, keyed on its id, computed once from the
//     FINAL snapshot. A cluster therefore appears at the same place at turn 5 as
//     at turn 39 -- only its radius changes. That is what makes growth legible.
//
//  2. COLOUR IS TOPIC IDENTITY. The same cluster keeps its hue across the whole
//     scrub, so the eye can track "the SQL-geography topic" as it accretes
//     turns. Hues are picked from a fixed wheel by slot index, not hashed, so
//     adjacent clusters never collide.
//
// Deliberately no d3/viz dependency: for 4-9 circles the layout is ~20 lines,
// and hand-rolling it keeps the build offline-installable for a conference booth.
// ---------------------------------------------------------------------------

// Distinguishable hues on both the light and dark console surfaces. Chosen to
// stay apart at small size and to avoid the red reserved for error states.
const HUES = [174, 262, 32, 210, 320, 96, 14, 190, 286, 52]

export const clusterHue = (slot) => HUES[slot % HUES.length]

/** A cluster's colour at a given lightness/alpha, as an hsl string. */
export const clusterColor = (slot, { l = 55, s = 70, a = 1 } = {}) =>
  `hsl(${clusterHue(slot)} ${s}% ${l}% / ${a})`

/**
 * Deterministic slot positions on a golden-angle spiral, normalised into the
 * unit box. Stable for a given cluster count and ordering.
 */
function slotPositions(n) {
  if (n === 1) return [{ x: 0.5, y: 0.5 }]
  const GOLDEN = Math.PI * (3 - Math.sqrt(5))
  const pts = []
  for (let i = 0; i < n; i++) {
    // sqrt spacing fills the disc evenly rather than crowding the centre
    const r = Math.sqrt((i + 0.55) / n) * 0.46
    const a = i * GOLDEN
    pts.push({ x: 0.5 + r * Math.cos(a), y: 0.5 + r * Math.sin(a) })
  }
  return pts
}

// Cluster labels are auto-generated from the first turn, so they arrive as
// question fragments ("How Many Models Does"). Strip the interrogative opener
// so the bubble reads as a TOPIC ("Models Does" -> the noun carries meaning),
// and drop filler that wastes the small space inside a circle.
const STOP_OPENERS = /^(sql\s+)?(how many|what|which|can you list how|can you|list|show me|who|where|when|are|is|do|does)\s+/i

function topicLabel(label) {
  if (!label) return 'topic'
  let t = label.trim()
  const stripped = t.replace(STOP_OPENERS, '').trim()
  // Only use the stripped form if something meaningful survives.
  if (stripped.length >= 4) t = stripped
  return t.charAt(0).toUpperCase() + t.slice(1)
}

/**
 * Wrap a label into at most `maxLines` lines that fit inside a circle of radius
 * r. Character budget is derived from the chord width at each line's offset, so
 * text never spills outside the bubble -- the thing that most cheapens a demo
 * screenshot.
 */
function fitLines(label, r, maxLines = 2, px = 10) {
  const t = topicLabel(label)
  const perChar = px * 0.55
  const budget = Math.max(4, Math.floor((1.5 * r) / perChar))
  const words = t.split(/\s+/)
  const lines = []
  let cur = ''
  for (const w of words) {
    const next = cur ? cur + ' ' + w : w
    if (next.length <= budget) { cur = next; continue }
    if (cur) lines.push(cur)
    cur = w
    if (lines.length === maxLines) break
  }
  if (cur && lines.length < maxLines) lines.push(cur)
  if (!lines.length) return [t.slice(0, budget)]
  // Truncate the final line if the label ran past the line budget.
  const used = lines.join(' ').length
  if (used < t.length) {
    const last = lines[lines.length - 1]
    lines[lines.length - 1] = last.slice(0, Math.max(3, budget - 1)) + '…'
  }
  return lines
}

/**
 * The bubble canvas.
 *
 * @param sessionId    session to render
 * @param turnCount    render cluster state as it was after this many turns
 * @param totalTurns   the session's full turn count (for slot stability)
 * @param selected     currently selected cluster id
 * @param onSelect     (clusterId) => void
 * @param highlight    turn ids to flag (e.g. the turns a draw pulled in)
 */
export function ClusterCanvas({
  sessionId, turnCount, totalTurns, selected, onSelect, highlight = [],
}) {
  const [snap, setSnap] = React.useState(null)
  const [order, setOrder] = React.useState([])   // cluster_id -> stable slot
  const [loading, setLoading] = React.useState(true)

  // Slot assignment comes from the FINAL snapshot, so a cluster's position never
  // moves as earlier turns are scrubbed. Fetched once per session.
  React.useEffect(() => {
    let live = true
    api.snapshotAt(sessionId, totalTurns || 9999)
      .then((s) => { if (live) setOrder((s?.clusters || []).map((c) => c.cluster_id)) })
      .catch(() => { if (live) setOrder([]) })
    return () => { live = false }
  }, [sessionId, totalTurns])

  React.useEffect(() => {
    let live = true
    setLoading(true)
    api.snapshotAt(sessionId, turnCount)
      .then((s) => { if (live) { setSnap(s); setLoading(false) } })
      .catch(() => { if (live) { setSnap(null); setLoading(false) } })
    return () => { live = false }
  }, [sessionId, turnCount])

  const clusters = snap?.clusters || []
  // Any cluster not yet in the final ordering (shouldn't happen, but a session
  // can be mid-write) is appended so it still renders.
  const slotOf = React.useMemo(() => {
    const m = new Map()
    order.forEach((id, i) => m.set(id, i))
    clusters.forEach((c) => { if (!m.has(c.cluster_id)) m.set(c.cluster_id, m.size) })
    return m
  }, [order, clusters])

  const nSlots = Math.max(slotOf.size, 1)
  const positions = React.useMemo(() => slotPositions(nSlots), [nSlots])

  const W = 460, H = 320
  const sizes = clusters.map((c) => (c.turn_ids || []).length)
  const maxSize = Math.max(1, ...sizes)
  const hi = new Set(highlight)

  return (
    <div className="p-3">
      <div className="flex items-center justify-between mb-2">
        <Eyebrow>Tier 1 · Topic clusters</Eyebrow>
        <span className="text-[10px] text-muted mono tabular-nums">
          {clusters.length} topic{clusters.length === 1 ? '' : 's'} · after {turnCount} turn
          {turnCount === 1 ? '' : 's'}
        </span>
      </div>

      {loading && !clusters.length && <Empty>…</Empty>}
      {!loading && !clusters.length && <Empty>No clusters yet.</Empty>}

      {clusters.length > 0 && (
        <svg viewBox={`0 0 ${W} ${H}`} className="w-full" role="img"
          aria-label={`${clusters.length} topic clusters after ${turnCount} turns`}>
          {clusters.map((c) => {
            const slot = slotOf.get(c.cluster_id) ?? 0
            const p = positions[slot] || { x: 0.5, y: 0.5 }
            const n = (c.turn_ids || []).length
            // Area-proportional so a 12-turn topic reads as bigger than a
            // 1-turn one without the big ones swallowing the canvas.
            const r = 20 + 28 * Math.sqrt(n / maxSize)
            const isSel = selected === c.cluster_id
            const touched = (c.turn_ids || []).some((t) => hi.has(t))
            const cx = p.x * W, cy = p.y * H
            return (
              <g key={c.cluster_id} onClick={() => onSelect?.(c.cluster_id)}
                className="cursor-pointer" style={{ transition: 'opacity 200ms' }}>
                {/* halo marks a cluster this draw actually routed to */}
                {touched && (
                  <circle cx={cx} cy={cy} r={r + 7}
                    fill="none" stroke={clusterColor(slot, { l: 60 })}
                    strokeWidth="1.5" strokeDasharray="3 3" opacity="0.9" />
                )}
                <circle
                  cx={cx} cy={cy} r={r}
                  fill={clusterColor(slot, { l: 52, a: isSel ? 0.42 : 0.22 })}
                  stroke={clusterColor(slot, { l: 62 })}
                  strokeWidth={isSel ? 2.5 : 1.5}
                  // r transitions so a topic visibly grows as turns land in it
                  style={{ transition: 'r 320ms cubic-bezier(.34,1.3,.64,1), fill 200ms' }}
                />
                {(() => {
                  const lines = fitLines(c.label, r)
                  // Centre the label block, then hang the turn count beneath it.
                  const top = cy - (lines.length - 1) * 5.5 - 1
                  return (
                    <>
                      {lines.map((ln, i) => (
                        <text key={i} x={cx} y={top + i * 11} textAnchor="middle"
                          className="pointer-events-none select-none"
                          style={{ fontSize: 10, fontWeight: 600, fill: 'rgb(var(--ink))' }}>
                          {ln}
                        </text>
                      ))}
                      <text x={cx} y={top + lines.length * 11 + 1} textAnchor="middle"
                        className="pointer-events-none select-none tabular-nums"
                        style={{ fontSize: 9, fill: 'rgb(var(--muted))' }}>
                        {n} turn{n === 1 ? '' : 's'}
                      </text>
                    </>
                  )
                })()}
              </g>
            )
          })}
        </svg>
      )}
    </div>
  )
}

/**
 * Play / pause / scrub control over the turn axis. Drives the canvas above and
 * is what turns a static graph into something an audience watches build.
 */
export function TurnScrubber({ turnCount, totalTurns, onChange }) {
  const [playing, setPlaying] = React.useState(false)

  React.useEffect(() => {
    if (!playing) return
    if (turnCount >= totalTurns) { setPlaying(false); return }
    const t = setTimeout(() => onChange(Math.min(totalTurns, turnCount + 1)), 420)
    return () => clearTimeout(t)
  }, [playing, turnCount, totalTurns, onChange])

  return (
    <div className="flex items-center gap-2 px-3 pb-3">
      <button
        onClick={() => {
          // Replaying from the end restarts, so the growth can be shown twice
          // without touching the slider.
          if (turnCount >= totalTurns) onChange(1)
          setPlaying((p) => !p)
        }}
        className="text-[11px] mono px-2 py-1 rounded border border-line text-muted
          hover:text-ink hover:border-accent/50 transition-colors shrink-0"
        title={playing ? 'Pause' : 'Watch the clusters form'}>
        {playing ? '❙❙ pause' : '▶ play'}
      </button>
      <input
        type="range" min={1} max={Math.max(1, totalTurns)} value={turnCount}
        onChange={(e) => { setPlaying(false); onChange(Number(e.target.value)) }}
        className="flex-1 accent-accent" aria-label="Turn" />
      <span className="text-[11px] mono text-muted tabular-nums shrink-0 w-14 text-right">
        {turnCount}/{totalTurns}
      </span>
    </div>
  )
}
