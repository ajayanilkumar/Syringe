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
 * Slot + label for every cluster in a session, from the FINAL snapshot.
 *
 * Slot is what fixes a topic's hue, so anything that wants to render a cluster
 * in its own colour needs the same assignment the canvas uses — otherwise the
 * timeline would tint a topic differently from the graph and the colour would
 * stop meaning identity. One definition, shared by both.
 */
export function useClusterSlots(sessionId, totalTurns) {
  const [clusters, setClusters] = React.useState([])
  React.useEffect(() => {
    let live = true
    api.snapshotAt(sessionId, totalTurns || 9999)
      .then((s) => { if (live) setClusters(s?.clusters || []) })
      .catch(() => { if (live) setClusters([]) })
    return () => { live = false }
  }, [sessionId, totalTurns])
  return React.useMemo(() => {
    const slotOf = new Map(), labelOf = new Map()
    clusters.forEach((c, i) => {
      slotOf.set(c.cluster_id, i)
      if (c.label) labelOf.set(c.cluster_id, c.label)
    })
    return { slotOf, labelOf }
  }, [clusters])
}

/**
 * A cluster rendered in its own topic colour. `cluster_0` tells a reader
 * nothing; the label and the hue are what make a topic recognisable, and the
 * hue is what lets the timeline and the graph read as one system.
 *
 * Renders as a button only when given onClick — several call sites sit inside
 * an enclosing button, where a nested one would be invalid markup.
 */
export function TopicChip({ clusterId, slot, label, onClick, className = '' }) {
  const known = slot != null
  const tint = known ? clusterColor(slot, { l: 62 }) : null
  const Tag = onClick ? 'button' : 'span'
  return (
    <Tag
      {...(onClick ? { onClick, title: `Show “${label || clusterId}” in the graph` } : {})}
      style={known ? {
        color: tint,
        borderColor: clusterColor(slot, { l: 62, a: 0.45 }),
        background: clusterColor(slot, { l: 52, a: 0.12 }),
      } : undefined}
      className={`inline-flex items-center gap-1 text-[10px] mono px-1.5 py-0.5 rounded border
        max-w-[13rem] ${known ? '' : 'text-muted border-line'}
        ${onClick ? 'cursor-pointer hover:brightness-125 transition-[filter]' : ''} ${className}`}>
      <span className="w-1.5 h-1.5 rounded-full shrink-0"
        style={known ? { background: tint } : undefined} />
      <span className="truncate">{label || clusterId}</span>
    </Tag>
  )
}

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
  const [loading, setLoading] = React.useState(true)
  // Slot assignment comes from the FINAL snapshot, so a cluster's position never
  // moves as earlier turns are scrubbed. Shared with the timeline, so a topic
  // carries one hue across the whole app.
  const { slotOf: baseSlots } = useClusterSlots(sessionId, totalTurns)

  // Dragging stores an OFFSET from the cluster's slot, never an absolute
  // position. The spiral slot stays the source of truth, so a bubble you moved
  // is still in the same relative place at turn 5 as at turn 39 — the stability
  // the whole canvas is built around survives being rearranged by hand.
  const [offsets, setOffsets] = React.useState({})
  const [dragId, setDragId] = React.useState(null)
  const svgRef = React.useRef(null)
  const dragRef = React.useRef(null)
  const movedRef = React.useRef(0)

  React.useEffect(() => { setOffsets({}); setDragId(null) }, [sessionId])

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
    const m = new Map(baseSlots)
    clusters.forEach((c) => { if (!m.has(c.cluster_id)) m.set(c.cluster_id, m.size) })
    return m
  }, [baseSlots, clusters])

  const nSlots = Math.max(slotOf.size, 1)
  const positions = React.useMemo(() => slotPositions(nSlots), [nSlots])

  const W = 460, H = 320
  const sizes = clusters.map((c) => (c.turn_ids || []).length)
  const maxSize = Math.max(1, ...sizes)
  const hi = new Set(highlight)

  // Pointer px -> viewBox units. The viewBox aspect matches the rendered box
  // (height is auto), so a single uniform ratio is exact — no CTM needed.
  const toUser = (e) => {
    const rect = svgRef.current.getBoundingClientRect()
    const k = W / (rect.width || 1)
    return { x: (e.clientX - rect.left) * k, y: (e.clientY - rect.top) * k }
  }

  const startDrag = (e, id) => {
    if (e.button != null && e.button !== 0) return
    e.preventDefault()
    try { e.currentTarget.setPointerCapture(e.pointerId) } catch {}
    const pt = toUser(e)
    const cur = offsets[id] || { dx: 0, dy: 0 }
    dragRef.current = { id, x0: pt.x, y0: pt.y, dx0: cur.dx, dy0: cur.dy }
    movedRef.current = 0
    setDragId(id)
  }

  const onDragMove = (e) => {
    const d = dragRef.current
    if (!d) return
    const pt = toUser(e)
    const mx = pt.x - d.x0, my = pt.y - d.y0
    movedRef.current = Math.max(movedRef.current, Math.abs(mx) + Math.abs(my))
    setOffsets((o) => ({ ...o, [d.id]: { dx: d.dx0 + mx, dy: d.dy0 + my } }))
  }

  const endDrag = (e) => {
    if (!dragRef.current) return
    try { e.currentTarget.releasePointerCapture(e.pointerId) } catch {}
    dragRef.current = null
    setDragId(null)
  }

  // A drag ends in a click event. Selecting the cluster you just dragged (and
  // so opening its drill-down) would make the graph unusable to rearrange.
  const clickIfNotDragged = (id) => () => {
    if (movedRef.current > 3) return
    onSelect?.(id)
  }

  const moved = Object.keys(offsets).length > 0

  return (
    <div className="p-3">
      <div className="flex items-center justify-between mb-2">
        <Eyebrow>Tier 1 · Topic clusters</Eyebrow>
        <div className="flex items-center gap-2">
          {/* Only offered once the layout has actually been disturbed — the
              spiral is the canonical arrangement and this puts it back. */}
          {moved && (
            <button onClick={() => setOffsets({})}
              className="text-[10px] mono text-muted hover:text-ink border border-line
                rounded px-1.5 py-0.5 transition-colors"
              title="Return every topic to its slot">
              ↺ reset
            </button>
          )}
          <span className="text-[10px] text-muted mono tabular-nums">
            {clusters.length} topic{clusters.length === 1 ? '' : 's'} · after {turnCount} turn
            {turnCount === 1 ? '' : 's'}
          </span>
        </div>
      </div>

      {loading && !clusters.length && <Empty>…</Empty>}
      {!loading && !clusters.length && <Empty>No clusters yet.</Empty>}

      {clusters.length > 0 && (
        <svg ref={svgRef} viewBox={`0 0 ${W} ${H}`} className="w-full" role="img"
          style={{ touchAction: 'none' }}
          onPointerMove={onDragMove} onPointerUp={endDrag} onPointerCancel={endDrag}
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
            const off = offsets[c.cluster_id] || { dx: 0, dy: 0 }
            // Clamped at render rather than on drop, so a bubble stays on canvas
            // even when a later turn grows its radius past the edge.
            const cx = Math.min(W - r, Math.max(r, p.x * W + off.dx))
            const cy = Math.min(H - r, Math.max(r, p.y * H + off.dy))
            const isDragging = dragId === c.cluster_id
            return (
              <g key={c.cluster_id}
                onPointerDown={(e) => startDrag(e, c.cluster_id)}
                onClick={clickIfNotDragged(c.cluster_id)}
                className={isDragging ? 'cursor-grabbing' : 'cursor-grab'}
                style={{ transition: 'opacity 200ms' }}>
              {/* Inner group carries the idle float so it composes with the
                  drag offset above instead of fighting it for the transform.
                  Paused while held, or the bubble squirms under the cursor. */}
              <g style={{
                transformBox: 'view-box',
                transformOrigin: `${cx}px ${cy}px`,
                animation: `cluster-float ${7 + (slot % 5) * 0.9}s ease-in-out infinite`,
                animationDelay: `-${((slot * 1.7) % 6).toFixed(2)}s`,
                animationPlayState: isDragging ? 'paused' : 'running',
              }}>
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
