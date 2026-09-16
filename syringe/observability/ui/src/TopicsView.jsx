import React from 'react'
import { Eyebrow, Empty } from './components'
import { ClusterCanvas, TurnScrubber, clusterColor } from './ClusterCanvas'
import { TierSandwich } from './TierSandwich'
import { ClusterSnapshot } from './ClusterSnapshot'
import { api } from './api'

// ---------------------------------------------------------------------------
// The demo's hero screen. Three things on one page:
//
//   left    the bubble canvas + turn scrubber -- topic structure forming
//   right   the drill-down into whatever bubble is selected
//   bottom  a retrieval picker: choose any draw and see which topics it routed
//           to, which turns it pulled, and the exact context it handed the agent
//
// The point of putting retrieval next to the canvas is that it closes the loop:
// the bubbles are not decoration, they are the index the retrieval actually
// used, and selecting a draw lights up the ones it touched.
// ---------------------------------------------------------------------------

/**
 * The retrieval picker. Choosing one is what drives the graph: it scrubs to that
 * moment and marks the nodes that retrieval touched. The readout of query,
 * resolved form and assembled dose deliberately lives in the inject & draw tab
 * instead -- showing it twice makes a viewer wonder which one is authoritative.
 */
function DrawPicker({ draws, selected, onSelect, onOpen }) {
  const d = draws.find((x) => x.seq === selected)
  return (
    <div className="space-y-1.5">
      <div className="flex items-center gap-2 flex-wrap">
        <Eyebrow>Retrievals</Eyebrow>
        <div className="flex items-center gap-1 flex-wrap">
          {draws.map((x) => {
            const ids = x.referenced_turn_ids || []
            const far = ids.length && x.at_turn_count - Math.min(...ids) >= 10
            return (
              <button key={x.seq} onClick={() => onSelect(x.seq)}
                title={`turn ${x.at_turn_count}: ${x.query}`}
                className={`text-[10px] mono px-1.5 py-0.5 rounded border transition-colors
                  ${x.seq === selected
                    ? 'bg-accent/20 text-accent border-accent/50'
                    : far ? 'border-accent/30 text-muted hover:text-ink'
                          : 'border-line text-muted hover:text-ink'}`}>
                {x.at_turn_count}{far ? '\u21a9' : ''}
              </button>
            )
          })}
        </div>
        <span className="text-[10px] text-muted ml-auto">↩ reaches back ≥10 turns</span>
      </div>

      {d && (
        <button onClick={() => onOpen?.(d.seq)}
          className="w-full text-left flex items-baseline gap-2 px-2 py-1.5 rounded
            border border-line hover:border-accent/50 transition-colors group">
          <span className="text-[12px] text-ink truncate">“{d.query}”</span>
          <span className="text-[10px] mono text-muted tabular-nums shrink-0 ml-auto">
            {(d.referenced_turn_ids || []).length} turns · {d.total_tokens} tokens
          </span>
          <span className="text-[10px] mono text-muted group-hover:text-accent shrink-0">
            open →
          </span>
        </button>
      )}
    </div>
  )
}

export function TopicsView({ sessionId, bundle, onJump }) {
  const totalTurns = bundle.session?.n_turns || bundle.turns.length
  const [turnCount, setTurnCount] = React.useState(totalTurns)
  const [selCluster, setSelCluster] = React.useState(null)
  const [selDraw, setSelDraw] = React.useState(null)
  const [snap, setSnap] = React.useState(null)
  // The written cluster summaries, as an optional side panel. They are the
  // routing descriptions the router actually reads, so they belong in the
  // graph tab -- but they are long, so they are off by default.
  const [showSummaries, setShowSummaries] = React.useState(false)
  const [order, setOrder] = React.useState([])

  const draws = React.useMemo(
    () => (bundle.draws || []).slice().sort((a, b) => a.at_turn_count - b.at_turn_count),
    [bundle.draws])

  // Snapshot at the scrubbed point drives the drill panel; the final snapshot
  // fixes colour slots so a topic keeps its hue while scrubbing.
  React.useEffect(() => {
    let live = true
    api.snapshotAt(sessionId, turnCount)
      .then((s) => { if (live) setSnap(s) }).catch(() => { if (live) setSnap(null) })
    return () => { live = false }
  }, [sessionId, turnCount])

  React.useEffect(() => {
    let live = true
    setSelCluster(null); setSelDraw(null); setTurnCount(totalTurns)
    api.snapshotAt(sessionId, totalTurns)
      .then((s) => {
        if (!live) return
        const cs = s?.clusters || []
        setOrder(cs.map((c) => c.cluster_id))
        setSelCluster(null)   // land on the canvas; a click zooms in
      })
      .catch(() => { if (live) setOrder([]) })
    return () => { live = false }
  }, [sessionId, totalTurns])

  // Open on the retrieval that reaches furthest back -- the one that shows why
  // a topic index exists at all.
  React.useEffect(() => {
    if (selDraw !== null || !draws.length) return
    const reach = (d) => {
      const ids = d.referenced_turn_ids || []
      return ids.length ? d.at_turn_count - Math.min(...ids) : -1
    }
    const best = draws.reduce((a, b) => (reach(b) > reach(a) ? b : a), draws[0])
    if (reach(best) > 0) setSelDraw(best.seq)
  }, [draws, selDraw])

  const draw = draws.find((x) => x.seq === selDraw)
  // A selected retrieval highlights the turns it pulled, in both the canvas
  // (dashed halo on the routed topics) and the drill list.
  const highlight = draw?.referenced_turn_ids || []

  const clusters = snap?.clusters || []
  const cluster = clusters.find((c) => c.cluster_id === selCluster)
  const slot = Math.max(0, order.indexOf(selCluster))

  // Selecting a retrieval also jumps the scrubber to that moment, so the canvas
  // shows the topic structure as it stood when that retrieval ran.
  const pickDraw = (seq) => {
    setSelDraw(seq)
    const d = draws.find((x) => x.seq === seq)
    if (d) setTurnCount(d.at_turn_count)
  }

  return (
    <div className="flex-1 flex min-h-0">
      <div className="flex-1 min-w-0 overflow-y-auto">
        {/* One view at a time: the canvas of topics, or one topic's sandwich.
            Clicking a bubble zooms in; the sandwich's back button zooms out. */}
        <div className="min-h-0">
          {cluster ? (
            <div key={cluster.cluster_id} className="tier-zoom">
              <TierSandwich
                cluster={cluster} slot={slot} turns={bundle.turns}
                artifacts={bundle.artifacts} highlight={highlight}
                onBack={() => setSelCluster(null)}
                onJump={onJump} drawSeq={selDraw} />
            </div>
          ) : (
            <div className="max-w-3xl mx-auto">
              <ClusterCanvas
                sessionId={sessionId} turnCount={turnCount} totalTurns={totalTurns}
                selected={selCluster} onSelect={setSelCluster}
                highlight={draw ? highlight : []} />
              <TurnScrubber turnCount={turnCount} totalTurns={totalTurns}
                onChange={setTurnCount} />
              <div className="px-3 pb-3 flex flex-wrap gap-1.5 justify-center">
                {clusters.map((c) => {
                  const i = Math.max(0, order.indexOf(c.cluster_id))
                  return (
                    <button key={c.cluster_id} onClick={() => setSelCluster(c.cluster_id)}
                      className="flex items-center gap-1.5 text-[10px] px-1.5 py-0.5 rounded
                        border border-line text-muted hover:text-ink hover:border-accent/40
                        transition-colors">
                      <span className="w-2 h-2 rounded-full shrink-0"
                        style={{ background: clusterColor(i, { l: 55 }) }} />
                      <span className="truncate max-w-[130px]">{c.label || 'topic'}</span>
                      <span className="mono tabular-nums opacity-70">
                        {(c.turn_ids || []).length}
                      </span>
                    </button>
                  )
                })}
              </div>
            </div>
          )}
        </div>

        <div className="border-t border-line p-3">
          <DrawPicker draws={draws} selected={selDraw} onSelect={pickDraw}
            onOpen={(seq) => onJump?.('draw', seq)} />
        </div>
      </div>

      {/* Optional: the written cluster summaries, which is what the router reads. */}
      {showSummaries && (
        <div className="w-80 border-l border-line shrink-0 overflow-y-auto bg-ground">
          <ClusterSnapshot sessionId={sessionId} turnCount={turnCount} />
        </div>
      )}
      <button onClick={() => setShowSummaries((v) => !v)}
        title="Cluster summaries: what the router reads when it decides where to look"
        className={`shrink-0 w-6 border-l border-line text-[10px] mono transition-colors
          ${showSummaries ? 'text-accent bg-accent/5' : 'text-muted hover:text-ink'}`}>
        <span style={{ writingMode: 'vertical-rl' }}>
          {showSummaries ? 'hide summaries' : 'cluster summaries'}
        </span>
      </button>
    </div>
  )
}
