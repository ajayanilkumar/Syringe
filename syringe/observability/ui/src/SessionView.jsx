import React from 'react'
import { api } from './api'
import { Eyebrow, Id, Pill, KV, Panel, Score, Pre, Empty } from './components'
import { ClusterSnapshot } from './ClusterSnapshot'

// Merge turns + draws into one chronological timeline. Turns carry turn_id;
// draws happen "at" a turn_count. We interleave: after turn N, any draws whose
// at_turn_count == N+1 (drawn against N+... turns) — but simplest is to show
// turns in order and draws in their seq, as two labeled event kinds.
function buildTimeline(turns, draws) {
  const events = []
  for (const t of turns) events.push({ kind: 'turn', key: `t${t.turn_id}`, order: t.turn_id, data: t })
  for (const d of draws) events.push({ kind: 'draw', key: `d${d.seq}`, order: d.at_turn_count - 0.5 + d.seq * 0.001, data: d })
  return events.sort((a, b) => a.order - b.order)
}

function TimelineItem({ ev, active, onClick }) {
  const isTurn = ev.kind === 'turn'
  const d = ev.data
  return (
    <button onClick={onClick}
      className={`w-full text-left px-3 py-2 rounded-md border transition-colors
        ${active ? 'border-accent bg-accent/10' : 'border-line hover:bg-raised'}`}>
      <div className="flex items-center gap-2">
        <span className={`eyebrow ${isTurn ? 'text-accent' : 'text-muted'}`}>
          {isTurn ? `Ingest · Turn ${d.turn_id}` : `Draw · #${d.seq}`}
        </span>
        {isTurn && d.cluster_id &&
          <Id dim>{d.cluster_id}</Id>}
        {!isTurn &&
          <span className="text-[10px] text-muted mono tabular-nums ml-auto">
            {d.total_tokens ?? 0} tok
          </span>}
      </div>
      <div className="text-[13px] text-ink mt-1 line-clamp-2">
        {isTurn ? (d.user_query || '—') : (d.query || '—')}
      </div>
    </button>
  )
}

// ---- detail: an INGEST turn ----
function TurnDetail({ turn }) {
  return (
    <div className="space-y-3">
      <Panel eyebrow="Tier 2 · TurnNode" title={`Turn ${turn.turn_id}`}
        right={turn.cluster_id && <Id>{turn.cluster_id}</Id>}>
        <KV rows={[
          ['user_query', turn.user_query],
          ['resolved_text', turn.resolved_text],
          ['agent_response', turn.agent_response],
          ['event_date', turn.event_date],
          ['token_count', turn.token_count],
        ]} />
      </Panel>

      <Panel eyebrow="Summary" title="turn_summary">
        <p className="text-[13px] text-ink leading-relaxed">{turn.turn_summary || <span className="text-muted">—</span>}</p>
      </Panel>

      {(turn.entities?.length || turn.keyphrases?.length || turn.resources?.length) ? (
        <Panel eyebrow="Metadata" title="Entities · Keyphrases · Resources">
          <div className="space-y-2">
            <TagRow label="entities" tags={turn.entities} />
            <TagRow label="keyphrases" tags={turn.keyphrases} />
            <TagRow label="resources" tags={turn.resources} />
          </div>
        </Panel>
      ) : null}

      {turn.tool_calls?.length ? (
        <Panel eyebrow="Tier 3 · Tools" title="Tool calls">
          <div className="space-y-2">
            {turn.tool_calls.map((tc, i) => (
              <div key={i} className="border border-line rounded-md p-2">
                <div className="flex items-center gap-2">
                  <Id>{tc.tool_name}</Id>
                  {tc.artifact_id && <span className="text-[10px] text-accent mono">→ {tc.artifact_id}</span>}
                </div>
                {tc.result_summary && <div className="text-[12px] text-muted mt-1 mono">{tc.result_summary}</div>}
              </div>
            ))}
          </div>
        </Panel>
      ) : null}

      {turn.messages?.length ? (
        <Panel eyebrow="Source of truth" title="Exchange (messages)">
          <div className="space-y-1.5">
            {turn.messages.map((m, i) => (
              <div key={i} className="flex gap-2 text-[13px]">
                <span className={`eyebrow w-16 shrink-0 pt-0.5
                  ${m.role === 'user' ? 'text-accent' : m.role === 'tool' ? 'text-warn' : 'text-muted'}`}>
                  {m.role}
                </span>
                <span className="text-ink break-words">{m.content}</span>
              </div>
            ))}
          </div>
        </Panel>
      ) : null}
    </div>
  )
}

const TagRow = ({ label, tags }) => (!tags || !tags.length) ? null : (
  <div className="flex items-baseline gap-2">
    <span className="eyebrow w-20 shrink-0">{label}</span>
    <div className="flex flex-wrap gap-1">
      {tags.map((t, i) => (
        <span key={i} className="text-[11px] mono px-1.5 py-0.5 rounded bg-raised text-ink border border-line">{t}</span>
      ))}
    </div>
  </div>
)

// ---- detail: a DRAW (dose + route + cascade trace) ----
function DrawDetail({ draw }) {
  return (
    <div className="space-y-3">
      <Panel eyebrow="Read path · draw()" title={`Draw #${draw.seq}`}
        right={<span className="mono text-[11px] text-muted tabular-nums">{draw.total_tokens ?? 0} tokens</span>}>
        <KV rows={[
          ['query', draw.query],
          ['resolved_query', draw.resolved_query],
          ['routed_via', draw.routed_via],
          ['routed_clusters', (draw.routed_clusters || []).join(', ')],
          ['used_memory', String(!!draw.used_memory)],
          ['referenced_turns', (draw.referenced_turn_ids || []).join(', ')],
        ]} />
        {draw.query_entities?.length ? (
          <div className="mt-2"><TagRow label="query_entities" tags={draw.query_entities} /></div>
        ) : null}
        {draw.reasoning && (
          <p className="text-[12px] text-muted mt-2 leading-relaxed italic">{draw.reasoning}</p>
        )}
      </Panel>

      {draw.scored_turns?.length ? (
        <Panel eyebrow="Ranking" title="Scored turns (best first)">
          <div className="space-y-1.5">
            {draw.scored_turns.map((st) => (
              <div key={st.turn_id} className="flex items-center gap-3">
                <Id dim>turn {st.turn_id}</Id>
                {st.cluster_id && <span className="text-[10px] text-muted mono">{st.cluster_id}</span>}
                <div className="ml-auto"><Score value={st.score} /></div>
              </div>
            ))}
          </div>
        </Panel>
      ) : null}

      {draw.cascade_trace && Object.keys(draw.cascade_trace).length ? (
        <Panel eyebrow="Cascade" title="Per-layer reasoning">
          <div className="space-y-2">
            {Object.entries(draw.cascade_trace).map(([layer, reason]) => (
              <div key={layer}>
                <Eyebrow>{layer}</Eyebrow>
                <p className="text-[12px] text-ink mono leading-relaxed">{reason}</p>
              </div>
            ))}
          </div>
        </Panel>
      ) : null}

      <Panel eyebrow="Output" title="Dose (assembled context)">
        {draw.dose_text
          ? <Pre>{draw.dose_text}</Pre>
          : <Empty>Empty dose — self-contained turn.</Empty>}
      </Panel>
    </div>
  )
}

export function SessionView({ sessionId, onDeleted }) {
  const [bundle, setBundle] = React.useState(null)
  const [sel, setSel] = React.useState(null)

  React.useEffect(() => {
    setBundle(null); setSel(null)
    api.full(sessionId).then(setBundle).catch(() => setBundle({ error: true }))
  }, [sessionId])

  const timeline = React.useMemo(
    () => bundle && !bundle.error ? buildTimeline(bundle.turns, bundle.draws) : [],
    [bundle])

  React.useEffect(() => {
    if (timeline.length && !sel) setSel(timeline[timeline.length - 1].key)
  }, [timeline, sel])

  if (!bundle) return <Empty>Loading session…</Empty>
  if (bundle.error) return <Empty>Failed to load session.</Empty>

  const active = timeline.find((e) => e.key === sel)
  // the point in the session this event corresponds to (for the cluster snapshot)
  const atTurnCount = active
    ? (active.kind === 'turn' ? active.data.turn_id + 1 : active.data.at_turn_count)
    : bundle.session.n_turns

  return (
    <div className="h-full flex min-w-0">
      {/* timeline column */}
      <div className="w-80 border-r border-line flex flex-col shrink-0 bg-ground">
        <div className="px-3 py-2 border-b border-line flex items-center justify-between">
          <div>
            <Eyebrow>{bundle.session.label || 'Session'}</Eyebrow>
            <div className="mt-0.5"><Id dim>{sessionId}</Id></div>
          </div>
          <button onClick={() => { if (confirm('Delete this run?')) api.del(sessionId).then(onDeleted) }}
            className="text-[10px] text-muted hover:text-crit mono">delete</button>
        </div>
        <div className="overflow-y-auto flex-1 p-2 space-y-1.5">
          {timeline.length === 0 && <Empty>No events.</Empty>}
          {timeline.map((ev) => (
            <TimelineItem key={ev.key} ev={ev} active={ev.key === sel} onClick={() => setSel(ev.key)} />
          ))}
        </div>
      </div>

      {/* detail column */}
      <div className="flex-1 min-w-0 overflow-y-auto p-4">
        {active
          ? (active.kind === 'turn' ? <TurnDetail turn={active.data} /> : <DrawDetail draw={active.data} />)
          : <Empty>Select an event.</Empty>}
      </div>

      {/* cluster snapshot column — state AT this point in the session */}
      <div className="w-80 border-l border-line shrink-0 overflow-y-auto bg-ground">
        <ClusterSnapshot sessionId={sessionId} turnCount={atTurnCount} />
      </div>
    </div>
  )
}
