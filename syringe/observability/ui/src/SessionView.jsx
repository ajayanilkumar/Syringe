import React from 'react'
import { api } from './api'
import { Eyebrow, Id, Pill, KV, Panel, Section, useSections, Score, Pre, Empty } from './components'
import { TopicsView } from './TopicsView'
import { TraceView } from './TraceView'
import { PromptsView, CallsForOp } from './PromptsView'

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
function cell(v) {
  if (v === null || v === undefined) return <span className="text-muted">null</span>
  if (typeof v === 'object') return <span className="text-muted">{JSON.stringify(v)}</span>
  return String(v)
}

// Render tool-output data across benchmarks: SQL row-tuples ({rows}), a
// list-of-dicts (tau/appworld — table with named columns), or arbitrary JSON.
function DataTable({ raw }) {
  // 1. SQL shape: {sql, rows:[[...],...]}
  const sqlRows = raw && typeof raw === 'object' && !Array.isArray(raw) ? raw.rows : null
  if (Array.isArray(sqlRows) && sqlRows.length) {
    return (
      <div className="overflow-auto max-h-72">
        <table className="text-[11px] mono w-full">
          <tbody>
            {sqlRows.slice(0, 200).map((r, i) => (
              <tr key={i} className="border-b border-line/60">
                {(Array.isArray(r) ? r : [r]).map((c, j) => (
                  <td key={j} className="px-2 py-1 text-ink whitespace-nowrap tabular-nums">{cell(c)}</td>
                ))}
              </tr>
            ))}
          </tbody>
        </table>
        {sqlRows.length > 200 && <div className="text-[10px] text-muted px-2 py-1">+{sqlRows.length - 200} more</div>}
      </div>
    )
  }
  // 2. list-of-dicts (uniform-ish): render with column headers
  if (Array.isArray(raw) && raw.length && raw.every((x) => x && typeof x === 'object' && !Array.isArray(x))) {
    const cols = [...new Set(raw.flatMap((o) => Object.keys(o)))]
    return (
      <div className="overflow-auto max-h-72">
        <table className="text-[11px] mono w-full">
          <thead>
            <tr className="border-b border-line text-left">
              {cols.map((c) => <th key={c} className="px-2 py-1 text-muted font-semibold whitespace-nowrap">{c}</th>)}
            </tr>
          </thead>
          <tbody>
            {raw.slice(0, 200).map((o, i) => (
              <tr key={i} className="border-b border-line/60">
                {cols.map((c) => <td key={c} className="px-2 py-1 text-ink whitespace-nowrap tabular-nums">{cell(o[c])}</td>)}
              </tr>
            ))}
          </tbody>
        </table>
        {raw.length > 200 && <div className="text-[10px] text-muted px-2 py-1">+{raw.length - 200} more</div>}
      </div>
    )
  }
  // 3. anything else: pretty JSON / raw string
  return <Pre>{typeof raw === 'string' ? raw : JSON.stringify(raw, null, 2)}</Pre>
}

function ArtifactData({ art }) {
  const raw = art.raw_content
  return (
    <div className="border border-line rounded-md overflow-hidden">
      <div className="px-2.5 py-1.5 border-b border-line flex items-center justify-between gap-2 bg-raised">
        <div className="flex items-center gap-2 min-w-0">
          <Id>{art.tool_name || 'artifact'}</Id>
          <span className="text-[10px] text-muted mono">{art.artifact_type}</span>
        </div>
        <span className="text-[10px] text-muted mono tabular-nums shrink-0">
          {art.row_count != null ? `${art.row_count} rows` : ''}
        </span>
      </div>
      <DataTable raw={raw} />
    </div>
  )
}

function TurnDetail({ turn, artifacts, llmCalls, sections, toggleSection }) {
  const turnArtifacts = (artifacts || []).filter((a) => a.turn_id === turn.turn_id)
  const nMeta = (turn.entities?.length || 0) + (turn.keyphrases?.length || 0)
    + (turn.resources?.length || 0)
  return (
    <div className="space-y-3">
      <Section id="turn.node" open={sections['turn.node']} onToggle={toggleSection}
        eyebrow="Tier 2 · TurnNode" title={`Turn ${turn.turn_id}`}
        summary={turn.token_count != null ? `${turn.token_count} tokens` : null}
        right={turn.cluster_id && <Id>{turn.cluster_id}</Id>}>
        <KV rows={[
          ['user_query', turn.user_query],
          ['resolved_text', turn.resolved_text],
          ['agent_response', turn.agent_response],
          ['event_date', turn.event_date],
          ['token_count', turn.token_count],
        ]} />
      </Section>

      <Section id="turn.summary" open={sections['turn.summary']} onToggle={toggleSection}
        eyebrow="Summary" title="turn_summary">
        <p className="text-[13px] text-ink leading-relaxed">{turn.turn_summary || <span className="text-muted">—</span>}</p>
      </Section>

      {nMeta ? (
        <Section id="turn.metadata" open={sections['turn.metadata']} onToggle={toggleSection}
          eyebrow="Metadata" title="Entities · Keyphrases · Resources"
          summary={`${nMeta} tags`}>
          <div className="space-y-2">
            <TagRow label="entities" tags={turn.entities} />
            <TagRow label="keyphrases" tags={turn.keyphrases} />
            <TagRow label="resources" tags={turn.resources} />
          </div>
        </Section>
      ) : null}

      {turn.tool_calls?.length ? (
        <Section id="turn.tools" open={sections['turn.tools']} onToggle={toggleSection}
          eyebrow="Tier 3 · Tools" title="Tool calls"
          summary={`${turn.tool_calls.length} call${turn.tool_calls.length === 1 ? '' : 's'}`}>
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
        </Section>
      ) : null}

      {turnArtifacts.length ? (
        <Section id="turn.artifacts" open={sections['turn.artifacts']} onToggle={toggleSection}
          eyebrow="Tier 3 · Artifacts" title="Tool output data"
          summary={`${turnArtifacts.length} artifact${turnArtifacts.length === 1 ? '' : 's'}`}>
          <div className="space-y-2">
            {turnArtifacts.map((a) => <ArtifactData key={a.artifact_id} art={a} />)}
          </div>
        </Section>
      ) : null}

      {turn.messages?.length ? (
        <Section id="turn.exchange" open={sections['turn.exchange']} onToggle={toggleSection}
          eyebrow="Source of truth" title="Exchange (messages)"
          summary={`${turn.messages.length} messages`}>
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
        </Section>
      ) : null}

      <CallsForOp calls={llmCalls} opId={turn.op_id} sectionId="turn.prompts"
        sectionOpen={sections['turn.prompts']} onToggleSection={toggleSection} />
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
function DrawDetail({ draw, llmCalls, sections, toggleSection }) {
  const topScore = draw.scored_turns?.length
    ? Math.max(...draw.scored_turns.map((st) => st.score ?? 0)) : null
  return (
    <div className="space-y-3">
      <Section id="draw.readpath" open={sections['draw.readpath']} onToggle={toggleSection}
        eyebrow="Read path · draw()" title={`Draw #${draw.seq}`}
        summary={draw.routed_via}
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
      </Section>

      {draw.scored_turns?.length ? (
        <Section id="draw.ranking" open={sections['draw.ranking']} onToggle={toggleSection}
          eyebrow="Ranking" title="Scored turns (best first)"
          summary={`${draw.scored_turns.length} turns · top ${(topScore ?? 0).toFixed(2)}`}>
          <div className="space-y-1.5">
            {draw.scored_turns.map((st) => (
              <div key={st.turn_id} className="flex items-center gap-3">
                <Id dim>turn {st.turn_id}</Id>
                {st.cluster_id && <span className="text-[10px] text-muted mono">{st.cluster_id}</span>}
                <div className="ml-auto"><Score value={st.score} /></div>
              </div>
            ))}
          </div>
        </Section>
      ) : null}

      {draw.cascade_trace && Object.keys(draw.cascade_trace).length ? (
        <Section id="draw.cascade" open={sections['draw.cascade']} onToggle={toggleSection}
          eyebrow="Cascade" title="Per-layer reasoning"
          summary={`${Object.keys(draw.cascade_trace).length} layers`}>
          <div className="space-y-2">
            {Object.entries(draw.cascade_trace).map(([layer, reason]) => (
              <div key={layer}>
                <Eyebrow>{layer}</Eyebrow>
                <p className="text-[12px] text-ink mono leading-relaxed">{reason}</p>
              </div>
            ))}
          </div>
        </Section>
      ) : null}

      <CallsForOp calls={llmCalls} opId={draw.op_id} sectionId="draw.prompts"
        sectionOpen={sections['draw.prompts']} onToggleSection={toggleSection} />

      <Section id="draw.dose" open={sections['draw.dose']} onToggle={toggleSection}
        eyebrow="Output" title="Dose (assembled context)"
        summary={draw.dose_text ? `${draw.dose_text.length.toLocaleString()} chars` : 'empty'}>
        {draw.dose_text
          ? <Pre>{draw.dose_text}</Pre>
          : <Empty>Empty dose — self-contained turn.</Empty>}
      </Section>
    </div>
  )
}

// ---- baseline sessions: no turns/draws, only agent_exchange spans (see
// syringe.observability.trace.emit_agent_exchange). Every baseline harness
// (cosql/tau2/convmem/taubench/appworld) emits payload_input/payload_output
// on this span plus a few benchmark-specific extra fields -- render those
// generically rather than assuming Syringe's turn/draw shape. ----
function isBaselineSession(bundle) {
  return (!bundle.turns || !bundle.turns.length) &&
         (!bundle.draws || !bundle.draws.length) &&
         bundle.spans && bundle.spans.length > 0
}

function exchangeSpans(spans) {
  return (spans || []).filter((s) => s.name === 'agent_exchange')
    .sort((a, b) => (a.start_ts ?? 0) - (b.start_ts ?? 0))
}

// fields carried on an agent_exchange span beyond the payload itself --
// benchmark-specific (turn_index, question, n_messages, ...), shown as a
// compact KV strip so nothing is hidden even though we don't special-case
// each baseline's field names.
function ExchangeExtraFields({ span }) {
  const skip = new Set(['benchmark', 'payload_input', 'payload_output'])
  const rows = Object.entries(span.fields || {}).filter(([k]) => !skip.has(k))
  if (!rows.length) return null
  return <KV rows={rows} />
}

function BaselineExchangeDetail({ span, index }) {
  return (
    <div className="space-y-3">
      <Panel eyebrow={`Baseline · ${span.fields?.benchmark || 'exchange'}`}
        title={`Exchange #${index + 1}`}
        right={<span className="mono text-[11px] text-muted tabular-nums">
          {span.duration_ms != null ? `${span.duration_ms.toFixed(0)}ms` : ''}
        </span>}>
        {span.status !== 'ok' && <div className="mb-2"><Pill status={span.status === 'error' ? 'error' : 'degraded'} /></div>}
        <ExchangeExtraFields span={span} />
      </Panel>

      <Panel eyebrow="Input" title="Prompt sent to the agent model">
        <Pre>{span.fields?.payload_input || <span className="text-muted">—</span>}</Pre>
      </Panel>

      <Panel eyebrow="Output" title="Model response">
        {span.fields?.payload_output
          ? <Pre>{span.fields.payload_output}</Pre>
          : <Empty>No output recorded.</Empty>}
      </Panel>

      {span.error && (
        <Panel eyebrow="Error" title="span.error">
          <p className="text-[13px] text-crit mono">{span.error}</p>
        </Panel>
      )}
    </div>
  )
}

function BaselineTimelineItem({ span, index, active, onClick }) {
  const preview = span.fields?.payload_input || ''
  return (
    <button onClick={onClick}
      className={`w-full text-left px-3 py-2 rounded-md border transition-colors
        ${active ? 'border-accent bg-accent/10' : 'border-line hover:bg-raised'}`}>
      <div className="flex items-center gap-2">
        <span className="eyebrow text-accent">Exchange · #{index + 1}</span>
        {span.status !== 'ok' &&
          <Pill status={span.status === 'error' ? 'error' : 'degraded'} />}
        <span className="text-[10px] text-muted mono tabular-nums ml-auto">
          {span.duration_ms != null ? `${span.duration_ms.toFixed(0)}ms` : ''}
        </span>
      </div>
      <div className="text-[13px] text-ink mt-1 line-clamp-2">
        {preview || '—'}
      </div>
    </button>
  )
}

// Baseline session view: same shell (header/tabs), but the timeline tab lists
// agent_exchange spans directly instead of Syringe turns/draws, and there's no
// cluster-snapshot column (baselines have no memory clusters).
function BaselineSessionView({ bundle, tab, setTab }) {
  const spans = React.useMemo(() => exchangeSpans(bundle.spans), [bundle.spans])
  const [sel, setSel] = React.useState(null)
  React.useEffect(() => { if (spans.length && sel === null) setSel(spans.length - 1) }, [spans, sel])

  const TabBtn = ({ id, children }) => (
    <button onClick={() => { setTab(id); window.location.hash = id === 'timeline' ? '' : id }}
      className={`text-xs px-2.5 py-1 rounded mono transition-colors
        ${tab === id ? 'bg-accent/15 text-accent' : 'text-muted hover:text-ink'}`}>
      {children}
    </button>
  )

  return (
    <div className="h-full flex flex-col min-w-0">
      <div className="px-4 py-2 border-b border-line flex items-center justify-between bg-surface shrink-0">
        <div className="min-w-0">
          {/* The id identifies a session while you are choosing between them,
              which is the rail's job. Once one is open there is nothing to tell
              it apart from, so the header spends its width on the label. */}
          <div className="flex items-center gap-2 min-w-0">
            <span className="text-sm font-semibold text-ink truncate">
              {bundle.session.label || 'Session'}
            </span>
            <span className="text-[10px] text-muted mono px-1.5 py-0.5 rounded border border-line shrink-0">
              baseline
            </span>
          </div>
        </div>
        <div className="flex items-center gap-2">
          <TabBtn id="topics">graph</TabBtn>
          <TabBtn id="timeline">inject &amp; draw</TabBtn>
          <TabBtn id="prompts">prompts</TabBtn>
          <TabBtn id="trace">spans</TabBtn>
        </div>
      </div>

      {/* Baseline runs have no Syringe clusters, so no topics tab here. */}
      {tab === 'trace' ? (
        <div className="flex-1 overflow-y-auto p-4">
          <TraceView spans={bundle.spans} />
        </div>
      ) : tab === 'prompts' ? (
        <PromptsView calls={bundle.llm_calls} />
      ) : (
        <div className="flex-1 flex min-h-0">
          <div className="w-80 border-r border-line flex flex-col shrink-0 bg-ground">
            <div className="px-3 py-2 border-b border-line flex items-center justify-between gap-2">
              <Eyebrow>Exchanges</Eyebrow>
              <span className="text-[10px] mono text-muted tabular-nums">{spans.length}</span>
            </div>
            <div className="overflow-y-auto flex-1 p-2 space-y-1.5">
              {spans.length === 0 && <Empty>No agent_exchange spans captured.</Empty>}
              {spans.map((s, i) => (
                <BaselineTimelineItem key={s.span_id} span={s} index={i}
                  active={i === sel} onClick={() => setSel(i)} />
              ))}
            </div>
          </div>
          <div className="flex-1 min-w-0 overflow-y-auto p-4">
            {sel !== null && spans[sel]
              ? <BaselineExchangeDetail span={spans[sel]} index={sel} />
              : <Empty>Select an exchange.</Empty>}
          </div>
        </div>
      )}
    </div>
  )
}

function MetaBar({ session }) {
  const m = session.metadata || {}
  const items = [
    ['summary_llm', m.summary_llm], ['reasoning_llm', m.reasoning_llm],
    ['embedding', m.embedding_model], ['budget', m.context_budget],
    ['rerank', m.rerank != null ? String(m.rerank) : null],
  ].filter(([, v]) => v != null && v !== '')
  if (!items.length) return null
  return (
    <div className="flex flex-wrap gap-x-4 gap-y-1 px-4 py-1.5 border-b border-line bg-surface">
      {items.map(([k, v]) => (
        <span key={k} className="text-[10px] mono text-muted">
          <span className="opacity-60">{k}</span> <span className="text-ink">{v}</span>
        </span>
      ))}
    </div>
  )
}

export function SessionView({ sessionId }) {
  const [bundle, setBundle] = React.useState(null)
  const [sel, setSel] = React.useState(null)
  const [tab, setTab] = React.useState(() => {
    const h = window.location.hash.replace('#', '')
    return ['trace', 'prompts', 'topics'].includes(h) ? h : 'timeline'
  })
  const [filter, setFilter] = React.useState('all')  // all | turn | draw
  const [sections, toggleSection] = useSections()

  // Cross-tab jump: the graph tab hands us "show turn N's inject / draw", which
  // means switching tab AND selecting that event. Without this the two tabs are
  // separate tools; with it they are one view of the same operation.
  // 1-4 switch tabs. Recording a demo with a mouse means a visible pointer
  // hunting across the tab bar in every transition; a keypress is invisible.
  React.useEffect(() => {
    const TABS = ['topics', 'timeline', 'prompts', 'trace']
    const onKey = (e) => {
      if (e.metaKey || e.ctrlKey || e.altKey) return
      const el = document.activeElement
      if (el && /^(INPUT|TEXTAREA|SELECT)$/.test(el.tagName)) return
      const i = ['1', '2', '3', '4'].indexOf(e.key)
      if (i < 0) return
      setTab(TABS[i])
      window.location.hash = TABS[i] === 'topics' ? '' : TABS[i]
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  // A jump from the graph can select an event far down a 73-item list; without
  // scrolling it into view the jump looks like it did nothing.
  const selRef = React.useRef(null)
  React.useEffect(() => {
    if (tab === 'timeline' && selRef.current) {
      selRef.current.scrollIntoView({ block: 'center', behavior: 'smooth' })
    }
  }, [sel, tab])

  const jumpTo = React.useCallback((kind, id) => {
    setTab('timeline')
    window.location.hash = 'timeline'
    setFilter('all')
    setSel(kind === 'turn' ? `t${id}` : `d${id}`)   // buildTimeline's key scheme
  }, [])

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

  if (isBaselineSession(bundle)) {
    return <BaselineSessionView bundle={bundle} tab={tab} setTab={setTab} />
  }

  const active = timeline.find((e) => e.key === sel)
  const nTurns = timeline.filter((e) => e.kind === 'turn').length
  const nDraws = timeline.filter((e) => e.kind === 'draw').length
  const shown = filter === 'all' ? timeline : timeline.filter((e) => e.kind === filter)

  const TabBtn = ({ id, children }) => (
    <button onClick={() => { setTab(id); window.location.hash = id === 'timeline' ? '' : id }}
      className={`text-xs px-2.5 py-1 rounded mono transition-colors
        ${tab === id ? 'bg-accent/15 text-accent' : 'text-muted hover:text-ink'}`}>
      {children}
    </button>
  )

  return (
    <div className="h-full flex flex-col min-w-0">
      {/* session header: label, tabs */}
      <div className="px-4 py-2 border-b border-line flex items-center justify-between bg-surface shrink-0">
        <div className="min-w-0">
          {/* The id identifies a session while you are choosing between them,
              which is the rail's job. Once one is open there is nothing to tell
              it apart from, so the header spends its width on the label. */}
          <div className="text-sm font-semibold text-ink truncate">
            {bundle.session.label || 'Session'}
          </div>
        </div>
        <div className="flex items-center gap-2">
          <TabBtn id="topics">graph</TabBtn>
          <TabBtn id="timeline">inject &amp; draw</TabBtn>
          <TabBtn id="prompts">prompts</TabBtn>
          <TabBtn id="trace">spans</TabBtn>
        </div>
      </div>
      <MetaBar session={bundle.session} />

      {tab === 'topics' ? (
        <TopicsView sessionId={sessionId} bundle={bundle} onJump={jumpTo} />
      ) : tab === 'trace' ? (
        <div className="flex-1 overflow-y-auto p-4">
          <TraceView spans={bundle.spans} />
        </div>
      ) : tab === 'prompts' ? (
        <PromptsView calls={bundle.llm_calls} />
      ) : (
        <div className="flex-1 flex min-h-0">
          {/* timeline column */}
          <div className="w-80 border-r border-line flex flex-col shrink-0 bg-ground">
            <div className="px-3 py-2 border-b border-line flex items-center justify-between gap-2">
              <Eyebrow>Events</Eyebrow>
              <div className="flex items-center gap-1">
                {[
                  ['all', 'all', timeline.length],
                  ['turn', 'ingests', nTurns],
                  ['draw', 'draws', nDraws],
                ].map(([id, label, count]) => (
                  <button key={id} onClick={() => setFilter(id)}
                    className={`text-[10px] mono px-1.5 py-0.5 rounded transition-colors
                      ${filter === id ? 'bg-accent/15 text-accent' : 'text-muted hover:text-ink'}`}>
                    {label} <span className="tabular-nums opacity-70">{count}</span>
                  </button>
                ))}
              </div>
            </div>
            <div className="overflow-y-auto flex-1 p-2 space-y-1.5">
              {shown.length === 0 && <Empty>No {filter === 'all' ? '' : filter + ' '}events.</Empty>}
              {shown.map((ev) => (
                <div key={ev.key} ref={ev.key === sel ? selRef : null}>
                  <TimelineItem ev={ev} active={ev.key === sel} onClick={() => setSel(ev.key)} />
                </div>
              ))}
            </div>
          </div>

          {/* detail column */}
          <div className="flex-1 min-w-0 overflow-y-auto p-4">
            {active
              ? (active.kind === 'turn'
                  ? <TurnDetail turn={active.data} artifacts={bundle.artifacts}
                      llmCalls={bundle.llm_calls}
                      sections={sections} toggleSection={toggleSection} />
                  : <DrawDetail draw={active.data} llmCalls={bundle.llm_calls}
                      sections={sections} toggleSection={toggleSection} />)
              : <Empty>Select an event.</Empty>}
          </div>
        </div>
      )}
    </div>
  )
}
