import React from 'react'
import { Eyebrow, Id, Pill, KV, Panel, Section, Pre, Empty } from './components'

// A captured LLM call degraded silently when the prompt-embedded-JSON fallback
// ran AND failed to parse: the caller got an all-defaults schema instance, so a
// router "decision" of no-clusters is indistinguishable from a real one.
// Surface that as first-class status rather than burying it in a column.
export function callStatus(c) {
  if (c.error) return 'error'
  if (c.parse_ok === 0) return 'degraded'
  return 'ok'
}

const ms = (v) => (v != null ? `${v.toFixed(0)}ms` : '')

// A captured run stores whatever the call site was named the day it ran, and
// renaming the live code path does not rewrite history already on disk. Sessions
// recorded before the router was renamed still carry `run_v4_router`, so map
// retired names to the current one at render time: old runs then read in today's
// vocabulary without anyone rewriting a stored audit record to make it look
// like it was captured under a name that did not exist yet.
const LEGACY_CALL_SITES = {
  run_v4_router: 'run_cluster_router',
}

export const callSiteLabel = (c) => {
  const name = c.call_site || c.kind || '?'
  return LEGACY_CALL_SITES[name] || name
}

function CallRow({ call, active, onClick }) {
  const st = callStatus(call)
  return (
    <button onClick={onClick}
      className={`w-full text-left px-3 py-2 rounded-md border transition-colors
        ${active ? 'border-accent bg-accent/10' : 'border-line hover:bg-raised'}`}>
      <div className="flex items-center gap-2">
        <span className="eyebrow text-accent">{callSiteLabel(call)}</span>
        {st !== 'ok' && <Pill status={st} />}
        <span className="text-[10px] text-muted mono tabular-nums ml-auto">
          {ms(call.latency_ms)}
        </span>
      </div>
      <div className="text-[13px] text-ink mt-1 line-clamp-2">
        {call.prompt || '—'}
      </div>
    </button>
  )
}

function CallDetail({ call }) {
  const st = callStatus(call)
  return (
    <div className="space-y-3">
      <Panel eyebrow={`LLM call · ${call.kind}`} title={callSiteLabel(call)}
        right={<span className="mono text-[11px] text-muted tabular-nums">{ms(call.latency_ms)}</span>}>
        {st !== 'ok' && <div className="mb-2"><Pill status={st} /></div>}
        <KV rows={[
          ['model', call.model],
          ['provider', call.provider],
          ['role', call.role],
          ['schema', call.schema_name],
          ['fallback_path', call.fallback_path],
          ['op_id', call.op_id],
        ]} />
        {call.parse_ok === 0 && (
          <p className="text-[12px] text-warn mt-2 leading-relaxed">
            Structured output failed to parse — the caller received an
            all-defaults <span className="mono">{call.schema_name}</span>, not a
            real decision.
          </p>
        )}
      </Panel>

      <Panel eyebrow="Input" title="Prompt sent to the model">
        <Pre>{call.prompt || <span className="text-muted">—</span>}</Pre>
      </Panel>

      <Panel eyebrow="Output" title="Model response">
        {call.response ? <Pre>{call.response}</Pre> : <Empty>No response recorded.</Empty>}
      </Panel>

      {call.error && (
        <Panel eyebrow="Error" title="Call failed">
          <p className="text-[13px] text-crit mono">{call.error}</p>
        </Panel>
      )}
    </div>
  )
}

// Compact, collapsible list of the calls behind ONE draw/turn — rendered inline
// in the detail column so the prompt sits next to the dose it produced.
export function CallsForOp({ calls, opId, sectionId, sectionOpen, onToggleSection }) {
  const mine = React.useMemo(
    () => (calls || []).filter((c) => opId && c.op_id === opId), [calls, opId])
  const [open, setOpen] = React.useState(null)
  if (!mine.length) return null
  const degraded = mine.filter((c) => callStatus(c) !== 'ok').length
  const summary = degraded
    ? `${mine.length} calls · ${degraded} degraded`
    : `${mine.length} call${mine.length === 1 ? '' : 's'}`
  return (
    <Section id={sectionId} open={sectionOpen} onToggle={onToggleSection}
      eyebrow="Prompt chain" title={`LLM calls (${mine.length})`} summary={summary}>
      <div className="space-y-1.5">
        {mine.map((c) => {
          const st = callStatus(c)
          const isOpen = open === c.id
          return (
            <div key={c.id} className="border border-line rounded-md">
              <button onClick={() => setOpen(isOpen ? null : c.id)}
                className="w-full flex items-center gap-2 px-2 py-1.5 hover:bg-raised rounded-md">
                <span className="text-muted text-[10px] w-3">{isOpen ? '▾' : '▸'}</span>
                <Id>{callSiteLabel(c)}</Id>
                {st !== 'ok' && <Pill status={st} />}
                <span className="ml-auto mono text-[10px] text-muted tabular-nums">
                  {ms(c.latency_ms)}
                </span>
              </button>
              {isOpen && (
                <div className="px-2 pb-2 space-y-2">
                  <div><Eyebrow>prompt</Eyebrow><Pre>{c.prompt || '—'}</Pre></div>
                  <div><Eyebrow>response</Eyebrow><Pre>{c.response || '—'}</Pre></div>
                </div>
              )}
            </div>
          )
        })}
      </div>
    </Section>
  )
}

export function PromptsView({ calls }) {
  const [sel, setSel] = React.useState(null)
  const [site, setSite] = React.useState('all')

  const sites = React.useMemo(() => {
    const seen = new Map()
    for (const c of calls || []) {
      const k = callSiteLabel(c)
      seen.set(k, (seen.get(k) || 0) + 1)
    }
    return [...seen.entries()]
  }, [calls])

  // Grouped and filtered on the same normalized label the rows show, so a run
  // that mixes pre- and post-rename captures collapses into one chip whose
  // count matches the list it opens.
  const shown = React.useMemo(
    () => (calls || []).filter((c) => site === 'all' || callSiteLabel(c) === site),
    [calls, site])

  React.useEffect(() => {
    if (shown.length && !shown.some((c) => c.id === sel)) setSel(shown[0].id)
  }, [shown, sel])

  if (!calls || !calls.length) {
    return (
      <Empty>
        No prompts captured for this run.<br />
        <span className="text-[12px]">
          Re-run with observability on (SYRINGE_OBSERVE=1); set
          SYRINGE_CAPTURE_PROMPTS=0 to opt out of prompt bytes.
        </span>
      </Empty>
    )
  }

  const degraded = calls.filter((c) => callStatus(c) !== 'ok').length
  const active = shown.find((c) => c.id === sel)

  return (
    <div className="flex-1 flex min-h-0 h-full">
      <div className="w-80 border-r border-line flex flex-col shrink-0 bg-ground">
        <div className="px-3 py-2 border-b border-line">
          <div className="flex items-center justify-between gap-2">
            <Eyebrow>Prompts</Eyebrow>
            <span className="text-[10px] mono text-muted tabular-nums">{calls.length}</span>
          </div>
          {degraded > 0 && (
            <div className="mt-1 text-[10px] mono text-warn">
              {degraded} call{degraded === 1 ? '' : 's'} degraded or errored
            </div>
          )}
          <div className="flex flex-wrap gap-1 mt-1.5">
            {[['all', calls.length], ...sites].map(([id, count]) => (
              <button key={id} onClick={() => setSite(id)}
                className={`text-[10px] mono px-1.5 py-0.5 rounded transition-colors
                  ${site === id ? 'bg-accent/15 text-accent' : 'text-muted hover:text-ink'}`}>
                {id} <span className="tabular-nums opacity-70">{count}</span>
              </button>
            ))}
          </div>
        </div>
        <div className="overflow-y-auto flex-1 p-2 space-y-1.5">
          {shown.map((c) => (
            <CallRow key={c.id} call={c} active={c.id === sel} onClick={() => setSel(c.id)} />
          ))}
        </div>
      </div>
      <div className="flex-1 min-w-0 overflow-y-auto p-4">
        {active ? <CallDetail call={active} /> : <Empty>Select a call.</Empty>}
      </div>
    </div>
  )
}
