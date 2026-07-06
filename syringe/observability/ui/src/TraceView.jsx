import React from 'react'
import { Eyebrow, Id, Pill, Empty } from './components'

// Reconstruct the span tree (parent_id -> children) per operation, and render
// it as a nested, timed call tree — the full internal decision/timing path.
function buildTree(spans) {
  const byId = {}
  spans.forEach((s) => { byId[s.span_id] = { ...s, children: [] } })
  const roots = []
  spans.forEach((s) => {
    const node = byId[s.span_id]
    if (s.parent_id && byId[s.parent_id]) byId[s.parent_id].children.push(node)
    else roots.push(node)
  })
  return roots
}

function statusOf(s) {
  return s.status === 'error' ? 'error' : s.status === 'degraded' ? 'degraded' : 'ok'
}

function SpanNode({ span, depth }) {
  const [open, setOpen] = React.useState(depth < 2)
  const hasKids = span.children.length > 0
  const st = statusOf(span)
  return (
    <div>
      <div className="flex items-center gap-2 py-1 hover:bg-raised rounded px-1"
        style={{ paddingLeft: `${depth * 14 + 4}px` }}>
        <button onClick={() => setOpen((o) => !o)}
          className={`w-3 text-muted text-[10px] ${hasKids ? '' : 'invisible'}`}>
          {open ? '▾' : '▸'}
        </button>
        <span className={`mono text-[12px] ${st === 'ok' ? 'text-ink' : st === 'degraded' ? 'text-warn' : 'text-crit'}`}>
          {span.name}
        </span>
        {st !== 'ok' && <Pill status={st} />}
        <span className="ml-auto mono text-[10px] text-muted tabular-nums">
          {span.duration_ms != null ? `${span.duration_ms.toFixed(1)}ms` : ''}
        </span>
      </div>
      {span.error && (
        <div className="mono text-[11px] text-crit pl-8 pb-1" style={{ paddingLeft: `${depth * 14 + 26}px` }}>
          {span.error}
        </div>
      )}
      {open && hasKids && span.children.map((c) => (
        <SpanNode key={c.span_id} span={c} depth={depth + 1} />
      ))}
    </div>
  )
}

export function TraceView({ spans }) {
  const trees = React.useMemo(() => buildTree(spans || []), [spans])
  if (!spans || !spans.length) return <Empty>No spans captured for this run.</Empty>
  // group roots by op_id so each draw/ingest operation is its own tree
  return (
    <div className="space-y-3">
      {trees.map((root) => (
        <div key={root.span_id} className="border border-line rounded-lg bg-surface p-2">
          <div className="flex items-center justify-between mb-1 px-1">
            <Eyebrow>{root.name}</Eyebrow>
            <Id dim>{root.op_id}</Id>
          </div>
          <SpanNode span={root} depth={0} />
        </div>
      ))}
    </div>
  )
}
