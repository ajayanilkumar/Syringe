import React from 'react'
import { api } from './api'
import {
  useTheme, ThemeToggle, Eyebrow, Id, Pill, KV, Panel, Score, Pre, Empty,
} from './components'
import { SessionView } from './SessionView'
import { DeleteSessionDialog } from './DeleteSessionDialog'

// Inline so it inherits currentColor and stays crisp at 13px in both themes —
// the emoji bin renders at a different weight and baseline on every platform.
const TrashIcon = (props) => (
  <svg viewBox="0 0 24 24" width="13" height="13" fill="none" stroke="currentColor"
    strokeWidth="2" strokeLinecap="round" strokeLinejoin="round" aria-hidden {...props}>
    <path d="M3 6h18M8 6V4a1 1 0 0 1 1-1h6a1 1 0 0 1 1 1v2m3 0v14a1 1 0 0 1-1 1H6a1 1 0 0 1-1-1V6" />
    <path d="M10 11v6M14 11v6" />
  </svg>
)

// The split square the rail toggle has always used (◨ / ◧): a pane with one
// half solid. Drawn rather than typed as a glyph so it holds its weight and
// baseline at 14px across platforms, and so it can rotate — turning it 180°
// swaps which half is filled, which is precisely ◨ becoming ◧.
const SplitPaneIcon = (props) => (
  <svg viewBox="0 0 24 24" width="14" height="14" fill="none" stroke="currentColor"
    strokeWidth="2" strokeLinejoin="round" aria-hidden {...props}>
    <rect x="3" y="4" width="18" height="16" rx="2" />
    <path d="M12 4h7a2 2 0 0 1 2 2v12a2 2 0 0 1-2 2h-7z" fill="currentColor" stroke="none" />
  </svg>
)

function timeAgo(ts) {
  if (!ts) return ''
  const s = Math.floor(Date.now() / 1000 - ts)
  if (s < 60) return `${s}s ago`
  if (s < 3600) return `${Math.floor(s / 60)}m ago`
  if (s < 86400) return `${Math.floor(s / 3600)}h ago`
  return `${Math.floor(s / 86400)}d ago`
}

// The row is a div wrapping two sibling buttons rather than one button: a
// delete control nested inside the select button would be invalid HTML and
// would fire both actions on click.
function SessionRow({ s, active, onClick, onDelete }) {
  return (
    <div className={`group relative border-b border-line border-l-2 transition-colors
      ${active ? 'bg-accent/10 border-l-accent' : 'hover:bg-raised border-l-transparent'}`}>
      <button onClick={onClick} className="w-full text-left px-3 py-2.5 pr-9">
        <div className="flex items-center justify-between gap-2">
          <span className="text-[13px] font-medium text-ink truncate">
            {s.label || 'Session'}
          </span>
          <span className="text-[10px] text-muted whitespace-nowrap">{timeAgo(s.created_at)}</span>
        </div>
        <div className="flex items-center gap-2 mt-1">
          <Id dim>{s.session_id.slice(0, 16)}</Id>
        </div>
        <div className="flex items-center gap-3 mt-1.5 text-[10px] text-muted mono tabular-nums">
          {s.n_turns || s.n_draws ? (
            <>
              <span>{s.n_turns} turns</span>
              <span>{s.n_draws} draws</span>
            </>
          ) : (
            <span className="opacity-70">baseline · see spans</span>
          )}
        </div>
      </button>
      {/* Hidden until the row is hovered or the bin itself is keyboard-focused,
          so the rail stays a list of runs rather than a list of hazards. */}
      <button onClick={onDelete} title={`Delete ${s.label || 'this run'}`}
        aria-label={`Delete ${s.label || 'this run'}`}
        className="absolute top-2 right-2 p-1 rounded text-muted opacity-0
          transition-opacity hover:text-crit hover:bg-crit/10
          group-hover:opacity-100 focus-visible:opacity-100">
        <TrashIcon />
      </button>
    </div>
  )
}

export default function App() {
  const [theme, toggle] = useTheme()
  const [sessions, setSessions] = React.useState(null)
  const [selected, setSelected] = React.useState(null)
  const [err, setErr] = React.useState(null)
  const [pendingDelete, setPendingDelete] = React.useState(null)
  // The rail is four near-identical rows once a session is chosen; collapsing it
  // gives the graph the full width, which matters on a projector and on video.
  // Remembered, so a recording session does not start by collapsing it again.
  const [railOpen, setRailOpen] = React.useState(() => {
    try { return localStorage.getItem('syringe-rail') !== 'closed' } catch { return true }
  })
  React.useEffect(() => {
    try { localStorage.setItem('syringe-rail', railOpen ? 'open' : 'closed') } catch {}
  }, [railOpen])

  const load = React.useCallback(() => {
    api.sessions().then((s) => {
      setSessions(s)
      setSelected((cur) => cur || (s[0] && s[0].session_id))
    }).catch((e) => setErr(String(e)))
  }, [])

  React.useEffect(() => { load() }, [load])

  // Clearing the selection only when the deleted run was the one on screen lets
  // load() fall through to the next session instead of resetting the view.
  const handleDeleted = React.useCallback((id) => {
    setPendingDelete(null)
    setSelected((cur) => (cur === id ? null : cur))
    load()
  }, [load])

  React.useEffect(() => {
    const onKey = (e) => {
      if ((e.metaKey || e.ctrlKey) && e.key.toLowerCase() === 'b') {
        e.preventDefault(); setRailOpen((o) => !o)
      }
    }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [])

  return (
    <div className="h-full flex flex-col">
      {/* top bar */}
      <header className="flex items-center justify-between px-4 h-12 border-b border-line bg-surface shrink-0">
        <div className="flex items-center gap-2.5">
          <span className="text-accent text-lg" aria-hidden>⊹</span>
          <span className="font-semibold text-ink tracking-tight">Syringe</span>
          <Eyebrow className="mt-0.5">Observability</Eyebrow>
        </div>
        <div className="flex items-center gap-3">
          <button onClick={load}
            className="text-xs mono text-muted hover:text-ink border border-line rounded px-2 py-1">
            ↻ refresh
          </button>
          <ThemeToggle theme={theme} onToggle={toggle} />
        </div>
      </header>

      <div className="flex-1 flex min-h-0">
        {/* Sessions rail. Collapsing narrows it to a strip rather than removing
            it, so the toggle keeps its place on the left edge in both states —
            the way out and the way back are the same button, and it never
            has to be hunted for in the top bar. */}
        <aside className={`border-r border-line bg-surface flex flex-col shrink-0
          overflow-hidden transition-[width] duration-200
          ${railOpen ? 'w-72' : 'w-10'}`}>
          {/* Fixed height and a right-anchored button so the toggle stays put
              vertically and horizontally as the panel slides past it. */}
          <div className={`h-[37px] shrink-0 px-2 border-b border-line flex items-center gap-1.5
            ${railOpen ? '' : 'justify-center'}`}>
            {railOpen && (
              <>
                <Eyebrow>Sessions</Eyebrow>
                <span className="ml-auto text-[10px] text-muted mono tabular-nums">
                  {sessions ? sessions.length : '·'}
                </span>
              </>
            )}
            <button onClick={() => setRailOpen((o) => !o)}
              title={railOpen ? 'Hide sessions (⌘B)' : 'Show sessions (⌘B)'}
              aria-label={railOpen ? 'Hide sessions' : 'Show sessions'}
              aria-expanded={railOpen}
              className="p-1 rounded text-muted hover:text-ink hover:bg-raised transition-colors">
              {/* Open shows ◨ and collapsed shows ◧ — the same mapping the old
                  top-bar button used. One icon does both: the solid half is the
                  side the content is on, and it rotates as the panel moves. */}
              <SplitPaneIcon className={`transition-transform duration-200 ${railOpen ? '' : 'rotate-180'}`} />
            </button>
          </div>
          {/* display:none while collapsed — at w-10 the rows would otherwise
              show as a clipped left sliver, and `hidden` also takes them out
              of the tab order, which a bare w-0 panel never did. */}
          <div className={`overflow-y-auto flex-1 ${railOpen ? '' : 'hidden'}`}>
            {err && <Empty>Backend unreachable.<br /><span className="mono text-[11px]">{err}</span></Empty>}
            {!err && sessions === null && <Empty>Loading…</Empty>}
            {!err && sessions && sessions.length === 0 && (
              <Empty>No runs captured yet.<br />
                <span className="mono text-[11px]">Run with SYRINGE_OBSERVE=1</span></Empty>
            )}
            {sessions && sessions.map((s) => (
              <SessionRow key={s.session_id} s={s}
                active={s.session_id === selected}
                onClick={() => setSelected(s.session_id)}
                onDelete={() => setPendingDelete(s)} />
            ))}
          </div>
        </aside>

        {/* session detail */}
        <main className="flex-1 min-w-0 overflow-hidden">
          {selected
            ? <SessionView sessionId={selected} />
            : <Empty>Select a session.</Empty>}
        </main>
      </div>

      {pendingDelete && (
        <DeleteSessionDialog session={pendingDelete}
          onCancel={() => setPendingDelete(null)}
          onDeleted={handleDeleted} />
      )}
    </div>
  )
}
