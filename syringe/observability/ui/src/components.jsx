import React from 'react'

// --- theme toggle (stamps data-theme on <html>, wins over OS preference) ---
export function useTheme() {
  const [theme, setTheme] = React.useState(
    () => localStorage.getItem('syringe-theme') ||
      (window.matchMedia('(prefers-color-scheme: dark)').matches ? 'dark' : 'light'))
  React.useEffect(() => {
    document.documentElement.setAttribute('data-theme', theme)
    localStorage.setItem('syringe-theme', theme)
  }, [theme])
  return [theme, () => setTheme((t) => (t === 'dark' ? 'light' : 'dark'))]
}

export function ThemeToggle({ theme, onToggle }) {
  return (
    <button onClick={onToggle} title="Toggle theme"
      className="text-muted hover:text-ink transition-colors text-xs mono px-2 py-1 rounded border border-line">
      {theme === 'dark' ? '◐ dark' : '◑ light'}
    </button>
  )
}

// --- micro-label eyebrow (TIER 1 / INGEST / DOSE) ---
export const Eyebrow = ({ children, className = '' }) =>
  <div className={`eyebrow ${className}`}>{children}</div>

// --- monospace id chip ---
export const Id = ({ children, dim = false }) =>
  <span className={`mono text-[11px] ${dim ? 'text-muted' : 'text-ink'}`}>{children}</span>

// --- status pill: state encoded in form + color (ok/degraded/error) ---
const PILL = {
  ok: 'text-ok border-ok/40 bg-ok/10',
  degraded: 'text-warn border-warn/40 bg-warn/10',
  error: 'text-crit border-crit/40 bg-crit/10',
}
export const Pill = ({ status, children }) => (
  <span className={`inline-flex items-center gap-1 text-[10px] font-semibold px-1.5 py-0.5
    rounded border ${PILL[status] || 'text-muted border-line'}`}>
    <span className="w-1.5 h-1.5 rounded-full bg-current" />
    {children || status}
  </span>
)

// --- key/value grid for structured detail ---
export const KV = ({ rows }) => (
  <dl className="grid grid-cols-[auto_1fr] gap-x-4 gap-y-1.5 text-[13px]">
    {rows.filter(([, v]) => v !== undefined && v !== null && v !== '').map(([k, v]) => (
      <React.Fragment key={k}>
        <dt className="text-muted mono text-[11px] pt-0.5">{k}</dt>
        <dd className="text-ink break-words">{v}</dd>
      </React.Fragment>
    ))}
  </dl>
)

// --- a bordered surface panel ---
export const Panel = ({ title, eyebrow, right, children, className = '' }) => (
  <section className={`bg-surface border border-line rounded-lg ${className}`}>
    {(title || eyebrow || right) && (
      <header className="flex items-center justify-between px-3 py-2 border-b border-line">
        <div>
          {eyebrow && <Eyebrow>{eyebrow}</Eyebrow>}
          {title && <div className="text-sm font-semibold text-ink">{title}</div>}
        </div>
        {right}
      </header>
    )}
    <div className="p-3">{children}</div>
  </section>
)

// --- a Panel whose body folds away ---
// The detail pane stacks five to seven panels and runs about 1.5 screens, which
// buries whatever sits past the fold (the prompt chain, most often). Folding the
// heavy ones puts every section heading on one screen, so the reader chooses
// what to open instead of scrolling to discover what exists.
//
// `summary` is what the heading says while closed — a collapsed section that
// reports "5 turns, top 0.82" is still evidence; one that reports nothing is a
// dead end the reader has to open to evaluate.
export const Section = ({
  id, eyebrow, title, summary, right, open, onToggle, children, className = '',
}) => (
  <section className={`bg-surface border border-line rounded-lg overflow-hidden ${className}`}>
    <button onClick={() => onToggle(id)} aria-expanded={open}
      className="w-full flex items-center gap-2 px-3 py-2 text-left hover:bg-raised transition-colors">
      <span aria-hidden
        className={`text-muted text-[9px] shrink-0 transition-transform duration-150 ${open ? 'rotate-90' : ''}`}>
        ▶
      </span>
      <div className="min-w-0">
        {eyebrow && <Eyebrow>{eyebrow}</Eyebrow>}
        {title && <div className="text-sm font-semibold text-ink truncate">{title}</div>}
      </div>
      <span className="ml-auto pl-2 shrink-0">
        {open ? right : (summary && (
          <span className="text-[11px] mono text-muted tabular-nums">{summary}</span>
        ))}
      </span>
    </button>
    {open && <div className="p-3 border-t border-line">{children}</div>}
  </section>
)

// Open/closed state for every Section, keyed by a stable id. Lifted out of the
// panels and persisted because the detail pane re-mounts on every timeline
// selection: without this, scrubbing turn to turn would reset the reader's
// layout on each step, which is precisely the motion a demo makes most.
const SECTION_DEFAULTS = {
  'draw.readpath': true,  'draw.ranking': false, 'draw.cascade': false,
  'draw.prompts': false,  'draw.dose': true,
  'turn.node': true,      'turn.summary': true,  'turn.metadata': false,
  'turn.tools': false,    'turn.artifacts': false, 'turn.exchange': false,
  'turn.prompts': false,
}

export function useSections() {
  const [open, setOpen] = React.useState(() => {
    try {
      return { ...SECTION_DEFAULTS, ...JSON.parse(localStorage.getItem('syringe-sections') || '{}') }
    } catch { return { ...SECTION_DEFAULTS } }
  })
  React.useEffect(() => {
    try { localStorage.setItem('syringe-sections', JSON.stringify(open)) } catch {}
  }, [open])
  const toggle = React.useCallback(
    (id) => setOpen((o) => ({ ...o, [id]: !o[id] })), [])
  return [open, toggle]
}

// --- score bar (0-1) with numeric, tabular ---
export const Score = ({ value }) => {
  const pct = Math.max(0, Math.min(1, value ?? 0)) * 100
  return (
    <div className="flex items-center gap-2 min-w-[90px]">
      <div className="flex-1 h-1.5 rounded-full bg-raised overflow-hidden">
        <div className="h-full bg-accent" style={{ width: `${pct}%` }} />
      </div>
      <span className="mono text-[11px] text-muted tabular-nums w-9 text-right">
        {(value ?? 0).toFixed(2)}
      </span>
    </div>
  )
}

// --- monospace preformatted block (dose text, JSON traces) ---
export const Pre = ({ children }) => (
  <pre className="mono text-[12px] leading-relaxed text-ink bg-raised rounded-md p-3
    overflow-x-auto whitespace-pre-wrap break-words">{children}</pre>
)

export const Empty = ({ children }) => (
  <div className="text-muted text-sm text-center py-10">{children}</div>
)
