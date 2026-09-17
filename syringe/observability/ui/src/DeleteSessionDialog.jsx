import React from 'react'
import { api } from './api'
import { Eyebrow, Id } from './components'

// Deleting a run drops its turns, draws, snapshots, artifacts and spans — an
// unrecoverable loss of a captured experiment. A native confirm() is one
// reflexive keypress away from gone, so this asks for the word to be typed:
// the cost of the gesture should match the cost of the mistake.
const PHRASE = 'delete'

export function DeleteSessionDialog({ session, onCancel, onDeleted }) {
  const [typed, setTyped] = React.useState('')
  const [busy, setBusy] = React.useState(false)
  const [err, setErr] = React.useState(null)
  const inputRef = React.useRef(null)

  const armed = typed.trim().toLowerCase() === PHRASE

  React.useEffect(() => { inputRef.current?.focus() }, [])

  React.useEffect(() => {
    const onKey = (e) => { if (e.key === 'Escape' && !busy) onCancel() }
    window.addEventListener('keydown', onKey)
    return () => window.removeEventListener('keydown', onKey)
  }, [onCancel, busy])

  const submit = async (e) => {
    e.preventDefault()
    if (!armed || busy) return
    setBusy(true); setErr(null)
    try {
      const r = await api.del(session.session_id)
      if (!r.ok) throw new Error(`${r.status} ${r.statusText}`)
      onDeleted(session.session_id)
    } catch (e2) {
      setErr(String(e2.message || e2))
      setBusy(false)
    }
  }

  const counts = [
    session.n_turns ? `${session.n_turns} turns` : null,
    session.n_draws ? `${session.n_draws} draws` : null,
  ].filter(Boolean).join(' · ')

  return (
    <div className="fixed inset-0 z-50 flex items-center justify-center bg-ground/70 backdrop-blur-sm p-4"
      onMouseDown={(e) => { if (e.target === e.currentTarget && !busy) onCancel() }}>
      <div role="dialog" aria-modal="true" aria-labelledby="del-title"
        className="w-full max-w-md bg-surface border border-crit/40 rounded-lg shadow-2xl overflow-hidden">

        <header className="px-4 py-3 border-b border-line bg-crit/[0.07]">
          <Eyebrow className="text-crit/90">Destructive — cannot be undone</Eyebrow>
          <h2 id="del-title" className="text-sm font-semibold text-ink mt-0.5">Delete this run</h2>
        </header>

        <div className="px-4 py-3 space-y-3">
          <div className="rounded-md border border-line bg-raised px-3 py-2">
            <div className="text-[13px] font-medium text-ink truncate">
              {session.label || 'Session'}
            </div>
            <div className="mt-1 flex items-center gap-3">
              <Id dim>{session.session_id}</Id>
            </div>
            {counts && (
              <div className="mt-1 text-[10px] text-muted mono tabular-nums">{counts}</div>
            )}
          </div>

          <p className="text-[12px] text-muted leading-relaxed">
            Its turns, draws, cluster snapshots, artifacts and spans are removed
            from the store permanently.
          </p>

          <form onSubmit={submit} className="space-y-2">
            <label htmlFor="del-confirm" className="block text-[12px] text-ink">
              Type <span className="mono font-semibold text-crit">{PHRASE}</span> to confirm.
            </label>
            <input id="del-confirm" ref={inputRef} value={typed} disabled={busy}
              onChange={(e) => setTyped(e.target.value)}
              autoComplete="off" spellCheck="false" placeholder={PHRASE}
              className={`w-full mono text-[13px] px-2.5 py-1.5 rounded-md bg-ground text-ink
                border transition-colors placeholder:text-muted/50
                ${armed ? 'border-crit' : 'border-line'}`} />

            {err && (
              <div className="text-[11px] mono text-crit">Delete failed — {err}</div>
            )}

            <div className="flex items-center justify-end gap-2 pt-1">
              <button type="button" onClick={onCancel} disabled={busy}
                className="text-xs mono px-2.5 py-1.5 rounded border border-line
                  text-muted hover:text-ink hover:bg-raised transition-colors disabled:opacity-50">
                cancel
              </button>
              <button type="submit" disabled={!armed || busy}
                className={`text-xs mono px-3 py-1.5 rounded border transition-colors
                  ${armed && !busy
                    ? 'border-crit bg-crit text-surface hover:bg-crit/85'
                    : 'border-line text-muted cursor-not-allowed opacity-60'}`}>
                {busy ? 'deleting…' : 'delete run'}
              </button>
            </div>
          </form>
        </div>
      </div>
    </div>
  )
}
