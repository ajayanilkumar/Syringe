// Thin client for the Syringe observability API. In dev, Vite proxies /api to
// the FastAPI backend; in a static build the backend serves both.
const base = '/api'

async function get(path) {
  const r = await fetch(base + path)
  if (!r.ok) throw new Error(`${r.status} ${path}`)
  return r.json()
}

export const api = {
  sessions: () => get('/sessions'),
  session: (id) => get(`/sessions/${id}`),
  full: (id) => get(`/sessions/${id}/full`),
  snapshotAt: (id, turnCount) => get(`/sessions/${id}/snapshot?turn_count=${turnCount}`),
  llmCalls: (id) => get(`/sessions/${id}/llm_calls`),
  del: (id) => fetch(`${base}/sessions/${id}`, { method: 'DELETE' }),
}
