/**
 * progress.js — folds streamed backend events into the live progress state
 * shown while the agent works (see LiveProgress.jsx).
 */

// `mode` is what the LLM is doing, inferred from its tool calls:
// null (thinking / answering) → 'tools' → 'research' (it called deep_research).
export const EMPTY_PROGRESS = { mode: null, status: '', rows: [] }

const pretty = (name) => (name || '').replace(/_/g, ' ')

function modeAfterCall(mode, event) {
  if (event.topic) return mode // calls made inside deep_research
  if (event.tool === 'deep_research') return 'research'
  return mode === 'research' ? mode : 'tools'
}

function firstArg(args) {
  const value = Object.values(args || {}).find((v) => v !== null && v !== '')
  const text = value === undefined ? '' : String(value)
  return text.length > 60 ? `${text.slice(0, 60)}…` : text
}

function upsert(rows, key, patch) {
  const index = rows.findIndex((r) => r.key === key)
  if (index === -1) return [...rows, { key, ...patch }]
  const next = rows.slice()
  next[index] = { ...next[index], ...patch }
  return next
}

/** Fold one streamed backend event into the progress state. */
export function applyEvent(state, event) {
  switch (event.type) {
    case 'status':
      return { ...state, status: event.message }
    case 'aspect': {
      const state_ = event.status === 'started' ? 'running' : event.status === 'done' ? 'ok' : 'fail'
      return {
        ...state,
        rows: upsert(state.rows, `aspect:${event.name}`, {
          label: `Researching ${pretty(event.name)}`,
          state: state_,
        }),
      }
    }
    case 'tool_call':
      return {
        ...state,
        mode: modeAfterCall(state.mode, event),
        rows: upsert(state.rows, `tool:${event.id}`, {
          label: `${event.tool}${firstArg(event.args) ? ` · ${firstArg(event.args)}` : ''}`,
          state: 'running',
          nested: Boolean(event.topic),
        }),
      }
    case 'tool_result':
      return {
        ...state,
        rows: upsert(state.rows, `tool:${event.id}`, {
          state: event.ok ? 'ok' : 'fail',
          cached: event.cached,
        }),
      }
    case 'critic':
      return {
        ...state,
        rows: upsert(state.rows, `critic:${state.rows.length}`, {
          label: `Checked against sources · ${event.confidence}`,
          state: event.refine ? 'fail' : 'ok',
        }),
      }
    default:
      return state
  }
}
