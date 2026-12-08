/**
 * chatApi.js — talks to the backend.
 *
 * streamChat() posts to /chat/stream and reads Server-Sent Events:
 * progress events go to onEvent as they arrive; the final `result` event's
 * payload (the full ChatResponse) is returned. Falls back to the plain
 * /chat endpoint if the backend doesn't have the streaming route yet.
 *
 * If the visitor saved their own Groq key, it goes along as a header.
 */

import { getApiKey } from './apiKey'

const API_BASE = import.meta.env.VITE_API_URL || '/api'
const KEY_HEADER = 'X-Groq-Api-Key'

function authHeaders(key = getApiKey()) {
  return key ? { [KEY_HEADER]: key } : {}
}

const MAX_HISTORY_MESSAGES = 8
const MAX_HISTORY_CHARS = 4000

/** Last few successful messages, in the shape the backend expects. */
export function buildHistory(messages) {
  return messages
    .filter((m) => m.content && !m.error)
    .slice(-MAX_HISTORY_MESSAGES)
    .map((m) => ({
      role: m.role === 'user' ? 'user' : 'assistant',
      content: m.content.slice(0, MAX_HISTORY_CHARS),
    }))
}

function parseFrame(frame) {
  const data = frame
    .split(/\r?\n/)
    .filter((line) => line.startsWith('data:'))
    .map((line) => line.slice(5).trimStart())
    .join('\n')
  if (!data) return null // comments / keep-alives
  try {
    return JSON.parse(data)
  } catch {
    return null
  }
}

async function postJson(path, body, signal) {
  const res = await fetch(`${API_BASE}${path}`, {
    method: 'POST',
    headers: { 'Content-Type': 'application/json', ...authHeaders() },
    body: JSON.stringify(body),
    signal,
  })
  return res
}

export async function streamChat(body, { onEvent, signal } = {}) {
  const res = await postJson('/chat/stream', body, signal)

  // Older backend without streaming: use the one-shot endpoint.
  if (res.status === 404) {
    const fallback = await postJson('/chat', body, signal)
    if (!fallback.ok) throw new Error(`HTTP ${fallback.status}`)
    return fallback.json()
  }
  if (!res.ok || !res.body) throw new Error(`HTTP ${res.status}`)

  const reader = res.body.getReader()
  const decoder = new TextDecoder()
  let buffer = ''
  let result = null

  for (;;) {
    const { value, done } = await reader.read()
    if (done) break
    buffer += decoder.decode(value, { stream: true })

    const frames = buffer.split(/\r?\n\r?\n/)
    buffer = frames.pop() ?? ''
    for (const frame of frames) {
      const event = parseFrame(frame)
      if (!event) continue
      if (event.type === 'result') result = event.data
      else if (event.type === 'error') throw new Error(event.message || 'Request failed')
      else onEvent?.(event)
    }
  }

  if (!result) throw new Error('The response ended unexpectedly')
  return result
}

/**
 * Free-tier quota: the shared demo keys, or the given own key (which also
 * validates it). Resolves to { ok, data } or { ok: false, status, error }.
 */
export async function fetchQuota(key = getApiKey()) {
  try {
    const res = await fetch(`${API_BASE}/quota`, { headers: authHeaders(key) })
    const data = await res.json().catch(() => ({}))
    if (!res.ok) return { ok: false, status: res.status, error: data.detail || `HTTP ${res.status}` }
    return { ok: true, data }
  } catch (err) {
    return { ok: false, status: 0, error: err.message }
  }
}
