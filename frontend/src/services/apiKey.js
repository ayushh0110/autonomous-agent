/**
 * apiKey.js — the visitor's own Groq API key (optional).
 *
 * Stored only in this browser's localStorage and sent only as a header on
 * this app's own requests. The server uses it for that request and never
 * stores it.
 */

const STORAGE_KEY = 'agent_groq_api_key'
const KEY_PATTERN = /^gsk_[A-Za-z0-9]{20,200}$/

let memoryFallback = null // when storage is blocked (private mode etc.)

export function getApiKey() {
  try {
    return localStorage.getItem(STORAGE_KEY) || memoryFallback
  } catch {
    return memoryFallback
  }
}

export function saveApiKey(key) {
  memoryFallback = key
  try {
    localStorage.setItem(STORAGE_KEY, key)
  } catch {
    /* keep it in memory for this page load */
  }
}

export function clearApiKey() {
  memoryFallback = null
  try {
    localStorage.removeItem(STORAGE_KEY)
  } catch {
    /* nothing stored */
  }
}

export function looksLikeGroqKey(key) {
  return KEY_PATTERN.test((key || '').trim())
}

/** "gsk_…Ab12": enough to recognise a key without showing it. */
export function maskKey(key) {
  if (!key) return ''
  return `${key.slice(0, 4)}…${key.slice(-4)}`
}
