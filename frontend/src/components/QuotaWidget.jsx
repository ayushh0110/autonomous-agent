import { useEffect, useRef, useState } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import { looksLikeGroqKey, maskKey } from '../services/apiKey'

const EASE_OUT = [0.25, 0.46, 0.45, 0.94]

const TONE = {
  ok: { dot: 'bg-emerald', bar: 'bg-emerald', chip: 'text-emerald bg-emerald-soft', label: 'Available' },
  low: { dot: 'bg-amber', bar: 'bg-amber', chip: 'text-amber bg-amber-soft', label: 'Running low' },
  limited: { dot: 'bg-amber', bar: 'bg-amber', chip: 'text-amber bg-amber-soft', label: 'Partly limited' },
  exhausted: { dot: 'bg-rose', bar: 'bg-rose', chip: 'text-rose bg-rose-soft', label: 'Used up' },
  unknown: { dot: 'bg-text-ghost', bar: 'bg-text-ghost', chip: 'text-text-muted bg-surface-warm', label: 'Checking' },
}

const compact = new Intl.NumberFormat('en', { notation: 'compact', maximumFractionDigits: 1 })

function formatWait(seconds) {
  if (!seconds || seconds < 60) return 'under a minute'
  if (seconds < 3600) return `${Math.ceil(seconds / 60)} min`
  const hours = seconds / 3600
  return `${hours < 10 ? hours.toFixed(1) : Math.round(hours)} h`
}

function toneOf(quota) {
  return TONE[quota?.status] || TONE.unknown
}

function pillLabel(quota, ownKey) {
  const who = ownKey ? 'Your key' : 'Free quota'
  if (!quota) return who
  if (quota.status === 'exhausted') return `${ownKey ? 'Key limit' : 'Quota used up'} · back in ${formatWait(quota.available_in_s)}`
  return `${who} · ${quota.percent_left}%`
}

function Row({ label, value }) {
  return (
    <div className="flex items-center justify-between py-1.5">
      <span className="text-text-muted text-[11px]">{label}</span>
      <span className="text-text-secondary text-[11px] font-medium tabular-nums">{value}</span>
    </div>
  )
}

/* ── Own-key form ─────────────────────────────────────── */
function OwnKey({ apiKey, onSaveKey, onRemoveKey }) {
  const [draft, setDraft] = useState('')
  const [error, setError] = useState('')
  const [checking, setChecking] = useState(false)

  const save = async (e) => {
    e.preventDefault()
    const key = draft.trim()
    if (!looksLikeGroqKey(key)) {
      setError("That doesn't look like a Groq key (they start with gsk_).")
      return
    }
    setChecking(true)
    setError('')
    const result = await onSaveKey(key)
    setChecking(false)
    if (result.ok) setDraft('')
    else setError(result.error)
  }

  if (apiKey) {
    return (
      <div className="flex items-center justify-between gap-3">
        <div className="min-w-0">
          <p className="text-[11px] text-text-secondary font-medium">Using your own key</p>
          <p className="text-[10.5px] text-text-dim font-mono truncate">{maskKey(apiKey)}</p>
        </div>
        <button
          type="button"
          onClick={onRemoveKey}
          className="text-[11px] text-rose hover:opacity-80 transition-opacity shrink-0"
        >
          Remove
        </button>
      </div>
    )
  }

  return (
    <form onSubmit={save} className="space-y-2">
      <p className="text-[11px] text-text-secondary font-medium">Use your own key</p>
      <p className="text-[10.5px] text-text-muted leading-relaxed">
        Get a free key at{' '}
        <a
          href="https://console.groq.com/keys"
          target="_blank"
          rel="noreferrer"
          className="text-accent hover:underline"
        >
          console.groq.com/keys
        </a>
        . It stays in this browser and is only sent with your own messages.
      </p>
      <div className="flex items-center gap-2">
        <input
          type="password"
          value={draft}
          onChange={(e) => { setDraft(e.target.value); setError('') }}
          placeholder="gsk_…"
          autoComplete="off"
          spellCheck={false}
          aria-label="Your Groq API key"
          className="flex-1 min-w-0 bg-surface-white/60 rounded-lg px-2.5 py-1.5 text-[11.5px]
                     text-text-primary placeholder:text-text-ghost outline-none font-mono
                     shadow-[inset_0_0_0_0.5px_rgba(0,0,0,0.08)] focus:shadow-[inset_0_0_0_1px_rgba(99,102,241,0.35)]"
        />
        <button
          type="submit"
          disabled={!draft.trim() || checking}
          className="px-3 py-1.5 rounded-lg bg-accent text-white text-[11px] font-medium
                     disabled:opacity-30 transition-opacity shrink-0"
        >
          {checking ? 'Checking…' : 'Save'}
        </button>
      </div>
      {error && <p className="text-[10.5px] text-rose">{error}</p>}
    </form>
  )
}

/* ── Header pill + panel ──────────────────────────────── */
export default function QuotaWidget({ quota, apiKey, open, onOpenChange, onSaveKey, onRemoveKey }) {
  const ref = useRef(null)
  const tone = toneOf(quota)
  const ownKey = Boolean(apiKey)

  useEffect(() => {
    if (!open) return undefined
    const onDown = (e) => { if (ref.current && !ref.current.contains(e.target)) onOpenChange(false) }
    const onKey = (e) => { if (e.key === 'Escape') onOpenChange(false) }
    document.addEventListener('mousedown', onDown)
    document.addEventListener('keydown', onKey)
    return () => {
      document.removeEventListener('mousedown', onDown)
      document.removeEventListener('keydown', onKey)
    }
  }, [open, onOpenChange])

  const percent = quota?.percent_left ?? null
  const tokens = quota?.tokens
  const requests = quota?.requests

  return (
    <div className="relative" ref={ref}>
      <button
        type="button"
        onClick={() => onOpenChange(!open)}
        aria-expanded={open}
        className="flex items-center gap-2 px-2.5 py-1 rounded-full hover:bg-surface-hover/70
                   transition-colors duration-200"
      >
        <motion.span
          className={`w-[6px] h-[6px] rounded-full ${ownKey && quota?.status === 'ok' ? 'bg-accent' : tone.dot}`}
          animate={quota?.status === 'ok' ? { opacity: [1, 0.35, 1] } : { opacity: 1 }}
          transition={{ duration: 2.5, repeat: Infinity, ease: 'easeInOut' }}
        />
        <span className="text-[11px] text-text-dim whitespace-nowrap">{pillLabel(quota, ownKey)}</span>
      </button>

      <AnimatePresence>
        {open && (
          <motion.div
            className="card-elevated absolute right-0 top-full mt-2 w-[300px] rounded-2xl p-4 text-left"
            // More opaque than the chat cards: a dropdown sits over text and must stay readable.
            style={{ zIndex: 60, background: 'rgba(255, 255, 255, 0.985)' }}
            initial={{ opacity: 0, y: -6, scale: 0.98 }}
            animate={{ opacity: 1, y: 0, scale: 1 }}
            exit={{ opacity: 0, y: -6, scale: 0.98 }}
            transition={{ duration: 0.22, ease: EASE_OUT }}
          >
            <div className="flex items-center justify-between">
              <p className="text-[12.5px] font-semibold text-text-primary">
                {ownKey ? 'Your Groq key' : 'Free demo quota'}
              </p>
              <span className={`px-2 py-0.5 rounded-md text-[10px] font-medium ${tone.chip}`}>
                {tone.label}
              </span>
            </div>

            <div className="mt-3 flex items-baseline gap-1.5">
              <span className="text-[22px] font-semibold text-text-primary tabular-nums leading-none">
                {percent === null ? '—' : `${percent}%`}
              </span>
              <span className="text-[11px] text-text-muted">left today</span>
            </div>
            <div className="mt-2 h-[4px] rounded-full bg-surface-warm overflow-hidden">
              <motion.div
                className={`h-full rounded-full ${tone.bar}`}
                initial={{ width: 0 }}
                animate={{ width: `${percent ?? 0}%` }}
                transition={{ duration: 0.6, ease: EASE_OUT }}
              />
            </div>

            <div className="mt-3 divide-y divide-border-subtle">
              {tokens && (
                <Row label="Tokens today (approx.)" value={`${compact.format(tokens.used)} / ${compact.format(tokens.limit)}`} />
              )}
              {requests && (
                <Row label="Requests today" value={`${compact.format(requests.used)} / ${compact.format(requests.limit)}`} />
              )}
              {quota?.keys && !ownKey && (
                <Row label="Shared keys available" value={`${quota.keys.available} / ${quota.keys.total}`} />
              )}
            </div>

            <p className="mt-2.5 text-[10.5px] text-text-muted leading-relaxed">
              {quota?.status === 'exhausted'
                ? `Used up for now. Back in about ${formatWait(quota.available_in_s)}.`
                : 'Limits are rolling 24-hour windows, so quota comes back gradually as earlier use ages out.'}
            </p>

            <div className="h-px bg-border-subtle my-3.5" />
            <OwnKey apiKey={apiKey} onSaveKey={onSaveKey} onRemoveKey={onRemoveKey} />
          </motion.div>
        )}
      </AnimatePresence>
    </div>
  )
}

/* ── Banner shown above the input when the free quota runs out ── */
export function QuotaBanner({ quota, onUseOwnKey }) {
  return (
    <motion.div
      className="mb-2.5 rounded-2xl bg-rose-soft px-4 py-2.5 flex items-center justify-between gap-3"
      initial={{ opacity: 0, y: 6 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: 6 }}
      transition={{ duration: 0.3, ease: EASE_OUT }}
    >
      <p className="text-[11.5px] text-text-secondary leading-snug">
        The free demo quota is used up. It frees up in about {formatWait(quota?.available_in_s)}.
      </p>
      <button
        type="button"
        onClick={onUseOwnKey}
        className="text-[11px] font-medium text-accent hover:underline shrink-0"
      >
        Use your own key
      </button>
    </motion.div>
  )
}
