import { useState, useRef, useEffect, useCallback } from 'react'
import { motion, AnimatePresence } from 'framer-motion'
import ReactMarkdown from 'react-markdown'
import remarkGfm from 'remark-gfm'
import AgentPanel from './AgentPanel'
import LiveProgress from './LiveProgress'
import { applyEvent, EMPTY_PROGRESS } from '../services/progress'
import MemoryManager from '../services/memoryManager'
import QuotaWidget, { QuotaBanner } from './QuotaWidget'
import { buildHistory, fetchQuota, streamChat } from '../services/chatApi'
import { clearApiKey, getApiKey, saveApiKey } from '../services/apiKey'

/* ── Slide-up ease ──────────────────────────────────────── */
const EASE_OUT = [0.25, 0.46, 0.45, 0.94]

const CONFIDENCE_DOT = {
  high: 'bg-emerald',
  medium: 'bg-amber',
  low: 'bg-rose',
  unverified: 'bg-text-ghost',
}

// Agent replies are markdown: tables scroll sideways instead of stretching
// the bubble, and links open in a new tab.
// (react-markdown passes its syntax-tree `node` as a prop; it must not reach the DOM.)
const withoutNode = (props) => {
  const { node: _NODE, ...rest } = props
  return rest
}

const MARKDOWN_COMPONENTS = {
  table: (props) => (
    <div className="table-wrap">
      <table {...withoutNode(props)} />
    </div>
  ),
  a: (props) => <a {...withoutNode(props)} target="_blank" rel="noreferrer" />,
}

/* ══════════════════════════════════════════════════════════
   Message bubble
   ══════════════════════════════════════════════════════════ */
function Message({ message, index, onViewInsights }) {
  const isUser = message.role === 'user'

  return (
    <motion.div
      className={`flex items-start gap-3 ${isUser ? 'flex-row-reverse' : ''}`}
      initial={{ opacity: 0, y: 16 }}
      animate={{ opacity: 1, y: 0 }}
      transition={{
        duration: 0.5,
        ease: EASE_OUT,
        delay: Math.min(index * 0.03, 0.12),
      }}
    >
      {/* Avatar */}
      <div
        className={`w-7 h-7 rounded-full flex items-center justify-center text-[11px] shrink-0 mt-0.5 ${
          isUser
            ? 'bg-surface-warm text-text-muted'
            : 'bg-accent text-white'
        }`}
      >
        {isUser ? '›' : '✦'}
      </div>

      {/* Content column */}
      <div className={`flex flex-col gap-1.5 ${isUser ? 'items-end' : 'items-start'} max-w-[75%]`}>
        <div
          className={`rounded-3xl px-6 py-4 text-[14px] leading-relaxed ${
            isUser
              ? 'bubble-user text-text-primary rounded-tr-lg'
              : 'bubble-agent text-text-primary rounded-tl-lg'
          }`}
        >
          {isUser || message.error ? (
            <div className="message-content whitespace-pre-wrap">{message.content}</div>
          ) : (
            <div className="message-content">
              <ReactMarkdown remarkPlugins={[remarkGfm]} components={MARKDOWN_COMPONENTS}>
                {message.content}
              </ReactMarkdown>
            </div>
          )}
        </div>

        {/* Insights link */}
        {!isUser && message.metadata && (
          <motion.button
            onClick={() => onViewInsights(message.metadata)}
            className="flex items-center gap-1.5 px-2 py-0.5 rounded-md
                       text-[10px] text-text-dim hover:text-text-muted
                       transition-colors duration-250 group"
            whileHover={{ x: 1.5 }}
          >
            <span className="w-[5px] h-[5px] rounded-full bg-accent opacity-50
                             group-hover:opacity-100 transition-opacity duration-300" />
            insights
            {message.metadata.confidence && (
              <span
                className={`w-[5px] h-[5px] rounded-full ${
                  CONFIDENCE_DOT[message.metadata.confidence] || 'bg-text-ghost'
                }`}
              />
            )}
          </motion.button>
        )}
      </div>
    </motion.div>
  )
}

/* ══════════════════════════════════════════════════════════
   Empty state
   ══════════════════════════════════════════════════════════ */
function EmptyState({ onPromptClick }) {
  const prompts = [
    'Latest AI breakthroughs',
    'Explain quantum computing',
    'Compare React vs Vue',
  ]

  return (
    <motion.div
      className="flex flex-col items-center justify-center h-full gap-6 pb-20"
      initial={{ opacity: 0 }}
      animate={{ opacity: 1 }}
      exit={{ opacity: 0 }}
      transition={{ duration: 0.6, ease: EASE_OUT }}
    >
      {/* Logo */}
      <motion.div
        className="w-14 h-14 rounded-2xl bg-accent flex items-center justify-center
                   text-xl text-white shadow-lg shadow-accent/10"
        animate={{ y: [0, -5, 0] }}
        transition={{ duration: 6, repeat: Infinity, ease: 'easeInOut' }}
      >
        ✦
      </motion.div>

      <div className="text-center space-y-2">
        <h2 className="text-lg font-semibold text-text-primary tracking-tight">
          What can I help you with?
        </h2>
        <p className="text-[13px] text-text-muted max-w-xs leading-relaxed">
          Search the web, reason through topics,
          and build on past conversations.
        </p>
      </div>

      {/* Quick prompts */}
      <div className="flex flex-wrap justify-center gap-3 mt-2 max-w-lg">
        {prompts.map((prompt) => (
          <motion.button
            key={prompt}
            className="card rounded-xl px-5 py-2.5 text-[12.5px] text-text-muted
                       hover:text-text-secondary hover:shadow-md
                       transition-all duration-300 whitespace-nowrap"
            whileHover={{ y: -2, scale: 1.02 }}
            whileTap={{ scale: 0.98 }}
            onClick={() => onPromptClick(prompt)}
          >
            {prompt}
          </motion.button>
        ))}
      </div>
    </motion.div>
  )
}

/* ══════════════════════════════════════════════════════════
   Chat UI — main component
   ══════════════════════════════════════════════════════════ */
export default function ChatUI() {
  const [messages, setMessages] = useState([])
  const [input, setInput] = useState('')
  const [isLoading, setIsLoading] = useState(false)
  const [progress, setProgress] = useState(EMPTY_PROGRESS)
  const [panelOpen, setPanelOpen] = useState(false)
  const [panelMeta, setPanelMeta] = useState(null)
  const [quota, setQuota] = useState(null)
  const [quotaOpen, setQuotaOpen] = useState(false)
  const [apiKey, setApiKey] = useState(() => getApiKey())
  const messagesEndRef = useRef(null)
  const inputRef = useRef(null)

  // ── Quota: on load, every 2 min while visible, and after each answer ──
  const refreshQuota = useCallback(async (key = getApiKey()) => {
    const result = await fetchQuota(key)
    if (result.ok) setQuota(result.data)
  }, [])

  useEffect(() => {
    refreshQuota()
    const timer = setInterval(() => {
      if (document.visibilityState === 'visible') refreshQuota()
    }, 120_000)
    return () => clearInterval(timer)
  }, [refreshQuota])

  const handleSaveKey = useCallback(async (key) => {
    const result = await fetchQuota(key) // validates the key with Groq
    if (!result.ok) {
      return {
        ok: false,
        error: result.status === 401 ? 'Groq rejected this key.' : `Couldn't check the key (${result.error}).`,
      }
    }
    saveApiKey(key)
    setApiKey(key)
    setQuota(result.data)
    return { ok: true }
  }, [])

  const handleRemoveKey = useCallback(() => {
    clearApiKey()
    setApiKey(null)
    setQuota(null)
    refreshQuota(null)
  }, [refreshQuota])

  useEffect(() => {
    messagesEndRef.current?.scrollIntoView({ behavior: 'smooth' })
  }, [messages, isLoading, progress])

  useEffect(() => {
    inputRef.current?.focus()
  }, [])

  const handleViewInsights = useCallback((metadata) => {
    setPanelMeta(metadata)
    setPanelOpen(true)
  }, [])

  const handlePromptClick = useCallback((prompt) => {
    setInput(prompt)
    inputRef.current?.focus()
  }, [])

  const handleSubmit = async (e) => {
    e.preventDefault()
    const query = input.trim()
    if (!query || isLoading) return

    // History = the conversation *before* this query.
    const history = buildHistory(messages)
    setMessages((prev) => [...prev, { role: 'user', content: query }])
    setInput('')
    setIsLoading(true)
    setProgress(EMPTY_PROGRESS)

    try {
      // Inject stored memory context into the request
      const profileContext = MemoryManager.getProfileForInjection()
      const sessionContext = MemoryManager.getSessionForInjection()

      const data = await streamChat(
        {
          query,
          history,
          profile_context: profileContext.length > 0 ? profileContext : null,
          session_context: sessionContext.length > 0 ? sessionContext : null,
        },
        { onEvent: (event) => setProgress((prev) => applyEvent(prev, event)) },
      )

      // Process memory extraction from the response
      if (data.memory_extraction) {
        MemoryManager.processExtraction(data.memory_extraction)
      }

      if (data.quota) setQuota(data.quota)

      const { response, memory_extraction: _ignored, ...metadata } = data
      setMessages((prev) => [...prev, { role: 'agent', content: response, metadata }])
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'agent',
          content: `Something went wrong — ${err.message}. Make sure the backend is running.`,
          metadata: null,
          error: true,
        },
      ])
    } finally {
      setIsLoading(false)
      setProgress(EMPTY_PROGRESS)
      inputRef.current?.focus()
    }
  }

  const isEmpty = messages.length === 0 && !isLoading

  return (
    <>
      <div className="relative w-full flex flex-col h-dvh max-w-2xl mx-auto" style={{ zIndex: 10 }}>

        {/* ── Header ── */}
        <header className="header-glass relative z-20 flex items-center justify-between px-6 py-4 shrink-0">
          <div className="flex items-center gap-3">
            <div className="w-8 h-8 rounded-xl bg-accent flex items-center justify-center
                          text-sm text-white shadow-sm shadow-accent/15">
              ✦
            </div>
            <div>
              <h1 className="text-[14px] font-semibold text-text-primary tracking-tight">
                Agent
              </h1>
              <p className="text-[11px] text-text-dim leading-none mt-0.5">
                Autonomous assistant
              </p>
            </div>
          </div>

          <QuotaWidget
            quota={quota}
            apiKey={apiKey}
            open={quotaOpen}
            onOpenChange={setQuotaOpen}
            onSaveKey={handleSaveKey}
            onRemoveKey={handleRemoveKey}
          />
        </header>

        {/* ── Messages ── */}
        <div className="flex-1 overflow-y-auto px-6 py-6">
          {/* No exit animation: it could stall half-faded above the conversation */}
          {isEmpty && <EmptyState onPromptClick={handlePromptClick} />}

          <div className="space-y-5">
            {messages.map((msg, i) => (
              <Message
                key={i}
                message={msg}
                index={i}
                onViewInsights={handleViewInsights}
              />
            ))}
          </div>

          <AnimatePresence>
            {isLoading && (
              <div className="mt-5">
                <LiveProgress progress={progress} />
              </div>
            )}
          </AnimatePresence>

          <div ref={messagesEndRef} />
        </div>

        {/* ── Input area ── */}
        <div className="shrink-0 px-6 pb-5 pt-2">
          <AnimatePresence>
            {!apiKey && quota?.mode === 'shared' && quota.status === 'exhausted' && (
              <QuotaBanner quota={quota} onUseOwnKey={() => setQuotaOpen(true)} />
            )}
          </AnimatePresence>
          <form onSubmit={handleSubmit}>
            <div className="input-glass rounded-2xl flex items-center gap-3 px-5 py-2.5">
              <input
                ref={inputRef}
                id="chat-input"
                type="text"
                value={input}
                onChange={(e) => setInput(e.target.value)}
                placeholder="Ask anything…"
                disabled={isLoading}
                className="flex-1 bg-transparent text-[14px] text-text-primary
                           placeholder:text-text-ghost outline-none py-2.5
                           disabled:opacity-40"
                autoComplete="off"
              />

              <motion.button
                type="submit"
                disabled={!input.trim() || isLoading}
                className="w-9 h-9 rounded-xl bg-accent flex items-center justify-center
                           text-white disabled:opacity-20 disabled:cursor-not-allowed
                           transition-opacity duration-200 shadow-sm shadow-accent/15"
                whileHover={{ scale: 1.06 }}
                whileTap={{ scale: 0.92 }}
              >
                <svg width="15" height="15" viewBox="0 0 24 24" fill="none"
                     stroke="currentColor" strokeWidth="2.5"
                     strokeLinecap="round" strokeLinejoin="round">
                  <line x1="12" y1="19" x2="12" y2="5" />
                  <polyline points="5 12 12 5 19 12" />
                </svg>
              </motion.button>
            </div>
          </form>

          <p className="text-center text-[10px] text-text-ghost mt-3 tracking-wide">
            Powered by Groq{apiKey ? ' · using your key' : ''}
          </p>
        </div>
      </div>

      <AgentPanel
        isOpen={panelOpen}
        onClose={() => setPanelOpen(false)}
        metadata={panelMeta}
      />
    </>
  )
}
