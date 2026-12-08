import { motion, AnimatePresence } from 'framer-motion'

const EASE_OUT = [0.25, 0.46, 0.45, 0.94]
const MAX_ROWS = 8

const MODE_LABEL = {
  tools: 'Using tools',
  research: 'Deep research',
}

function StateIcon({ state }) {
  if (state === 'running') {
    return (
      <motion.span
        className="w-[7px] h-[7px] rounded-full bg-accent shrink-0"
        animate={{ opacity: [0.3, 1, 0.3] }}
        transition={{ duration: 1.1, repeat: Infinity }}
      />
    )
  }
  return (
    <span className={`text-[10px] w-[7px] text-center shrink-0 ${state === 'ok' ? 'text-emerald' : 'text-rose'}`}>
      {state === 'ok' ? '✓' : '✕'}
    </span>
  )
}

/** Typing bubble plus a live list of what the agent is doing. */
export default function LiveProgress({ progress }) {
  const rows = progress.rows.slice(-MAX_ROWS)
  const heading = MODE_LABEL[progress.mode]

  return (
    <motion.div
      className="flex items-start gap-3"
      initial={{ opacity: 0, y: 10 }}
      animate={{ opacity: 1, y: 0 }}
      exit={{ opacity: 0, y: -6 }}
      transition={{ duration: 0.35, ease: EASE_OUT }}
    >
      <div className="w-7 h-7 rounded-full bg-accent flex items-center justify-center text-[11px] text-white shrink-0">
        ✦
      </div>
      <div className="card rounded-2xl rounded-tl-md px-4 py-3.5 min-w-[180px] max-w-[75%]">
        <div className="flex items-center gap-1.5">
          {[0, 1, 2].map((i) => (
            <motion.span
              key={i}
              className="w-[5px] h-[5px] rounded-full bg-text-dim"
              animate={{ opacity: [0.25, 0.7, 0.25], y: [0, -2.5, 0] }}
              transition={{ duration: 1.3, repeat: Infinity, delay: i * 0.16, ease: 'easeInOut' }}
            />
          ))}
          {heading && <span className="ml-2 text-[11px] text-text-muted">{heading}</span>}
        </div>

        {rows.length > 0 && (
          <ul className="mt-3 space-y-1.5">
            <AnimatePresence initial={false}>
              {rows.map((row) => (
                <motion.li
                  key={row.key}
                  className={`flex items-center gap-2 text-[11.5px] text-text-secondary ${
                    row.nested ? 'pl-4' : ''
                  }`}
                  initial={{ opacity: 0, x: -4 }}
                  animate={{ opacity: 1, x: 0 }}
                  transition={{ duration: 0.25, ease: EASE_OUT }}
                >
                  <StateIcon state={row.state} />
                  <span className="truncate">{row.label}</span>
                  {row.cached && <span className="text-[9px] text-text-dim">cached</span>}
                </motion.li>
              ))}
            </AnimatePresence>
          </ul>
        )}

        {progress.status && (
          <p className="mt-2.5 text-[10.5px] text-text-dim">{progress.status}…</p>
        )}
      </div>
    </motion.div>
  )
}
