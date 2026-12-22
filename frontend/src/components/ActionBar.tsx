import type { ReactNode } from 'react'

interface ActionBarProps {
  error: string | null
  children: ReactNode
}

/**
 * The next step, with what went wrong above it. Buttons can point to the error with
 * aria-describedby="upload-error".
 */
function ActionBar({ error, children }: ActionBarProps) {
  return (
    // Stays at the bottom of the window, so the error and the next step are visible on any phone
    // without scrolling. The fade shows that there's more to scroll to, and the margin above is as
    // tall as the fade so it never covers the content.
    <div className="sticky bottom-0 mt-8 bg-screen pt-3 pb-4 before:pointer-events-none before:absolute before:inset-x-0 before:bottom-full before:h-8 before:bg-linear-to-t before:from-screen before:to-transparent">
      {/* Stays on the page while empty, or screen readers can miss its first message. */}
      <div id="upload-error" role="alert">
        {error && (
          <p className="mb-3 flex gap-3 rounded-2xl bg-surface p-4 font-medium">
            <svg viewBox="0 0 24 24" aria-hidden="true" className="size-6 shrink-0">
              <circle cx="12" cy="12" r="10" className="fill-error" />
              <path
                d="M12 7v6M12 16.5v.1"
                className="stroke-white stroke-2"
                strokeLinecap="round"
              />
            </svg>
            <span className="min-w-0 wrap-anywhere">{error}</span>
          </p>
        )}
      </div>
      {children}
    </div>
  )
}

export default ActionBar
