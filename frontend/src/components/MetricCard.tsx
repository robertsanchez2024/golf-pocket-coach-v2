import type { ReactNode } from 'react'
import type { SwingMetric } from '../types'

// Never visible. It only gives the grey bars the size of real text, so they wrap like it too.
const PLACEHOLDER = { label: 'Knee flex', value: 88.8, proRange: [88, 88] }
const BAR =
  'animate-pulse rounded bg-line box-decoration-clone text-transparent select-none motion-reduce:animate-none forced-colors:invisible'
const LEAVE = 'animate-[leave_250ms_ease-in_both] motion-reduce:hidden motion-reduce:animate-none'

interface MetricCardProps {
  metric?: SwingMetric
  /** Whether to draw grey bars where the text goes. With a metric too, they fade into it. */
  skeleton: boolean
  /** Whether no angle will come here, so the whole card fades away. */
  leaving: boolean
  /** How long the fade waits, in milliseconds. */
  delay: number
  /** Whether its lines are the ones on the picture. */
  selected: boolean
  onSelect: (zone: SwingMetric['zone']) => void
}

/** One angle, or a grey skeleton of the card while there's no metric yet. */
function MetricCard({ metric, skeleton, leaving, delay, selected, onSelect }: MetricCardProps) {
  const animationDelay = `${delay}ms`

  return (
    // Both layers share one grid cell, so they're on top of each other.
    <div
      className={`relative grid rounded-2xl bg-surface p-4 *:[grid-area:1/1] ${leaving ? LEAVE : ''}`}
      style={leaving ? { animationDelay } : undefined}
    >
      {skeleton && (
        <div
          aria-hidden="true"
          data-testid="skeleton"
          className={metric && LEAVE}
          style={{ animationDelay }}
        >
          <CardText {...PLACEHOLDER} className={BAR} />
        </div>
      )}
      {metric && (
        <div
          className="animate-[appear_350ms_ease-out_both] motion-reduce:animate-none"
          style={{ animationDelay }}
        >
          <CardText
            {...metric}
            label={
              // Only the name is inside the button, so the card keeps its heading. The after: layer
              // covers the card, so all of it can be tapped.
              <button
                type="button"
                aria-pressed={selected}
                onClick={() => onSelect(metric.zone)}
                className="cursor-pointer outline-none after:absolute after:inset-0 after:rounded-2xl after:border-2 after:border-transparent focus-visible:after:outline-2 focus-visible:after:outline-offset-2 focus-visible:after:outline-ink aria-pressed:after:border-ink"
              >
                {metric.label}
              </button>
            }
          />
        </div>
      )}
    </div>
  )
}

interface CardTextProps {
  label: ReactNode
  value: number
  proRange: number[]
  className?: string
}

/**
 * `status` (good, low or high) is left out on purpose. The pro ranges are provisional, so a verdict
 * could be wrong.
 */
function CardText({ label, value, proRange, className }: CardTextProps) {
  return (
    <>
      <h2 className="font-semibold">
        <span className={className}>{label}</span>
      </h2>
      <p className="mt-1 text-4xl font-bold tracking-tight tabular-nums">
        <span className={className}>{value}°</span>
      </p>
      {/* Balanced, so a narrow card breaks before the range and not inside it. */}
      <p className="mt-3 text-sm text-balance text-ink-2">
        <span className={className}>
          Pro range: {proRange[0]}° - {proRange[1]}°
        </span>
      </p>
      <p className="text-sm text-ink-3">
        <span className={className}>Provisional</span>
      </p>
    </>
  )
}

export default MetricCard
