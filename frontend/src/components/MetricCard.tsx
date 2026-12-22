import type { ReactNode } from 'react'
import type { SwingMetric } from '../types'

// Never visible. It only gives the grey bars the size of real text, so they wrap like it too.
const PLACEHOLDER = { label: 'Knee flex', value: 88.8, proRange: [88, 88] }
const BAR =
  'animate-pulse rounded bg-line box-decoration-clone text-transparent select-none motion-reduce:animate-none forced-colors:invisible'

interface CardProps {
  /** Whether to draw grey bars where the content goes. With content too, they fade into it. */
  skeleton: boolean
  /** How long the fade waits, in milliseconds. */
  delay: number
  /** Whether it takes a whole row. */
  wide: boolean
  /** Missing while the angles are still being measured. */
  children?: ReactNode
}

/** A white card, or a grey skeleton of one while there's nothing to show yet. */
export function Card({ skeleton, delay, wide, children }: CardProps) {
  const animationDelay = `${delay}ms`

  return (
    // Both layers share one grid cell, so they're on top of each other.
    <div
      className={`relative grid rounded-2xl bg-surface p-4 *:[grid-area:1/1] ${wide ? 'col-span-2' : ''}`}
    >
      {skeleton && (
        <div
          aria-hidden="true"
          data-testid="skeleton"
          className={
            children
              ? 'animate-[leave_250ms_ease-in_both] motion-reduce:hidden motion-reduce:animate-none'
              : undefined
          }
          style={{ animationDelay }}
        >
          <CardText {...PLACEHOLDER} className={BAR} />
        </div>
      )}
      {children && (
        <div
          className="grid animate-[appear_350ms_ease-out_both] motion-reduce:animate-none"
          style={{ animationDelay }}
        >
          {children}
        </div>
      )}
    </div>
  )
}

interface CardButtonProps {
  /** Whether its lines are the ones on the picture. */
  selected: boolean
  onSelect: () => void
  children: ReactNode
}

/** The button of a Card. It's only as big as its text, but its after: layer makes the whole card tappable. */
export function CardButton({ selected, onSelect, children }: CardButtonProps) {
  return (
    <button
      type="button"
      aria-pressed={selected}
      onClick={onSelect}
      className="cursor-pointer font-semibold outline-none after:absolute after:inset-0 after:rounded-2xl after:border-2 after:border-transparent focus-visible:after:outline-2 focus-visible:after:outline-offset-2 focus-visible:after:outline-ink aria-pressed:after:border-ink"
    >
      {children}
    </button>
  )
}

interface MetricTextProps {
  metric: SwingMetric
  selected: boolean
  onSelect: () => void
}

/** One angle, for inside a Card. */
export function MetricText({ metric, selected, onSelect }: MetricTextProps) {
  return (
    <div>
      <CardText
        {...metric}
        label={
          // Only the name is inside the button, so the card keeps its heading.
          <CardButton selected={selected} onSelect={onSelect}>
            {metric.label}
          </CardButton>
        }
      />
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
