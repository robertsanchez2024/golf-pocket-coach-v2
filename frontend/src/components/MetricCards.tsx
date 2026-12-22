import type { SwingMetric } from '../types'
import type { ShownLines } from './MeasuredPicture'
import MetricCard from './MetricCard'

interface MetricCardsProps {
  /** Missing while the angles are still being measured. */
  metrics?: SwingMetric[]
  /** Whether to draw the grey skeletons. With metrics too, the skeletons fade into the angles. */
  skeletons: boolean
  /** Which lines are on the picture. */
  shown: ShownLines
  onShow: (lines: ShownLines) => void
}

/** The angles, two in a row. Each one is also a button that shows its lines on the picture. */
function MetricCards({ metrics, skeletons, shown, onShow }: MetricCardsProps) {
  // Three while waiting: the arms are only left out if we can't see the near wrist, which is rare.
  const cards: (SwingMetric | undefined)[] = metrics ?? [undefined, undefined, undefined]

  return (
    <div className="grid grid-cols-2 gap-2">
      {/* Keyed by position, so each skeleton stays on the page and becomes an angle. */}
      {cards.map((metric, i) => (
        <MetricCard
          key={i}
          metric={metric}
          skeleton={skeletons}
          delay={1000 + i * 100}
          selected={metric?.zone === shown}
          onSelect={onShow}
        />
      ))}
      {metrics && (
        <button
          type="button"
          aria-pressed={shown === 'all'}
          onClick={() => onShow('all')}
          // Next to the last angle, or on its own row if there's no space left.
          className={`${metrics.length % 2 === 0 ? 'col-span-2' : ''} min-h-12 animate-[appear_350ms_ease-out_1200ms_both] cursor-pointer rounded-2xl border-2 border-surface bg-surface px-4 font-semibold focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink aria-pressed:border-ink motion-reduce:animate-none`}
        >
          Show all
        </button>
      )}
    </div>
  )
}

export default MetricCards
