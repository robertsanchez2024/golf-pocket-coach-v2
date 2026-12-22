import type { SwingMetric } from '../types'
import MetricCard from './MetricCard'

interface MetricCardsProps {
  /** Missing while the angles are still being measured. */
  metrics?: SwingMetric[]
  /** Whether to draw the grey skeletons. With metrics too, the skeletons fade into the angles. */
  skeletons: boolean
}

/** The angles side by side. */
function MetricCards({ metrics, skeletons }: MetricCardsProps) {
  const cards: (SwingMetric | undefined)[] = metrics ?? [undefined, undefined]

  return (
    <div className="grid grid-cols-2 gap-2">
      {/* Keyed by position, so each skeleton stays on the page and becomes an angle. */}
      {cards.map((metric, i) => (
        <MetricCard key={i} metric={metric} skeleton={skeletons} delay={1000 + i * 100} />
      ))}
    </div>
  )
}

export default MetricCards
