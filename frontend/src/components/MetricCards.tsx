import type { SwingMetric } from '../types'
import MetricCard from './MetricCard'

/** The angles side by side, or two skeletons, hidden from screen readers, while they're measured. */
function MetricCards({ metrics }: { metrics?: SwingMetric[] }) {
  const grid = 'grid grid-cols-2 gap-2'

  if (!metrics) {
    return (
      <div aria-hidden="true" data-testid="skeletons" className={grid}>
        <MetricCard />
        <MetricCard />
      </div>
    )
  }
  return (
    <div className={grid}>
      {metrics.map((metric) => (
        <MetricCard key={metric.zone} metric={metric} />
      ))}
    </div>
  )
}

export default MetricCards
