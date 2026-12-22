import type { SwingMetric } from '../types'

// Never visible. It only gives the grey bars the size of real text, so they wrap like it too.
const PLACEHOLDER = { label: 'Knee flex', value: 88.8, proRange: [88, 88] }
const BAR =
  'animate-pulse rounded bg-line box-decoration-clone text-transparent select-none motion-reduce:animate-none forced-colors:invisible'

/**
 * One angle, or a grey skeleton of the card while there's no metric yet.
 *
 * `status` (good, low or high) is left out on purpose. The pro ranges are provisional, so a verdict
 * could be wrong.
 */
function MetricCard({ metric }: { metric?: SwingMetric }) {
  const { label, value, proRange } = metric ?? PLACEHOLDER
  const text = metric ? undefined : BAR

  return (
    <div className="rounded-2xl bg-surface p-4">
      <h2 className="font-semibold">
        <span className={text}>{label}</span>
      </h2>
      <p className="mt-1 text-4xl font-bold tracking-tight tabular-nums">
        <span className={text}>{value}°</span>
      </p>
      {/* Balanced, so a narrow card breaks before the range and not inside it. */}
      <p className="mt-3 text-sm text-balance text-ink-2">
        <span className={text}>
          Pro range: {proRange[0]}° - {proRange[1]}°
        </span>
      </p>
      <p className="text-sm text-ink-3">
        <span className={text}>Provisional</span>
      </p>
    </div>
  )
}

export default MetricCard
