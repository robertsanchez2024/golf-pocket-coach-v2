import type { SwingMetric } from '../types'

// `status` (good, low or high) is left out on purpose. The pro ranges are provisional, so a verdict
// could be wrong.
function MetricCard({ label, value, proRange }: SwingMetric) {
  return (
    <div className="rounded-2xl bg-surface p-4">
      <h2 className="font-semibold">{label}</h2>
      <p className="mt-1 text-4xl font-bold tracking-tight tabular-nums">{value}°</p>
      {/* Balanced, so a narrow card breaks before the range and not inside it. */}
      <p className="mt-3 text-sm text-balance text-ink-2">
        Pro range: {proRange[0]}° - {proRange[1]}°
      </p>
      <p className="text-sm text-ink-3">Provisional</p>
    </div>
  )
}

export default MetricCard
