import type { SwingMetric } from '../types'

// `status` (good, low or high) is left out on purpose. The pro ranges come from studies that
// measure the body differently than we do, so a verdict could be wrong.
function MetricCard({ label, value, proRange }: SwingMetric) {
  return (
    <div className="flex-1 rounded-lg border border-gray-300 bg-white p-4">
      <h3 className="text-gray-700">{label}</h3>
      <p className="text-3xl font-semibold text-gray-900 tabular-nums">{value}°</p>
      <p className="mt-2 text-sm text-gray-700">
        Pro range: {proRange[0]}° - {proRange[1]}°
      </p>
      <p className="text-sm text-gray-600">Provisional</p>
    </div>
  )
}

export default MetricCard
