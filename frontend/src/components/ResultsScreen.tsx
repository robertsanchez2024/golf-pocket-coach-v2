import type { AnalysisReport } from '../types'
import MetricCard from './MetricCard'
import ScreenTitle from './ScreenTitle'
import VideoPicker from './VideoPicker'

interface ResultsScreenProps {
  report: AnalysisReport
  fileName?: string
  onChoose: (file: File) => void
}

function ResultsScreen({ report, fileName, onChoose }: ResultsScreenProps) {
  return (
    <>
      <ScreenTitle takesFocus>Your setup</ScreenTitle>
      <p className="mt-1 text-sm wrap-anywhere text-ink-3">{fileName}</p>
      <div className="mt-4 mb-6 grid grid-cols-2 gap-2">
        {report.metrics.map((metric) => (
          <MetricCard key={metric.zone} {...metric} />
        ))}
      </div>
      <VideoPicker label="Choose another video" primary onChoose={onChoose} />
    </>
  )
}

export default ResultsScreen
