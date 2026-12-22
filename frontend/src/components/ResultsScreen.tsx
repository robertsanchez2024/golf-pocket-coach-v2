import type { AnalysisReport } from '../types'
import MetricCards from './MetricCards'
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
      {/* The steps above the skeletons are gone, so the cards belong higher up now. They start
          where the skeletons were, lower by the height of the list and its margin, and glide up. */}
      <div className="mt-4 space-y-6 transition-transform duration-500 motion-reduce:transition-none starting:translate-y-39.5">
        <MetricCards metrics={report.metrics} />
        <VideoPicker label="Choose another video" primary onChoose={onChoose} />
      </div>
    </>
  )
}

export default ResultsScreen
