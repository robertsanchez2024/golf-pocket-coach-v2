import { useState } from 'react'
import Navbar from './components/Navbar'
import Hero from './components/Hero'
import Footer from './components/Footer'
import MetricCard from './components/MetricCard'
import UploadCard from './components/UploadCard'
import type { AnalysisReport } from './types'

function App() {
  const [report, setReport] = useState<AnalysisReport | null>(null)

  return (
    <div className="min-h-screen flex flex-col bg-green-50">
      <Navbar />
      <Hero />
      <UploadCard onReportChange={setReport} />
      {report && (
        <section className="mx-auto w-full max-w-md p-4">
          <h2 className="text-xl font-semibold text-gray-900">Your setup</h2>
          <div className="mt-2 flex gap-4">
            {report.metrics.map((metric) => (
              <MetricCard key={metric.zone} {...metric} />
            ))}
          </div>
        </section>
      )}
      <Footer />
    </div>
  )
}

export default App
