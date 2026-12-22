import { useState } from 'react'
import { analyzeVideo, RequestError, uploadVideo } from './api'
import ProgressScreen, { WAIT_HINT } from './components/ProgressScreen'
import ReadyScreen from './components/ReadyScreen'
import ResultsScreen from './components/ResultsScreen'
import UploadScreen from './components/UploadScreen'
import type { AnalysisReport } from './types'
import { findProblem } from './video'

// Problems that may go away on a retry. Any other error is about the video, so it needs a new one.
const RETRYABLE = ['connection_lost', 'bad_response', 'server_error', 'video_not_found']

// "finished" means there is nothing more to do with this video: it was measured or rejected.
type Phase = 'ready' | 'uploading' | 'analyzing' | 'finished'

function App() {
  const [file, setFile] = useState<File | null>(null)
  // Set once the upload worked, so a retry can skip it.
  const [videoId, setVideoId] = useState<string | null>(null)
  const [phase, setPhase] = useState<Phase>('ready')
  const [percent, setPercent] = useState(0)
  const [error, setError] = useState<string | null>(null)
  const [report, setReport] = useState<AnalysisReport | null>(null)

  function chooseFile(chosen: File) {
    const problem = findProblem(chosen)
    setFile(problem ? null : chosen)
    setError(problem)
    setVideoId(null)
    setPhase('ready')
    setReport(null)
  }

  async function send() {
    if (!file) return
    setError(null)
    try {
      let id = videoId
      if (id === null) {
        setPercent(0)
        setPhase('uploading')
        id = await uploadVideo(file, setPercent)
        setVideoId(id)
      }
      setPhase('analyzing')
      setReport(await analyzeVideo(id))
      setPhase('finished')
    } catch (e) {
      if (!(e instanceof RequestError)) throw e
      if (e.code === 'video_not_found') setVideoId(null)
      setError(e.message)
      setPhase(RETRYABLE.includes(e.code) ? 'ready' : 'finished')
    }
  }

  let status = ''
  let screen = <UploadScreen rejectedName={file?.name} error={error} onChoose={chooseFile} />
  if (file && phase === 'ready') {
    let sendLabel = 'Analyze my swing'
    if (error) sendLabel = videoId ? 'Try again' : 'Upload again'
    else status = 'Your video is ready'
    screen = (
      <ReadyScreen
        file={file}
        error={error}
        sendLabel={sendLabel}
        onChoose={chooseFile}
        onSend={send}
      />
    )
  } else if (file && phase !== 'finished') {
    status = phase === 'uploading' ? 'Uploading your video' : `Reading your setup. ${WAIT_HINT}`
    screen = <ProgressScreen uploaded={phase === 'analyzing'} percent={percent} file={file} />
  } else if (report) {
    status = 'Done. Your angles are ready.'
    screen = <ResultsScreen report={report} fileName={file?.name} onChoose={chooseFile} />
  }

  return (
    <main className="mx-auto flex min-h-dvh w-full max-w-md flex-col px-4 pt-6 pb-10 sm:pt-14">
      {/* Outside the screens, because screen readers can miss a message in a region that just
          appeared. */}
      <p role="status" className="sr-only">
        {status}
      </p>
      {screen}
    </main>
  )
}

export default App
