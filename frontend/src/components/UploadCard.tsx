import { useState, type ChangeEvent } from 'react'
import { analyzeVideo, RequestError, uploadVideo } from '../api'
import type { AnalysisReport } from '../types'
import ProgressBar from './ProgressBar'

// The same limit as the server (backend/app.py), checked here so nobody waits for a doomed upload.
const MAX_VIDEO_MB = 100

// Problems that may go away on a retry. Any other error is about the video, so it needs a new one.
const RETRYABLE = ['connection_lost', 'bad_response', 'server_error', 'video_not_found']

// "finished" means there is nothing more to do with this video: it was measured or rejected.
type Phase = 'ready' | 'uploading' | 'analyzing' | 'finished'

const STATUS_TEXT: Record<Phase, string> = {
  ready: '',
  uploading: 'Uploading your video',
  analyzing: 'Reading your setup. This often takes about 10 seconds, and longer for long videos.',
  finished: 'Done. Your angles are below.',
}

interface UploadCardProps {
  /** Gets the new report, or null when the old one no longer applies. */
  onReportChange: (report: AnalysisReport | null) => void
}

function UploadCard({ onReportChange }: UploadCardProps) {
  const [file, setFile] = useState<File | null>(null)
  // Set once the upload worked, so a retry can skip it.
  const [videoId, setVideoId] = useState<string | null>(null)
  const [phase, setPhase] = useState<Phase>('ready')
  const [percent, setPercent] = useState(0)
  const [error, setError] = useState<string | null>(null)

  const busy = phase === 'uploading' || phase === 'analyzing'
  const canSend = file !== null && phase === 'ready'

  function chooseFile(e: ChangeEvent<HTMLInputElement>) {
    const chosen = e.target.files?.[0]
    // Emptying the input lets the same file be chosen again, and means that canceling the picker
    // changes nothing. `file` is what's selected, and the card shows its name.
    e.target.value = ''
    if (!chosen) return

    const problem = findProblem(chosen)
    setFile(problem ? null : chosen)
    setError(problem)
    setVideoId(null)
    setPhase('ready')
    onReportChange(null)
  }

  async function send() {
    if (!file || !canSend) return
    setError(null)
    onReportChange(null)
    try {
      let id = videoId
      if (id === null) {
        setPercent(0)
        setPhase('uploading')
        id = await uploadVideo(file, setPercent)
        setVideoId(id)
      }
      setPhase('analyzing')
      onReportChange(await analyzeVideo(id))
      setPhase('finished')
    } catch (e) {
      if (!(e instanceof RequestError)) throw e
      if (e.code === 'video_not_found') setVideoId(null)
      setError(e.message)
      setPhase(RETRYABLE.includes(e.code) ? 'ready' : 'finished')
    }
  }

  let buttonText = 'Upload video'
  if (canSend && error) buttonText = videoId ? 'Try again' : 'Upload again'

  return (
    <section className="mx-auto w-full max-w-md p-4">
      <h2 className="text-xl font-semibold text-gray-900">Upload your swing</h2>
      <p id="filming-tips" className="mt-2 text-gray-700">
        Film from your right side (left side if you're left-handed), with the camera pointing at the
        target and your whole body in the picture. Film the whole swing, from a few seconds before
        it until the finish.
      </p>

      <input
        id="video"
        type="file"
        accept=".mp4,.mov"
        aria-describedby="upload-error chosen-video filming-tips"
        className="peer sr-only"
        disabled={busy}
        onChange={chooseFile}
      />
      <label
        htmlFor="video"
        className="mt-4 block cursor-pointer rounded-lg border border-gray-400 bg-white px-4 py-3 text-center font-medium text-gray-900 peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-gray-900 peer-disabled:cursor-not-allowed peer-disabled:opacity-50"
      >
        Choose a video
      </label>
      <p id="chosen-video" className="mt-2 text-sm break-words text-gray-600">
        {file ? file.name : `MP4 or MOV, up to ${MAX_VIDEO_MB} MB`}
      </p>

      {/* aria-disabled, not disabled: a disabled button drops keyboard focus, so people would lose
          their place on every upload. send() ignores the clicks instead. */}
      <button
        type="button"
        aria-disabled={!canSend}
        onClick={send}
        className="mt-4 w-full cursor-pointer rounded-lg bg-gray-900 px-4 py-3 font-medium text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-gray-900 aria-disabled:cursor-not-allowed aria-disabled:bg-gray-300 aria-disabled:text-gray-600"
      >
        {buttonText}
      </button>

      {/* These two stay on the page while empty, or screen readers can miss their first message. */}
      <p role="status" className="mt-4 text-gray-700">
        {!error && STATUS_TEXT[phase]}
      </p>
      <p id="upload-error" role="alert" className="break-words text-red-700">
        {error}
      </p>

      {phase === 'uploading' && (
        <div className="mt-2 flex items-center gap-3">
          <ProgressBar label="Upload progress" percent={percent} />
          <span className="text-sm text-gray-700 tabular-nums">{percent}%</span>
        </div>
      )}
      {/* The server can't say how far along it is, so this bar has no value. */}
      {phase === 'analyzing' && (
        <div className="mt-2">
          <ProgressBar label="Reading your setup" />
        </div>
      )}
    </section>
  )
}

function findProblem(file: File): string | null {
  // The messages name the file, so screen readers also announce a second bad choice in a row.
  // The server goes by the name too. Browsers don't agree on the type they report for MOV.
  // Like the server, this doesn't count ".mp4" with nothing before it.
  if (!/[^.].*\.(mp4|mov)$/i.test(file.name)) {
    return `${file.name} isn't an MP4 or MOV. Choose an MP4 or MOV video.`
  }
  if (file.size > MAX_VIDEO_MB * 1024 * 1024) {
    return (
      `${file.name} is over ${MAX_VIDEO_MB} MB. ` +
      'Trim it, but keep the whole swing and a few seconds of you standing still before it.'
    )
  }
  return null
}

export default UploadCard
