import type { ReactNode } from 'react'
import { describeSent } from '../video'
import MetricCards from './MetricCards'
import ScreenTitle from './ScreenTitle'
import StepTick, { type StepState } from './StepTick'

export const WAIT_HINT = 'Often about 10 seconds. Longer videos take longer.'

interface ProgressScreenProps {
  uploaded: boolean
  /** How much of the video has been sent, from 0 to 100, not rounded. */
  percent: number
  file: File
}

function ProgressScreen({ uploaded, percent, file }: ProgressScreenProps) {
  // Rounded down, so it can't say 100% while part of the video is still being sent.
  const wholePercent = Math.floor(percent)

  return (
    <>
      <ScreenTitle takesFocus>Working on your video</ScreenTitle>
      <p className="mt-1 text-sm wrap-anywhere text-ink-3">{file.name}</p>
      <ol className="mt-4 space-y-5 rounded-2xl bg-surface p-4">
        <Step state={uploaded ? 'done' : 'active'} label="Uploading your video">
          {!uploaded && (
            <>
              <div className="mt-2 flex items-center gap-3">
                {/* Not a <progress> element: Tailwind's reset removes its native look, and each
                    browser needs its own selectors to style it again. */}
                <div
                  role="progressbar"
                  aria-label="Upload progress"
                  aria-valuenow={wholePercent}
                  className="h-2 flex-1 overflow-hidden rounded-full bg-line"
                >
                  <div className="h-full bg-ink" style={{ width: `${wholePercent}%` }} />
                </div>
                <span className="w-10 text-right text-sm text-ink-2 tabular-nums">
                  {wholePercent}%
                </span>
              </div>
              <p className="mt-1 text-sm text-ink-2 tabular-nums">
                {describeSent(file.size, percent)}
              </p>
              <p className="text-sm text-ink-3">Keep this page open</p>
            </>
          )}
        </Step>
        {/* The server can't say how far along it is, so this step has no percentage. */}
        <Step state={uploaded ? 'active' : 'pending'} label="Reading your setup">
          {/* Narrow enough to take two lines on any screen, because ResultsScreen relies on the
              height of this list. */}
          <p className="mt-0.5 max-w-64 text-sm text-ink-3">{WAIT_HINT}</p>
        </Step>
      </ol>
      {uploaded && (
        <div className="mt-4">
          <MetricCards />
        </div>
      )}
    </>
  )
}

interface StepProps {
  state: StepState
  label: string
  children: ReactNode
}

function Step({ state, label, children }: StepProps) {
  return (
    <li className="flex gap-3" aria-current={state === 'active' ? 'step' : undefined}>
      <StepTick state={state} />
      <div className="min-w-0 flex-1">
        <p className={state === 'active' ? 'font-semibold' : 'font-medium text-ink-3'}>
          {label}
          {state === 'done' && <span className="sr-only">, done</span>}
        </p>
        {children}
      </div>
    </li>
  )
}

export default ProgressScreen
