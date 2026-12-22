import { useState, type ReactNode } from 'react'
import type { AnalysisReport } from '../types'
import { describeSent } from '../video'
import MeasuredPicture, { type ShownLines } from './MeasuredPicture'
import MetricCards from './MetricCards'
import ScreenTitle from './ScreenTitle'
import StepTick, { type StepState } from './StepTick'
import VideoPicker from './VideoPicker'
import WaitingPicture from './WaitingPicture'

export const WAIT_HINT = 'Often about 10 seconds. Longer videos take longer.'
const WORKING = 'Working on your video'

interface AnalysisScreenProps {
  file: File
  uploaded: boolean
  /** How much of the video has been sent, from 0 to 100, not rounded. */
  percent: number
  /** The angles and the picture, once they're measured. */
  report: AnalysisReport | null
  onChoose: (file: File) => void
}

/**
 * The steps while a video is uploaded and measured, and then its angles.
 *
 * It's one screen, so the steps can turn into the results instead of being swapped for them. The
 * results are on the page right away, and only their looks catch up:
 *    0 ms  the last step gets its check
 *  700 ms  the steps fold away, the setup fades in over the grey picture, and the title changes
 * 1000 ms  the angles fade in over the skeletons (the delays are in MetricCards)
 * 1200 ms  the lines are drawn on the picture (the delays are in MeasuredPicture)
 * 1250 ms  the button fades in, and then everything that left is removed
 * With reduced motion, it all changes at once.
 */
function AnalysisScreen({ file, uploaded, percent, report, onChoose }: AnalysisScreenProps) {
  const [settled, setSettled] = useState(false)
  const [shown, setShown] = useState<ShownLines>('hips')
  // Rounded down, so it can't say 100% while part of the video is still being sent.
  const wholePercent = Math.floor(percent)
  let reading: StepState = uploaded ? 'active' : 'pending'
  if (report) reading = 'done'

  return (
    <>
      <div className="grid *:[grid-area:1/1]">
        {report && !settled && (
          <p
            aria-hidden="true"
            className="animate-[leave_300ms_ease-in_700ms_both] text-2xl font-semibold motion-reduce:hidden"
          >
            {WORKING}
          </p>
        )}
        <div
          className={
            report ? 'animate-[appear_300ms_ease-out_850ms_both] motion-reduce:animate-none' : ''
          }
        >
          {/* The key makes the new title take focus, like on a new screen. */}
          <ScreenTitle key={report ? 'results' : 'working'} takesFocus>
            {report ? 'Your setup' : WORKING}
          </ScreenTitle>
        </div>
      </div>
      <p className="mt-1 text-sm wrap-anywhere text-ink-3">{file.name}</p>
      {!settled && (
        // A grid row can shrink to nothing without knowing how tall the list is.
        <div
          aria-hidden={report ? 'true' : undefined}
          data-testid="steps"
          className={`grid grid-rows-[1fr] ${report ? 'animate-[fold_450ms_ease-in-out_700ms_both] motion-reduce:hidden' : ''}`}
        >
          <div className="overflow-hidden">
            <ol className="mt-4 space-y-5 rounded-2xl bg-surface p-4">
              <Step
                state={uploaded ? 'done' : 'active'}
                current={!uploaded}
                label="Uploading your video"
              >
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
              <Step state={reading} current={uploaded} label="Reading your setup">
                <p className="mt-0.5 max-w-64 text-sm text-ink-3">{WAIT_HINT}</p>
              </Step>
            </ol>
          </div>
        </div>
      )}
      {uploaded && (
        // Both pictures share one grid cell, so the setup fades in on top of the grey one.
        <div className="mt-4 grid *:[grid-area:1/1]">
          {!settled && <WaitingPicture file={file} />}
          {report && (
            <div className="relative animate-[appear_450ms_ease-in-out_700ms_both] motion-reduce:animate-none">
              <MeasuredPicture picture={report.picture} pose={report.pose} shown={shown} />
            </div>
          )}
        </div>
      )}
      {uploaded && (
        <div className="mt-2">
          <MetricCards
            metrics={report?.metrics}
            skeletons={!settled}
            shown={shown}
            onShow={setShown}
          />
        </div>
      )}
      {report && (
        <div
          className="mt-6 animate-[appear_300ms_ease-out_1250ms_both] motion-reduce:animate-none"
          onAnimationEnd={(e) => {
            // Animations inside the button would end up here too.
            if (e.target === e.currentTarget) setSettled(true)
          }}
        >
          <VideoPicker label="Choose another video" primary onChoose={onChoose} />
        </div>
      )}
    </>
  )
}

interface StepProps {
  state: StepState
  /** The last step stays current when it's done, so its label doesn't change as it leaves. */
  current: boolean
  label: string
  children: ReactNode
}

function Step({ state, current, label, children }: StepProps) {
  return (
    <li className="flex gap-3" aria-current={current ? 'step' : undefined}>
      <StepTick state={state} />
      <div className="min-w-0 flex-1">
        <p className={current ? 'font-semibold' : 'font-medium text-ink-3'}>
          {label}
          {state === 'done' && <span className="sr-only">, done</span>}
        </p>
        {children}
      </div>
    </li>
  )
}

export default AnalysisScreen
