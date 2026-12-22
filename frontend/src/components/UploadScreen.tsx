import { useEffect, useRef } from 'react'
import { MAX_VIDEO_MB } from '../video'
import FilmingDiagram from './FilmingDiagram'
import ScreenTitle from './ScreenTitle'
import VideoPicker from './VideoPicker'

interface UploadScreenProps {
  file: File | null
  error: string | null
  /** What the send button says, or null when there's no video to send. */
  sendLabel: string | null
  onChoose: (file: File) => void
  onSend: () => void
}

function UploadScreen({ file, error, sendLabel, onChoose, onSend }: UploadScreenProps) {
  const sendButton = useRef<HTMLButtonElement>(null)
  const picker = useRef<HTMLInputElement>(null)

  // Focus goes to the next step after a choice or a failure, because the button that had it may be
  // gone or come after the next step. On the first visit there's nothing to act on yet.
  useEffect(() => {
    if (sendLabel) sendButton.current?.focus()
    else if (error) picker.current?.focus()
  }, [file, sendLabel, error])

  return (
    <>
      <ScreenTitle>Film a swing</ScreenTitle>
      <p className="mt-1 text-ink-2">
        See your hip hinge and knee flex at setup, next to provisional pro ranges.
      </p>

      <FilmingDiagram />
      <ul id="filming-tips" className="mt-4 list-disc space-y-1.5 pl-5 text-ink-2">
        <li>
          Film from your right side (left side if you're left-handed), with the camera pointing at
          the target.
        </li>
        <li>Keep your whole body in the picture.</li>
        <li>Film the whole swing, from a few seconds before it until the finish.</li>
      </ul>

      {/* Stays at the bottom of the window, so the error and the next step are visible on any phone
          without scrolling past the tips. The fade shows that there's more to scroll to,
          and the margin above is as tall as the fade so it never covers the last tip. */}
      <div className="sticky bottom-0 mt-8 bg-screen pt-3 pb-4 before:pointer-events-none before:absolute before:inset-x-0 before:bottom-full before:h-8 before:bg-linear-to-t before:from-screen before:to-transparent">
        {/* Stays on the page while empty, or screen readers can miss its first message. */}
        <div id="upload-error" role="alert">
          {error && (
            <p className="mb-3 flex gap-3 rounded-2xl bg-surface p-4 font-medium">
              <svg viewBox="0 0 24 24" aria-hidden="true" className="size-6 shrink-0">
                <circle cx="12" cy="12" r="10" className="fill-error" />
                <path
                  d="M12 7v6M12 16.5v.1"
                  className="stroke-white stroke-2"
                  strokeLinecap="round"
                />
              </svg>
              <span className="min-w-0 wrap-anywhere">{error}</span>
            </p>
          )}
        </div>

        <p id="chosen-video" className="text-center text-sm wrap-anywhere text-ink-3">
          {file?.name ?? `MP4 or MOV, up to ${MAX_VIDEO_MB} MB`}
        </p>
        <div className="mt-2 space-y-1">
          {sendLabel && (
            <button
              ref={sendButton}
              type="button"
              aria-describedby="upload-error chosen-video"
              onClick={onSend}
              className="min-h-12 w-full cursor-pointer rounded-full bg-ink px-6 font-semibold text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink"
            >
              {sendLabel}
            </button>
          )}
          <VideoPicker
            ref={picker}
            label={file ? 'Choose another video' : 'Choose a video'}
            primary={!sendLabel}
            describedBy="upload-error chosen-video filming-tips"
            onChoose={onChoose}
          />
        </div>
      </div>
    </>
  )
}

export default UploadScreen
