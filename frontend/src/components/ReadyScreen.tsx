import { useEffect, useRef } from 'react'
import ActionBar from './ActionBar'
import ChosenVideo from './ChosenVideo'
import ScreenTitle from './ScreenTitle'
import StepTick from './StepTick'
import VideoPicker from './VideoPicker'

interface ReadyScreenProps {
  file: File
  /** Why the last try failed, if this video can be tried again. */
  error: string | null
  sendLabel: string
  onChoose: (file: File) => void
  onSend: () => void
}

function ReadyScreen({ file, error, sendLabel, onChoose, onSend }: ReadyScreenProps) {
  const sendButton = useRef<HTMLButtonElement>(null)

  // Focus goes to the next step after each choice or failure, because the button that had it may
  // be gone or come after the next step.
  useEffect(() => {
    // The filming tips may have been scrolled down, which would hide the title on a low window.
    document.documentElement.scrollTop = 0
    sendButton.current?.focus()
  }, [file, error])

  return (
    // As tall as the window minus the padding in App, so the preview can take the space that's left
    // and the buttons still fit below it.
    <div className="flex min-h-[calc(100dvh-4rem)] flex-col sm:min-h-[calc(100dvh-6rem)]">
      <div className="flex items-center gap-2">
        {!error && <StepTick state="done" />}
        <ScreenTitle>{error ? "Your video isn't analyzed yet" : 'Your video is ready'}</ScreenTitle>
      </div>

      <ChosenVideo id="chosen-video" file={file} />

      <ActionBar error={error}>
        <div className="space-y-1">
          <button
            ref={sendButton}
            type="button"
            aria-describedby="upload-error chosen-video"
            onClick={onSend}
            className="min-h-12 w-full cursor-pointer rounded-full bg-ink px-6 font-semibold text-white focus-visible:outline-2 focus-visible:outline-offset-2 focus-visible:outline-ink"
          >
            {sendLabel}
          </button>
          <VideoPicker
            label="Choose another video"
            primary={false}
            describedBy="upload-error chosen-video"
            onChoose={onChoose}
          />
        </div>
      </ActionBar>
    </div>
  )
}

export default ReadyScreen
