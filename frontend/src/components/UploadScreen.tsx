import { useEffect, useRef } from 'react'
import { MAX_VIDEO_MB } from '../video'
import ActionBar from './ActionBar'
import FilmingDiagram from './FilmingDiagram'
import ScreenTitle from './ScreenTitle'
import VideoPicker from './VideoPicker'

interface UploadScreenProps {
  /** The name of a video that was sent but can't be measured. */
  rejectedName?: string
  error: string | null
  onChoose: (file: File) => void
}

function UploadScreen({ rejectedName, error, onChoose }: UploadScreenProps) {
  const picker = useRef<HTMLInputElement>(null)

  // After a failure, the button that had focus may be gone. On the first visit there's nothing to
  // act on yet.
  useEffect(() => {
    if (error) picker.current?.focus()
  }, [error])

  return (
    <>
      <ScreenTitle>Film a swing</ScreenTitle>
      <p className="mt-1 text-ink-2">
        See your hip hinge, knee flex and arm hang at setup, next to provisional pro ranges.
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

      <ActionBar error={error}>
        <p id="video-hint" className="mb-2 text-center text-sm wrap-anywhere text-ink-3">
          {rejectedName ?? `MP4 or MOV, up to ${MAX_VIDEO_MB} MB`}
        </p>
        <VideoPicker
          ref={picker}
          label={rejectedName ? 'Choose another video' : 'Choose a video'}
          primary
          describedBy="upload-error video-hint filming-tips"
          onChoose={onChoose}
        />
      </ActionBar>
    </>
  )
}

export default UploadScreen
