import { useState } from 'react'
import VideoPreview from './VideoPreview'

/**
 * A greyed-out picture of the video, as big as the setup picture that will replace it. It's a plain
 * grey box if the browser can't show the video.
 */
function WaitingPicture({ file }: { file: File }) {
  const [shown, setShown] = useState(false)

  return (
    <div
      aria-hidden="true"
      data-testid="waiting-picture"
      className="relative aspect-4/5 animate-pulse overflow-hidden rounded-2xl bg-line motion-reduce:animate-none"
    >
      <VideoPreview
        file={file}
        onChange={({ picture }) => setShown(picture === 'shown')}
        className={`absolute inset-0 size-full object-cover grayscale transition-opacity duration-300 motion-reduce:transition-none ${shown ? 'opacity-50' : 'opacity-0'}`}
      />
    </div>
  )
}

export default WaitingPicture
