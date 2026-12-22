import { useState } from 'react'
import { describeLength, describeSize } from '../video'
import VideoPreview, { type Preview } from './VideoPreview'

interface ChosenVideoProps {
  /** Goes on the text, so a button can be described by it. */
  id: string
  file: File
}

interface Loaded extends Preview {
  file: File
}

/** A preview of the file on this device, with its length, size and name. Nothing is sent. */
function ChosenVideo({ id, file }: ChosenVideoProps) {
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  // What was found out about an earlier file says nothing about this one.
  const current = loaded?.file === file ? loaded : null

  const length = current && Number.isFinite(current.length) && describeLength(current.length)
  const size = describeSize(file.size)

  return (
    // Grows even without a preview, so the buttons below stay in the same place.
    <div className="flex flex-1 flex-col justify-center">
      {current?.picture !== 'none' && (
        // Keeps its space but stays hidden until there's a picture, because a browser may read the
        // details of a video and never draw it.
        <div
          className={`relative mt-4 min-h-24 flex-1 ${current?.picture === 'shown' ? '' : 'invisible'}`}
        >
          <VideoPreview
            file={file}
            label="Preview of your video"
            onChange={(preview) => setLoaded({ file, ...preview })}
            className="absolute inset-0 m-auto max-h-full max-w-full rounded-2xl"
          />
        </div>
      )}
      <div id={id} className="mt-3 text-center text-sm">
        <p className="font-medium text-ink-2">{length ? `${length}, ${size}` : size}</p>
        <p className="wrap-anywhere text-ink-3">{file.name}</p>
      </div>
    </div>
  )
}

export default ChosenVideo
