import { useEffect, useRef, useState } from 'react'
import { describeLength, describeSize } from '../video'

interface ChosenVideoProps {
  /** Goes on the text, so a button can be described by it. */
  id: string
  file: File
}

/** What the browser found out about a file. `length` is in seconds, and can be NaN or Infinity. */
interface Loaded {
  file: File
  length: number
  canShow: boolean
}

/** A preview of the file on this device, with its length, size and name. Nothing is sent. */
function ChosenVideo({ id, file }: ChosenVideoProps) {
  const video = useRef<HTMLVideoElement>(null)
  const [loaded, setLoaded] = useState<Loaded | null>(null)
  // What was found out about an earlier file says nothing about this one.
  const current = loaded?.file === file ? loaded : null

  useEffect(() => {
    const url = URL.createObjectURL(file)
    // Without a start time, iPhones show no picture until the video is played.
    if (video.current) video.current.src = `${url}#t=0.001`
    return () => URL.revokeObjectURL(url)
  }, [file])

  function handleLoad({ duration, videoWidth }: HTMLVideoElement) {
    // With no width, the browser can play only the sound. This is common with iPhone HEVC videos.
    setLoaded({ file, length: duration, canShow: videoWidth > 0 })
  }

  function handleError({ duration }: HTMLVideoElement) {
    setLoaded({ file, length: duration, canShow: false })
  }

  const length = current && Number.isFinite(current.length) && describeLength(current.length)
  const size = describeSize(file.size)

  return (
    // Grows even without a preview, so the buttons below stay in the same place.
    <div className="flex flex-1 flex-col">
      {current?.canShow !== false && (
        <div className="relative mt-4 max-h-104 min-h-24 flex-1 overflow-hidden rounded-2xl bg-surface">
          <video
            ref={video}
            aria-label="Preview of your video"
            muted
            playsInline
            preload="metadata"
            onLoadedMetadata={(e) => handleLoad(e.currentTarget)}
            onError={(e) => handleError(e.currentTarget)}
            className="absolute inset-0 size-full object-contain"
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
