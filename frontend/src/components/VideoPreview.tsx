import { useEffect, useRef, type SyntheticEvent } from 'react'

/** What the browser found out about a video. `length` is in seconds, and can be NaN or Infinity. */
export interface Preview {
  length: number
  picture: 'waiting' | 'shown' | 'none'
}

interface VideoPreviewProps {
  file: File
  /** Describes it to screen readers. Without one, it's decoration and they skip it. */
  label?: string
  className: string
  onChange: (preview: Preview) => void
}

/** The first picture of a video on this device. Hide it until `picture` is "shown". */
function VideoPreview({ file, label, className, onChange }: VideoPreviewProps) {
  const video = useRef<HTMLVideoElement>(null)

  useEffect(() => {
    const url = URL.createObjectURL(file)
    // Without a start time, iPhones show no picture until the video is played.
    if (video.current) video.current.src = `${url}#t=0.001`
    return () => URL.revokeObjectURL(url)
  }, [file])

  function handleEvent({ type, currentTarget }: SyntheticEvent<HTMLVideoElement>) {
    const { duration, videoWidth } = currentTarget
    let picture: Preview['picture'] = type === 'loadeddata' ? 'shown' : 'waiting'
    // With no width, the browser can play only the sound. This is common with iPhone HEVC videos.
    if (type === 'error' || videoWidth === 0) picture = 'none'
    onChange({ length: duration, picture })
  }

  return (
    <video
      ref={video}
      aria-label={label}
      aria-hidden={label ? undefined : 'true'}
      muted
      playsInline
      preload="metadata"
      onLoadedMetadata={handleEvent}
      onLoadedData={handleEvent}
      onError={handleEvent}
      className={className}
    />
  )
}

export default VideoPreview
