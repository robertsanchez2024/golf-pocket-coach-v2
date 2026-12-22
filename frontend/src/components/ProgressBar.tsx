interface ProgressBarProps {
  label: string
  /** Leave this out when there's no way to know how far along the work is. */
  percent?: number
}

// Not a <progress> element: Tailwind's reset removes its native look, and each browser needs its
// own selectors to style it again.
function ProgressBar({ label, percent }: ProgressBarProps) {
  return (
    <div
      role="progressbar"
      aria-label={label}
      aria-valuenow={percent}
      className="h-2 w-full overflow-hidden rounded-full bg-gray-300"
    >
      {percent === undefined ? (
        // A piece in the middle, because a full bar would look finished.
        <div className="mx-auto h-full w-1/3 animate-pulse rounded-full bg-gray-700 motion-reduce:animate-none" />
      ) : (
        <div className="h-full bg-gray-900" style={{ width: `${percent}%` }} />
      )}
    </div>
  )
}

export default ProgressBar
