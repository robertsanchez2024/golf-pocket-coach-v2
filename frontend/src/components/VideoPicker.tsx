import type { ChangeEvent, Ref } from 'react'

interface VideoPickerProps {
  label: string
  /** Whether this is the screen's main action. */
  primary: boolean
  describedBy?: string
  ref?: Ref<HTMLInputElement>
  onChoose: (file: File) => void
}

function VideoPicker({ label, primary, describedBy, ref, onChoose }: VideoPickerProps) {
  function handleChange(e: ChangeEvent<HTMLInputElement>) {
    const chosen = e.target.files?.[0]
    // Emptying the input lets the same file be chosen again, and means that canceling the picker
    // changes nothing.
    e.target.value = ''
    if (chosen) onChoose(chosen)
  }

  return (
    <div className="relative">
      {/* The input is invisible but as big as its label, so focusing it scrolls all of it into view. */}
      <input
        ref={ref}
        id="video"
        type="file"
        accept=".mp4,.mov"
        aria-describedby={describedBy}
        className="peer absolute inset-0 size-full opacity-0"
        onChange={handleChange}
      />
      <label
        htmlFor="video"
        className={`relative flex min-h-12 cursor-pointer items-center justify-center rounded-full px-6 text-center font-semibold peer-focus-visible:outline-2 peer-focus-visible:outline-offset-2 peer-focus-visible:outline-ink ${primary ? 'bg-ink text-white' : 'text-ink-2'}`}
      >
        {label}
      </label>
    </div>
  )
}

export default VideoPicker
