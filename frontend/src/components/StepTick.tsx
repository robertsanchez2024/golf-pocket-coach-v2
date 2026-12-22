export type StepState = 'pending' | 'active' | 'done'

/** A spinning arc that closes into a ring, fills green and gets a check when the step is done. */
function StepTick({ state }: { state: StepState }) {
  const active = state === 'active'
  const done = state === 'done'
  const moves = 'transition-all duration-300 motion-reduce:transition-none'

  return (
    <svg
      viewBox="0 0 24 24"
      aria-hidden="true"
      data-state={state}
      className="size-6 shrink-0 fill-none stroke-2"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      <circle cx="12" cy="12" r="9" className="stroke-line" />
      {state !== 'pending' && (
        <g className="origin-center animate-spin motion-reduce:animate-none">
          <circle
            cx="12"
            cy="12"
            r="9"
            pathLength="100"
            strokeDasharray="100"
            strokeDashoffset={done ? 0 : 70}
            className={`${moves} ${active ? 'stroke-ink' : 'stroke-good'}`}
          />
        </g>
      )}
      <circle
        cx="12"
        cy="12"
        r="10"
        className={`origin-center fill-good delay-200 ${moves} ${done ? '' : 'scale-50 opacity-0'}`}
      />
      <path
        d="m7.5 12.4 3 3 6-6.4"
        pathLength="100"
        strokeDasharray="100"
        strokeDashoffset={done ? 0 : 100}
        className={`stroke-white delay-400 ${moves} ${done ? '' : 'opacity-0'}`}
      />
    </svg>
  )
}

export default StepTick
