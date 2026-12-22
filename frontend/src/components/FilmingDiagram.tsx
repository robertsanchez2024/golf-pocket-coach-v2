/**
 * Where to put the phone, seen from above. The target is up and the golfer faces the ball on the
 * right, so the target is on their left: a right-handed golfer, filmed from their right side.
 */
function FilmingDiagram() {
  return (
    <figure className="mt-4 rounded-2xl bg-surface px-2 py-3">
      <svg
        viewBox="0 6 280 192"
        role="img"
        aria-label="You face the ball. Your phone is off to your right, pointing at the target, with all of you in view."
        className="mx-auto block w-full max-w-72 text-sm font-medium"
      >
        {/* What the camera sees */}
        <path d="M138 172 66 38h144z" className="fill-line" opacity="0.7" />

        {/* Target line and ball */}
        <path
          d="M170 196V26"
          className="stroke-line-strong"
          strokeWidth="1.5"
          strokeDasharray="5 4"
        />
        <path d="m170 10-7 12h14z" className="fill-line-strong" />
        <circle cx="170" cy="78" r="4.5" className="fill-surface stroke-ink-2" strokeWidth="1.5" />

        {/* Golfer: club, arms, shoulders, head */}
        <path d="M143 78h22" className="stroke-ink-3" strokeWidth="2" />
        <path
          d="M114 60 143 77M114 96 143 79"
          className="stroke-ink-2"
          strokeWidth="6"
          strokeLinecap="round"
        />
        <ellipse cx="112" cy="78" rx="11" ry="24" className="fill-ink-2" />
        <circle cx="119" cy="78" r="9" className="fill-surface stroke-ink-2" strokeWidth="2" />

        <rect x="131" y="170" width="14" height="25" rx="3" className="fill-ink" />

        <text x="183" y="21" className="fill-ink-2">
          Target
        </text>
        <text x="183" y="83" className="fill-ink-2">
          Ball
        </text>
        <text x="82" y="83" textAnchor="end" className="fill-ink-2">
          You
        </text>
        <text x="122" y="188" textAnchor="end" className="fill-ink font-semibold">
          Your phone
        </text>
      </svg>
      <figcaption className="mt-1 text-center text-sm text-ink-3">
        Right-handed golfer, seen from above
      </figcaption>
    </figure>
  )
}

export default FilmingDiagram
