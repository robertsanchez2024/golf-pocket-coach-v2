import type { ReactNode } from 'react'
import { closeUp, FRAME, middle } from '../closeUp'
import type { AnalysisReport, Point, SwingMetric } from '../types'

/** Which measured lines are on the picture. */
export type ShownLines = SwingMetric['zone'] | 'all'

// y grows downward in a picture.
const UP: Point = [0, -1]
const DOWN: Point = [0, 1]
const DRAW = 'animate-[draw_700ms_ease-out_1200ms_both] motion-reduce:animate-none'
const APPEAR = 'animate-[appear_300ms_ease-out_1800ms_both] motion-reduce:animate-none'

interface MeasuredPictureProps extends AnalysisReport {
  shown: ShownLines
}

/** A close-up of the golfer at setup, with the lines the angles were measured between. */
function MeasuredPicture({ metrics, picture, pose, shown }: MeasuredPictureProps) {
  const { image, place } = closeUp(picture, pose)
  const { near, far } = pose
  // The same points as in backend/angles.py.
  const midHip = place(middle(near.hip, far.hip))
  const midShoulder = place(middle(near.shoulder, far.shoulder))
  const [hip, knee, ankle] = [near.hip, near.knee, near.ankle].map(place)
  const shoulder = place(near.shoulder)
  const wrist = metrics.some(({ zone }) => zone === 'arms') && near.wrist && place(near.wrist)

  return (
    <svg
      viewBox={`0 0 ${FRAME.width} ${FRAME.height}`}
      role="img"
      aria-label="You at setup, with the measured lines"
      className="block w-full rounded-2xl bg-line"
    >
      <image href={picture.src} {...image} />
      <Lines zone="hips" shown={shown}>
        <Angle corner={midHip} from={UP} to={minus(midShoulder, midHip)} dash={100} radius={46} />
        <Bones joints={[midHip, midShoulder]} />
      </Lines>
      <Lines zone="knees" shown={shown}>
        <Angle
          corner={knee}
          from={minus(knee, hip)}
          to={minus(ankle, knee)}
          dash={62}
          radius={42}
        />
        <Bones joints={[hip, knee, ankle]} />
      </Lines>
      {wrist && (
        <Lines zone="arms" shown={shown}>
          <Angle corner={shoulder} from={DOWN} to={minus(wrist, shoulder)} dash={100} radius={70} />
          <Bones joints={[shoulder, wrist]} />
        </Lines>
      )}
    </svg>
  )
}

interface LinesProps {
  zone: SwingMetric['zone']
  shown: ShownLines
  children: ReactNode
}

function Lines({ zone, shown, children }: LinesProps) {
  const visible = shown === 'all' || shown === zone
  return (
    <g
      data-testid={`${zone}-lines`}
      className={`transition-opacity duration-250 motion-reduce:transition-none ${visible ? '' : 'opacity-0'}`}
      fill="none"
      strokeLinecap="round"
      strokeLinejoin="round"
    >
      {children}
    </g>
  )
}

/** A line through the joints, with a dot on each. The dark edge keeps it visible on any picture. */
function Bones({ joints }: { joints: Point[] }) {
  const line = { d: path(joints), pathLength: 1, strokeDasharray: 1 }
  return (
    <>
      <path {...line} strokeWidth="7" className={`stroke-ink/55 ${DRAW}`} />
      <path {...line} strokeWidth="3.6" className={`stroke-white ${DRAW}`} />
      {joints.map(([x, y], i) => (
        <circle
          key={i}
          cx={x}
          cy={y}
          r="4.6"
          strokeWidth="1.6"
          className={`fill-white stroke-ink ${APPEAR}`}
        />
      ))}
    </>
  )
}

interface AngleProps {
  corner: Point
  /** The direction that counts as 0 degrees. A dashed line shows it. */
  from: Point
  to: Point
  /** How long the dashed line is. */
  dash: number
  radius: number
}

/** The angle itself: a dashed line where 0 degrees would be, and an arc from there to the body. */
function Angle({ corner, from, to, dash, radius }: AngleProps) {
  const dashed = { d: path([corner, along(corner, from, dash)]), strokeDasharray: '5 5' }
  const clockwise = from[0] * to[1] - from[1] * to[0] > 0 ? 1 : 0
  const start = along(corner, from, radius)
  const end = along(corner, to, radius)
  return (
    <g className={APPEAR}>
      <path {...dashed} strokeWidth="3.6" className="stroke-ink/50" />
      <path {...dashed} strokeWidth="1.8" className="stroke-white" />
      <path
        d={`M${start}A${radius} ${radius} 0 0 ${clockwise} ${end}`}
        strokeWidth="2"
        className="stroke-white"
      />
    </g>
  )
}

const path = (points: Point[]) => `M${points.join('L')}`

const minus = (a: Point, b: Point): Point => [a[0] - b[0], a[1] - b[1]]

/** The point that is `distance` away from `start` in this direction. */
function along(start: Point, direction: Point, distance: number): Point {
  const step = distance / Math.hypot(...direction)
  return [start[0] + direction[0] * step, start[1] + direction[1] * step]
}

export default MeasuredPicture
