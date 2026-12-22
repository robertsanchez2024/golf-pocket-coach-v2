import type { Point, Pose, SetupPicture } from './types'

/** The size of the close-up, in its own units. On a phone, one unit is about one CSS pixel. */
export const FRAME = { width: 368, height: 460 }

// How tall the close-up is, in shoulder-to-ankle heights. The smaller one still fits the head and feet.
const ROOMY = 1.8
const TIGHT = 1.6
// How much of the close-up is above the shoulders, for the head.
const ABOVE_SHOULDERS = 0.28

export interface CloseUp {
  /** Where to draw the whole picture, so that the golfer fills the frame. */
  image: { x: number; y: number; width: number; height: number }
  /** Moves a point from the picture to the frame. */
  place: (point: Point) => Point
}

/** Zooms in on the golfer, who is often small in a phone video. */
export function closeUp(picture: SetupPicture, { near, far }: Pose): CloseUp {
  const shoulders = middle(near.shoulder, far.shoulder)
  const body = near.ankle[1] - shoulders[1]

  // Rather than leaving empty bars next to a narrow picture, zoom in more, as far as the body allows.
  const tallestWithoutBars = (picture.width * FRAME.height) / FRAME.width
  const height = Math.max(TIGHT * body, Math.min(ROOMY * body, tallestWithoutBars))
  const scale = FRAME.height / height

  // The shoulders lean toward the ball, so centering on them leaves room for the arms and club.
  const x = FRAME.width / 2 - shoulders[0] * scale
  const y = (ABOVE_SHOULDERS * height - shoulders[1]) * scale
  const image = {
    x: cover(x, picture.width * scale, FRAME.width),
    y: cover(y, picture.height * scale, FRAME.height),
    width: picture.width * scale,
    height: picture.height * scale,
  }
  return { image, place: ([px, py]) => [image.x + px * scale, image.y + py * scale] }
}

/** Moves the picture so it covers the frame, or centers it if it's too small to. */
function cover(start: number, size: number, frame: number): number {
  if (size < frame) return (frame - size) / 2
  return Math.min(0, Math.max(frame - size, start))
}

export function middle(a: Point, b: Point): Point {
  return [(a[0] + b[0]) / 2, (a[1] + b[1]) / 2]
}
