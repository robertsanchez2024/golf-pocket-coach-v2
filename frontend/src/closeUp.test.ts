import { expect, test } from 'vitest'
import { closeUp, FRAME } from './closeUp'
import type { Point, Pose } from './types'

/** A golfer who is `body` tall from shoulders to ankles, leaning right or left. */
function golfer(x: number, shoulderY: number, body: number, lean = 1): Pose {
  const at = (dx: number, dy: number): Point => [x + dx * lean * body, shoulderY + dy * body]
  return {
    facing: lean > 0 ? 'right' : 'left',
    near: {
      shoulder: at(0, 0),
      elbow: null,
      wrist: null,
      hip: at(-0.2, 0.35),
      knee: at(-0.12, 0.65),
      ankle: at(-0.18, 1),
    },
    far: {
      shoulder: at(0, 0),
      elbow: null,
      wrist: null,
      hip: at(-0.2, 0.35),
      knee: null,
      ankle: null,
    },
  }
}

const phone = { src: '', width: 608, height: 1080 }

function expectNoBars({ image }: ReturnType<typeof closeUp>) {
  expect(image.x).toBeLessThanOrEqual(0)
  expect(image.y).toBeLessThanOrEqual(0)
  expect(image.x + image.width).toBeGreaterThanOrEqual(FRAME.width - 0.001)
  expect(image.y + image.height).toBeGreaterThanOrEqual(FRAME.height - 0.001)
}

test.each([1, -1])('a small golfer is made bigger and put in the middle (lean %d)', (lean) => {
  const pose = golfer(300, 500, 200, lean)
  const view = closeUp(phone, pose)
  const [x, top] = view.place(pose.near.shoulder)
  const [, bottom] = view.place(pose.near.ankle)
  expect(x).toBeCloseTo(FRAME.width / 2)
  expect((bottom - top) / FRAME.height).toBeCloseTo(1 / 1.8)
  expect(view.image.width / view.image.height).toBeCloseTo(phone.width / phone.height)
  expectNoBars(view)
})

test.each([
  ['left', 20, 500],
  ['right', 590, 500],
  ['top', 300, 60],
  ['bottom', 300, 870],
])('near the %s edge, the close-up stays inside the picture', (_, x, y) => {
  expectNoBars(closeUp(phone, golfer(x, y, 200)))
})

test('a golfer who is a bit too big for a narrow picture is zoomed in on, without bars', () => {
  const view = closeUp(phone, golfer(300, 300, 460))
  expect(view.image.width).toBeCloseTo(FRAME.width)
  expectNoBars(view)
})

test('a golfer who fills a narrow picture keeps their head and feet, with equal bars', () => {
  const pose = golfer(300, 270, 700)
  const { image, place } = closeUp(phone, pose)
  expect(image.x).toBeGreaterThan(0)
  expect(image.x * 2 + image.width).toBeCloseTo(FRAME.width)
  expect(place([300, 270 - 0.35 * 700])[1]).toBeGreaterThanOrEqual(0) // the top of the head
  expect(place([300, 270 + 1.12 * 700])[1]).toBeLessThanOrEqual(FRAME.height) // the feet
})
