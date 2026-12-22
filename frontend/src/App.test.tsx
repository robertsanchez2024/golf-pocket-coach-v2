import { act, cleanup, fireEvent, render, screen, waitFor, within } from '@testing-library/react'
import { StrictMode } from 'react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import App from './App'
import { closeUp, middle } from './closeUp'
import type { AnalysisReport, Point, Pose } from './types'

const MAX_BYTES = 100 * 1024 * 1024
const DROPPED = /couldn't reach the server/
const UPLOADING = /^Uploading your video/
const READING = /^Reading your setup/
const REPORT: AnalysisReport = {
  metrics: [
    { zone: 'hips', label: 'Hip hinge', value: 32.9, status: 'low', proRange: [35, 45] },
    { zone: 'knees', label: 'Knee flex', value: 18.2, status: 'good', proRange: [15, 25] },
    { zone: 'arms', label: 'Arm hang', value: 7.1, status: 'good', proRange: [0, 15] },
  ],
  picture: { src: 'data:image/jpeg;base64,', width: 608, height: 1080 },
  pose: {
    facing: 'right',
    near: {
      shoulder: [320, 400],
      elbow: [350, 480], // bent, so it's not on the line from shoulder to wrist
      wrist: [340, 560],
      hip: [250, 540],
      knee: [280, 680],
      ankle: [250, 820],
    },
    far: {
      shoulder: [325, 402],
      elbow: null,
      wrist: null,
      hip: [252, 541],
      knee: null,
      ankle: [262, 815],
    },
  },
}

/** Stands in for the browser's XMLHttpRequest. Each test decides when and how it answers. */
class FakeXhr {
  static sent: FakeXhr[] = []
  upload: { onprogress?: (e: Partial<ProgressEvent>) => void } = {}
  onload?: () => void
  onerror?: () => void
  status = 0
  responseText = ''
  method = ''
  url = ''
  form?: FormData

  open(method: string, url: string) {
    this.method = method
    this.url = url
  }
  send(form: FormData) {
    this.form = form
    FakeXhr.sent.push(this)
  }
  answer(status: number, body: string) {
    this.status = status
    this.responseText = body
    this.onload?.()
  }
}

const fetchMock = vi.fn<typeof fetch>()
// jsdom has neither of these.
const createObjectURL = vi.fn<typeof URL.createObjectURL>()
const revokeObjectURL = vi.fn<typeof URL.revokeObjectURL>()

beforeEach(() => {
  FakeXhr.sent = []
  fetchMock.mockReset()
  let urls = 0
  createObjectURL.mockReset().mockImplementation(() => `blob:${++urls}`)
  revokeObjectURL.mockReset()
  Object.assign(URL, { createObjectURL, revokeObjectURL })
  vi.stubGlobal('XMLHttpRequest', FakeXhr)
  vi.stubGlobal('fetch', fetchMock)
  render(<App />)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status })
const input = () => screen.getByLabelText<HTMLInputElement>(/^Choose a(nother)? video$/)
const button = (name: string) => screen.getByRole<HTMLButtonElement>('button', { name })
const canUpload = () => screen.queryByRole('button', { name: 'Analyze my swing' }) !== null
const title = () => screen.getByRole('heading', { level: 1 })
const step = (label: RegExp) => screen.getByText(label, { selector: 'li p' }).closest('li')!

/** Whether a step is done. The green check and the words for screen readers must agree. */
function isDone(label: RegExp) {
  const said = /, done/.test(step(label).textContent)
  expect(within(step(label)).queryByTestId('check') !== null).toBe(said)
  return said
}

const preview = () => screen.queryByLabelText<HTMLVideoElement>('Preview of your video')
const skeletons = () => screen.queryAllByTestId('skeleton')
const steps = () => screen.queryByTestId('steps')

/**
 * jsdom runs no animations, so this ends one by hand. It has no AnimationEvent either, which makes
 * React listen for the old name.
 */
const endAnimation = (element: Element) =>
  fireEvent(element, new Event('webkitAnimationEnd', { bubbles: true }))

/** Ends the last animation of the change to the results. */
const finishAnimations = () => endAnimation(input().closest('[class*=appear]')!)

/** Tailwind isn't loaded in these tests, so this goes by the class that hides the preview. */
const previewShows = () => preview() !== null && preview()!.closest('.invisible') === null

/** Has the browser read the details of the video, and then its first picture. */
function loadPreview({ videoWidth = 1080, duration = 8.2, picture = true } = {}) {
  const video = preview()!
  Object.defineProperties(video, {
    videoWidth: { value: videoWidth, configurable: true },
    duration: { value: duration, configurable: true },
  })
  fireEvent.loadedMetadata(video)
  if (picture) fireEvent.loadedData(video)
}

const errorText = () => screen.getByRole('alert').textContent

/** The elements a screen reader reads out along with this one. */
function describes(element: HTMLElement) {
  const ids = element.getAttribute('aria-describedby')!.split(' ')
  return ids.map((id) => document.getElementById(id))
}

function choose(name = 'swing.mp4', size = 1000) {
  const file = new File(['x'], name)
  Object.defineProperty(file, 'size', { value: size })
  fireEvent.change(input(), { target: { files: [file] } })
  return file
}

/** Presses the button and has the upload succeed. */
async function upload(videoId = 'abc') {
  fireEvent.click(button('Analyze my swing'))
  await act(async () => FakeXhr.sent.at(-1)!.answer(201, JSON.stringify({ videoId })))
}

test('there is nothing to upload and no angles at the start', () => {
  expect(canUpload()).toBe(false)
  expect(screen.queryByText('Hip hinge')).toBeNull()
})

test.each(['swing.avi', 'mp4', '.mp4'])('%s is refused before sending', (name) => {
  choose(name)
  expect(errorText()).toBe(`${name} isn't an MP4 or MOV. Choose an MP4 or MOV video.`)
  expect(canUpload()).toBe(false)
})

test.each(['.swing.MOV', 'swing..mp4'])('%s is accepted, like on the server', (name) => {
  choose(name)
  expect(errorText()).toBe('')
  expect(canUpload()).toBe(true)
})

test.each([
  ['avi', 1000],
  ['mp4', MAX_BYTES + 1],
])('each bad .%s in a row gets its own message, tied to the file picker', (ending, size) => {
  for (const name of [`first.${ending}`, `second.${ending}`]) {
    choose(name, size)
    expect(errorText()).toContain(name)
    expect(canUpload()).toBe(false)
  }
  expect(describes(input())).toContain(screen.getByRole('alert'))
})

test('a file over 100 MB is refused before sending', () => {
  choose('swing.mp4', MAX_BYTES + 1)
  expect(errorText()).toMatch(/over 100 MB/)
  expect(canUpload()).toBe(false)
})

test('a file of exactly 100 MB with a capital extension is accepted', () => {
  choose('IMG_1.MOV', MAX_BYTES)
  expect(errorText()).toBe('')
  expect(canUpload()).toBe(true)
})

test('a bad choice replaces the good one before it', () => {
  choose('swing.mp4')
  choose('notes.txt')
  expect(screen.queryByText('swing.mp4')).toBeNull()
  expect(canUpload()).toBe(false)
})

test('choosing a different video before uploading moves focus back to the main button', () => {
  choose('swing.mp4')
  input().focus()
  choose('swing.mp4')
  expect(document.activeElement).toBe(button('Analyze my swing'))
})

test('the progress never says 100% while part of the video is still being sent', () => {
  choose()
  fireEvent.click(button('Analyze my swing'))
  const sent = (loaded: number) =>
    act(() => FakeXhr.sent[0].upload.onprogress!({ lengthComputable: true, loaded, total: 1000 }))
  sent(999)
  expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('99')
  sent(1000)
  expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('100')
  expect(isDone(UPLOADING)).toBe(false)
  expect(isDone(READING)).toBe(false)
})

test('a double tap uploads once', () => {
  choose()
  const upload = button('Analyze my swing')
  fireEvent.click(upload)
  fireEvent.click(upload)
  expect(FakeXhr.sent).toHaveLength(1)
})

test('focus follows the screens through a failed upload, a retry and the results', async () => {
  fetchMock.mockResolvedValueOnce(json(200, REPORT))
  expect(document.activeElement).toBe(document.body) // nothing is focused before the person acts
  choose()
  expect(document.activeElement).toBe(button('Analyze my swing'))
  fireEvent.click(button('Analyze my swing'))
  expect(document.activeElement).toBe(title())

  await act(async () => FakeXhr.sent[0].onerror!())
  expect(document.activeElement).toBe(button('Upload again'))
  expect(describes(button('Upload again'))).toContain(screen.getByRole('alert'))

  fireEvent.click(button('Upload again'))
  await act(async () => FakeXhr.sent[1].answer(201, '{"videoId": "abc"}'))
  await screen.findByText('32.9°')
  expect(title().textContent).toBe('Your setup')
  expect(document.activeElement).toBe(title())
})

test('choosing from the results moves focus to the next step', async () => {
  fetchMock.mockImplementation(async () => json(200, REPORT))
  choose()
  await upload()
  await screen.findByText('32.9°')
  choose('second.mp4')
  expect(document.activeElement).toBe(button('Analyze my swing'))

  await upload()
  await screen.findByText('32.9°')
  choose('notes.txt')
  expect(errorText()).toContain('notes.txt')
  expect(document.activeElement).toBe(input())
})

test('canceling the file picker keeps the chosen video', () => {
  choose('swing.mp4')
  fireEvent.change(input(), { target: { files: [] } })
  expect(screen.getByText('swing.mp4')).toBeTruthy()
  expect(canUpload()).toBe(true)
})

test('the input is emptied after each choice, so the same file can be chosen again', () => {
  const setValue = vi.fn()
  Object.defineProperty(input(), 'value', { set: setValue, get: () => '', configurable: true })
  choose()
  expect(setValue).toHaveBeenLastCalledWith('')
})

test('shows upload progress, then reading, then the angles without a verdict', async () => {
  let finishAnalysis!: (response: Response) => void
  fetchMock.mockReturnValueOnce(new Promise((resolve) => (finishAnalysis = resolve)))
  choose()
  fireEvent.click(button('Analyze my swing'))

  const [xhr] = FakeXhr.sent
  expect(xhr.method).toBe('POST')
  expect(xhr.url).toBe('/api/upload')
  expect((xhr.form!.get('file') as File).name).toBe('swing.mp4')
  act(() => xhr.upload.onprogress!({ lengthComputable: true, loaded: 42, total: 100 }))
  expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('42')
  expect(screen.getByText('42%')).toBeTruthy()
  expect(screen.getByRole('status').textContent).toBe('Uploading your video')
  expect(title().textContent).toBe('Working on your video')
  expect(screen.queryByRole('button')).toBeNull()
  expect(screen.queryByLabelText(/^Choose/)).toBeNull()

  // Everything is sent, but the server hasn't said it has the video yet.
  act(() => xhr.upload.onprogress!({ lengthComputable: true, loaded: 100, total: 100 }))
  expect(isDone(UPLOADING)).toBe(false)
  expect(step(UPLOADING).getAttribute('aria-current')).toBe('step')
  expect(skeletons()).toHaveLength(0)

  await act(async () => xhr.answer(201, '{"videoId": "abc"}'))
  expect(screen.getByRole('status').textContent).toMatch(/^Reading your setup.*about 10 seconds/)
  expect(isDone(UPLOADING)).toBe(true)
  expect(isDone(READING)).toBe(false)
  expect(step(READING).getAttribute('aria-current')).toBe('step')
  expect(steps()!.getAttribute('aria-hidden')).toBeNull()
  expect(skeletons()).toHaveLength(4)
  for (const skeleton of skeletons()) expect(skeleton.getAttribute('aria-hidden')).toBe('true')
  expect(screen.queryByRole('progressbar')).toBeNull()
  expect(screen.queryByText(/%/)).toBeNull()
  expect(fetchMock.mock.calls[0][0]).toBe('/api/analyze')
  expect(fetchMock.mock.calls[0][1]).toEqual({
    method: 'POST',
    headers: { 'Content-Type': 'application/json' }, // without it, Flask ignores the body
    body: '{"videoId":"abc"}',
  })

  await act(async () => finishAnalysis(json(200, REPORT)))
  expect(await screen.findByText('32.9°')).toBeTruthy()
  expect(screen.getByText('18.2°')).toBeTruthy()
  expect(screen.getByText('7.1°')).toBeTruthy()
  expect(screen.getByText('Pro range: 35° - 45°')).toBeTruthy()
  const provisional = screen.getAllByText('Provisional')
  expect(provisional.filter((text) => !text.closest('[aria-hidden]'))).toHaveLength(3)
  expect(screen.queryByText(/^(good|low|high)$/i)).toBeNull()
  expect(screen.getByRole('status').textContent).toMatch(/^Done/)
  expect(input()).toBeTruthy()
})

test('the steps turn into the results, hidden from screen readers, and then go away', async () => {
  let finishAnalysis!: (response: Response) => void
  fetchMock.mockReturnValueOnce(new Promise((resolve) => (finishAnalysis = resolve)))
  choose()
  await upload()
  const before = { steps: steps(), skeletons: skeletons() }
  await act(async () => finishAnalysis(json(200, REPORT)))

  // Still the same elements, or there would be nothing to animate.
  expect(steps()).toBe(before.steps)
  expect(skeletons()).toHaveLength(4)
  skeletons().forEach((skeleton, i) => expect(skeleton).toBe(before.skeletons[i]))
  // There are three angles, so the whole fourth card fades away. With reduced motion, it's just gone.
  const leaving = skeletons().map((skeleton) => skeleton.parentElement!.className.includes('leave'))
  expect(leaving).toEqual([false, false, false, true])
  const placeholder = skeletons()[3].parentElement!
  expect(placeholder.classList.contains('motion-reduce:hidden')).toBe(true)
  expect(button('Show all').classList.contains('col-span-2')).toBe(true) // never next to an angle
  expect(isDone(READING)).toBe(true)
  // The results are already there for a screen reader, and nothing that's leaving is.
  expect(steps()!.getAttribute('aria-hidden')).toBe('true')
  expect(screen.getByText('Working on your video').getAttribute('aria-hidden')).toBe('true')
  expect(screen.getAllByRole('heading').map((h) => h.textContent)).toEqual([
    'Your setup',
    'Hip hinge',
    'Knee flex',
    'Arm hang',
  ])
  expect(document.activeElement).toBe(title())

  endAnimation(input()) // an animation inside the button is not the last one
  expect(steps()).toBe(before.steps)
  finishAnimations()
  expect(steps()).toBeNull()
  expect(skeletons()).toHaveLength(0)
  expect(placeholder.isConnected).toBe(false)
  expect(screen.queryByText('Working on your video')).toBeNull()
  expect(screen.getByText('32.9°')).toBeTruthy()
  expect(document.activeElement).toBe(title())
})

test('the steps are back for a second video', async () => {
  fetchMock.mockImplementation(async () => json(200, REPORT))
  choose()
  await upload()
  await screen.findByText('32.9°')
  finishAnimations()
  choose()
  fireEvent.click(button('Analyze my swing'))
  expect(isDone(UPLOADING)).toBe(false)
  expect(isDone(READING)).toBe(false)
  expect(steps()!.getAttribute('aria-hidden')).toBeNull()
})

test("a problem with the video shows the server's message and needs another video", async () => {
  fetchMock.mockResolvedValueOnce(json(400, { error: 'No swing found.', code: 'no_setup' }))
  choose()
  await upload()
  await waitFor(() => expect(errorText()).toBe('No swing found.'))
  expect(screen.getByRole('status').textContent).toBe('')
  expect(screen.queryByRole('button')).toBeNull()
  expect(document.activeElement).toBe(input())
  expect(title().textContent).toBe('Film a swing')
  expect(preview()).toBeNull()

  choose()
  expect(errorText()).toBe('')
  expect(canUpload()).toBe(true)
})

test('an HTML error page during the upload gets a readable message and a retry', async () => {
  choose()
  fireEvent.click(button('Analyze my swing'))
  await act(async () => FakeXhr.sent[0].answer(502, '<html>Bad gateway</html>'))
  expect(errorText()).toMatch(/couldn't read/)
  expect(button('Upload again')).toBeTruthy()
})

const [HIPS, KNEES, ARMS] = REPORT.metrics
const { picture: PICTURE, pose: POSE } = REPORT
test.each(
  [
    null,
    { ...REPORT, metrics: [] },
    ...[
      null,
      { ...KNEES, zone: 'feet' },
      { ...KNEES, label: {} },
      { ...KNEES, value: null },
      { ...KNEES, value: 'HUGE' },
      { ...KNEES, proRange: null },
      { ...KNEES, proRange: [15] },
      { ...KNEES, proRange: [15, '25'] },
    ].map((knees) => ({ ...REPORT, metrics: [HIPS, knees] })),
    { ...REPORT, picture: undefined },
    { ...REPORT, picture: { ...PICTURE, src: null } },
    { ...REPORT, picture: { ...PICTURE, width: '608' } },
    { ...REPORT, picture: { ...PICTURE, height: null } },
    { ...REPORT, pose: undefined },
    { ...REPORT, pose: { ...POSE, far: undefined } },
    { ...REPORT, pose: { ...POSE, far: { ...POSE.far, hip: null } } },
    { ...REPORT, pose: { ...POSE, near: { ...POSE.near, knee: null } } },
    { ...REPORT, pose: { ...POSE, near: { ...POSE.near, ankle: [250] } } },
    { ...REPORT, pose: { ...POSE, near: { ...POSE.near, shoulder: [320, 'HUGE'] } } },
    { ...REPORT, pose: { ...POSE, near: { ...POSE.near, wrist: null } } }, // but has an arm hang
    // JSON reads 1e400 as Infinity.
  ].map((report) => JSON.stringify(report).replace('"HUGE"', '1e400')),
)('a broken report shows an error instead of crashing: %s', async (body) => {
  fetchMock.mockResolvedValueOnce(new Response(body))
  choose()
  await upload()
  await waitFor(() => expect(errorText()).toMatch(/couldn't read/))
  expect(screen.queryByText('Hip hinge')).toBeNull()
  expect(button('Try again')).toBeTruthy()
})

const linesShown = () =>
  ['hips', 'knees', 'arms'].filter(
    (zone) => screen.queryByTestId(`${zone}-lines`)?.classList.contains('opacity-0') === false,
  )
const pressed = () =>
  screen.getAllByRole('button', { pressed: true }).map((selected) => selected.textContent)

test('each card shows its own lines on the setup picture, and one shows them all', async () => {
  fetchMock.mockImplementation(async () => json(200, REPORT))
  choose()
  await upload()
  await screen.findByText('32.9°')
  const picture = screen.getByRole('img', { name: /^You at setup/ })
  expect(picture.querySelector('image')!.getAttribute('href')).toBe(PICTURE.src)
  expect([linesShown(), pressed()]).toEqual([['hips'], ['Hip hinge']])

  fireEvent.click(button('Knee flex'))
  expect([linesShown(), pressed()]).toEqual([['knees'], ['Knee flex']])
  finishAnimations()
  expect([linesShown(), pressed()]).toEqual([['knees'], ['Knee flex']])
  fireEvent.click(button('Arm hang'))
  expect([linesShown(), pressed()]).toEqual([['arms'], ['Arm hang']])
  fireEvent.click(button('Show all'))
  expect([linesShown(), pressed()]).toEqual([['hips', 'knees', 'arms'], ['Show all']])
  fireEvent.click(button('Hip hinge'))
  expect([linesShown(), pressed()]).toEqual([['hips'], ['Hip hinge']])

  fireEvent.click(button('Show all'))
  choose()
  await upload()
  await screen.findByText('32.9°')
  expect(linesShown()).toEqual(['hips'])
})

test('there are four skeletons even with more cards than that', async () => {
  const metrics = [HIPS, KNEES, ARMS, HIPS, KNEES, ARMS]
  fetchMock.mockResolvedValueOnce(json(200, { ...REPORT, metrics }))
  choose()
  await upload()
  expect(await screen.findAllByText('32.9°')).toHaveLength(2)
  expect(skeletons()).toHaveLength(4)
})

test.each([
  ['a hidden wrist', { ...POSE, near: { ...POSE.near, wrist: null } }],
  ['a wrist we could not measure', POSE],
])('without an arm hang (%s), the other angles still show', async (_, pose) => {
  fetchMock.mockResolvedValueOnce(json(200, { ...REPORT, metrics: [HIPS, KNEES], pose }))
  choose()
  await upload()
  await screen.findByText('32.9°')
  expect(skeletons()).toHaveLength(2)
  expect(screen.queryByText(ARMS.label)).toBeNull()
  fireEvent.click(button('Show all'))
  expect(linesShown()).toEqual(['hips', 'knees'])
  expect(screen.queryByTestId('arms-lines')).toBeNull()
})

test('the whole video waits greyed out above the skeletons until the setup covers it', async () => {
  let finishAnalysis!: (response: Response) => void
  fetchMock.mockReturnValueOnce(new Promise((resolve) => (finishAnalysis = resolve)))
  const waiting = () => screen.queryByTestId('waiting-picture')
  const file = choose()
  fireEvent.click(button('Analyze my swing'))
  expect(waiting()).toBeNull()
  await act(async () => FakeXhr.sent[0].answer(201, '{"videoId": "abc"}'))

  const box = waiting()!
  const video = box.querySelector('video')!
  expect(box.getAttribute('aria-hidden')).toBe('true')
  expect(createObjectURL).toHaveBeenLastCalledWith(file)
  expect(video.src).toBe('blob:2#t=0.001')
  // A plain grey box until there's a picture.
  expect(video.classList.contains('opacity-0')).toBe(true)
  Object.defineProperty(video, 'videoWidth', { value: 1080 })
  fireEvent.loadedData(video)
  expect(video.classList.contains('opacity-0')).toBe(false)
  fireEvent.error(video)
  expect(video.classList.contains('opacity-0')).toBe(true)

  await act(async () => finishAnalysis(json(200, REPORT)))
  expect(waiting()).toBe(box) // still there for the setup to fade in over
  expect(screen.getByRole('img', { name: /^You at setup/ })).toBeTruthy()
  finishAnimations()
  expect(waiting()).toBeNull()
  expect(revokeObjectURL).toHaveBeenLastCalledWith('blob:2')
})

const mirror = (point: Point | null) => point && [PICTURE.width - point[0], point[1]]
const mirrorSide = (side: Pose['near'] | Pose['far']) =>
  Object.fromEntries(Object.entries(side).map(([joint, point]) => [joint, mirror(point)]))
const mirrorPose = ({ near, far }: Pose) =>
  ({ facing: 'left', near: mirrorSide(near), far: mirrorSide(far) }) as Pose
const HANDS_CLOSE: Pose = { ...POSE, near: { ...POSE.near, wrist: [305, 560] } }

test.each([
  ['facing right', POSE, ['1', '1', '0']],
  ['facing left', mirrorPose(POSE), ['0', '0', '1']],
  ['facing right with the hands close', HANDS_CLOSE, ['1', '1', '1']],
  ['facing left with the hands close', mirrorPose(HANDS_CLOSE), ['0', '0', '0']],
])('the lines join the measured joints of a golfer %s', async (_, pose, sweeps) => {
  fetchMock.mockResolvedValueOnce(json(200, { ...REPORT, pose }))
  choose()
  await upload()
  await screen.findByText('32.9°')

  const { place } = closeUp(PICTURE, pose)
  const { near, far } = pose
  const dots = (zone: string) =>
    [...screen.getByTestId(`${zone}-lines`).querySelectorAll('circle')].map((dot) =>
      ['cx', 'cy'].map((name) => Number(dot.getAttribute(name))),
    )
  expect(dots('hips')).toEqual([
    place(middle(near.hip, far.hip)),
    place(middle(near.shoulder, far.shoulder)),
  ])
  expect(dots('knees')).toEqual([near.hip, near.knee, near.ankle].map(place))
  expect(dots('arms')).toEqual([near.shoulder, near.wrist!].map(place))

  // Each arc must open from 0 degrees toward the body. Clockwise is 1.
  const arcs = [...document.querySelectorAll('path[d*=A]')].map((arc) => arc.getAttribute('d')!)
  expect(arcs.map((d) => /A\S+ \S+ 0 0 (\d)/.exec(d)![1])).toEqual(sweeps)

  // The arm's arc goes from straight below the shoulder to the line to the wrist.
  const [startX, startY, , , , , , endX, endY] = arcs[2].match(/-?[\d.]+/g)!.map(Number)
  const [shoulder, wrist] = [near.shoulder, near.wrist!].map(place)
  expect(startX).toBeCloseTo(shoulder[0])
  expect(startY).toBeGreaterThan(shoulder[1])
  const slope = (x: number, y: number) => (x - shoulder[0]) / (y - shoulder[1])
  expect(endY).toBeGreaterThan(shoulder[1])
  expect(slope(endX, endY)).toBeCloseTo(slope(...wrist))
})

test('a connection dropped during the upload uploads again', async () => {
  choose()
  fireEvent.click(button('Analyze my swing'))
  await act(async () => FakeXhr.sent[0].onerror!())
  expect(errorText()).toMatch(DROPPED)
  expect(screen.getByText('swing.mp4')).toBeTruthy()
  expect(title().textContent).toBe("Your video isn't analyzed yet")
  expect(screen.getByRole('status').textContent).toBe('')
  expect(screen.queryByTestId('check')).toBeNull()

  fireEvent.click(button('Upload again'))
  expect(FakeXhr.sent).toHaveLength(2)
  expect(screen.queryByRole('alert')).toBeNull()
})

test.each([
  ['a dropped connection', DROPPED, () => Promise.reject(new TypeError('Failed to fetch'))],
  ['a server error', /^Oops\.$/, async () => json(500, { error: 'Oops.', code: 'server_error' })],
  ['an HTML page', /couldn't read/, async () => new Response('<html>', { status: 502 })],
])('after %s, the analysis is retried without uploading again', async (_, message, fail) => {
  fetchMock.mockImplementationOnce(fail).mockResolvedValueOnce(json(200, REPORT))
  choose()
  await upload()

  const retry = await screen.findByRole('button', { name: 'Try again' })
  expect(errorText()).toMatch(message)
  fireEvent.click(retry)
  expect(isDone(UPLOADING)).toBe(true)
  expect(await screen.findByText('32.9°')).toBeTruthy()
  expect(FakeXhr.sent).toHaveLength(1)
  expect(fetchMock.mock.calls[1][1]?.body).toBe('{"videoId":"abc"}')
  expect(screen.queryByRole('alert')).toBeNull()
})

test('a video the server no longer has is uploaded again', async () => {
  fetchMock
    .mockResolvedValueOnce(json(404, { error: 'Upload it again.', code: 'video_not_found' }))
    .mockResolvedValueOnce(json(200, REPORT))
  choose()
  await upload('old-id')

  const retry = await screen.findByRole('button', { name: 'Upload again' })
  expect(errorText()).toBe('Upload it again.')
  fireEvent.click(retry)
  expect(isDone(UPLOADING)).toBe(false)
  expect(FakeXhr.sent).toHaveLength(2)
  await act(async () => FakeXhr.sent[1].answer(201, '{"videoId": "new-id"}'))
  expect(await screen.findByText('32.9°')).toBeTruthy()
  expect(fetchMock.mock.calls[1][1]?.body).toBe('{"videoId":"new-id"}')
})

test('canceling the file picker keeps the angles', async () => {
  fetchMock.mockResolvedValueOnce(json(200, REPORT))
  choose()
  await upload()
  await screen.findByText('32.9°')
  fireEvent.change(input(), { target: { files: [] } })
  expect(screen.getByText('32.9°')).toBeTruthy()
})

test('choosing a second video clears the angles and uploads the new one', async () => {
  fetchMock.mockImplementation(async () => json(200, REPORT))
  choose('first.mp4')
  await upload('first-id')
  await screen.findByText('32.9°')

  choose('second.mov')
  expect(screen.queryByText('32.9°')).toBeNull()
  expect(screen.getByRole('status').textContent).toBe('Your video is ready')

  await upload('second-id')
  await screen.findByText('32.9°')
  expect((FakeXhr.sent[1].form!.get('file') as File).name).toBe('second.mov')
  expect(fetchMock.mock.calls[1][1]?.body).toBe('{"videoId":"second-id"}')
})

test('a good choice replaces the filming tips with the video, and sends nothing', () => {
  expect(title().textContent).toBe('Film a swing')
  document.documentElement.scrollTop = 200
  choose('swing.mp4', 24 * 1024 * 1024)
  expect(document.documentElement.scrollTop).toBe(0) // or the title could be out of view
  expect(title().textContent).toBe('Your video is ready')
  expect(screen.getByRole('status').textContent).toBe('Your video is ready')
  expect(screen.getByTestId('check')).toBeTruthy()
  expect(screen.queryByText(/^Keep your whole body/)).toBeNull()
  expect(preview()!.src).toBe('blob:1#t=0.001')
  expect(screen.getByText('24 MB')).toBeTruthy()

  loadPreview({ duration: 65.4 })
  expect(previewShows()).toBe(true)
  expect(screen.getByText('1 min 5 sec, 24 MB')).toBeTruthy()
  expect(FakeXhr.sent).toHaveLength(0)
  expect(fetchMock).not.toHaveBeenCalled()
})

test('the preview stays hidden until there is a picture, for each video', () => {
  choose()
  expect(previewShows()).toBe(false)
  loadPreview({ picture: false })
  expect(previewShows()).toBe(false)
  expect(screen.getByText('8 sec, 0.1 MB')).toBeTruthy()
  loadPreview()
  expect(previewShows()).toBe(true)
  choose()
  expect(previewShows()).toBe(false)
})

test('a second file with the same name is the one previewed and sent', () => {
  const first = choose()
  loadPreview()
  const second = choose()
  expect(createObjectURL.mock.calls).toEqual([[first], [second]])
  expect(createObjectURL.mock.calls[1][0]).toBe(second)
  expect(screen.queryByText(/sec/)).toBeNull()
  loadPreview({ duration: 5 })
  expect(previewShows()).toBe(true)
  expect(screen.getByText(/^5 sec/)).toBeTruthy()
  expect(FakeXhr.sent).toHaveLength(0)
  expect(fetchMock).not.toHaveBeenCalled()
  fireEvent.click(button('Analyze my swing'))
  expect(FakeXhr.sent).toHaveLength(1)
  expect(FakeXhr.sent[0].form!.get('file')).toBe(second)
})

test.each([
  [9.94, 59.6, '1 min, 9.9 MB'],
  [9.96, 8.2, '8 sec, 10 MB'],
])('%d MB and %d seconds read as %s', (mb, duration, text) => {
  choose('swing.mp4', mb * 1024 * 1024)
  loadPreview({ duration })
  expect(screen.getByText(text)).toBeTruthy()
})

test.each([NaN, Infinity])('a length of %s is left out', (duration) => {
  choose('swing.mp4', 300 * 1024)
  loadPreview({ duration })
  expect(previewShows()).toBe(true)
  expect(screen.getByText('0.3 MB')).toBeTruthy()
})

test('the preview is released when the video changes and when the screen closes', () => {
  choose()
  expect(revokeObjectURL).not.toHaveBeenCalled()
  choose()
  expect(revokeObjectURL.mock.calls).toEqual([['blob:1']])
  expect(preview()!.src).toBe('blob:2#t=0.001')
  fireEvent.click(button('Analyze my swing'))
  expect(revokeObjectURL.mock.calls).toEqual([['blob:1'], ['blob:2']])
  expect(createObjectURL).toHaveBeenCalledTimes(2)
})

test('the preview uses a live URL in StrictMode, which runs effects twice', () => {
  cleanup()
  render(
    <StrictMode>
      <App />
    </StrictMode>,
  )
  choose()
  const url = preview()!.src.replace('#t=0.001', '')
  expect(createObjectURL).toHaveLastReturnedWith(url)
  expect(revokeObjectURL).not.toHaveBeenCalledWith(url)
})

test.each([
  ['a video it cannot open', () => fireEvent.error(preview()!)],
  ['only the sound', () => loadPreview({ videoWidth: 0, picture: false })],
])('with %s, the name and size show without a preview until the next video', (_, fail) => {
  choose('swing.mov', 5 * 1024 * 1024)
  fail()
  expect(preview()).toBeNull()
  expect(screen.getByText('swing.mov')).toBeTruthy()
  expect(screen.getByText(/5\.0 MB$/)).toBeTruthy()
  expect(canUpload()).toBe(true)

  choose('swing.mov', 5 * 1024 * 1024)
  expect(preview()!.src).toBe('blob:2#t=0.001')
  expect(screen.getByText('5.0 MB')).toBeTruthy() // without the length of the old video
})

test.each([
  [24.4, 999, '23 of 24 MB'],
  [24.4, 1000, '24 of 24 MB'],
  [24.6, 1000, '25 of 25 MB'],
  [10.49, 99, '1 of 10 MB'],
  [91.49, 899.9, '82 of 91 MB'],
  [49.51, 980, '48 of 50 MB'],
  [0, 0, '0.0 of 0.0 MB'],
  [0.5, 420, '0.2 of 0.5 MB'],
])('of a %d MB video, %d of 1000 sent shows as %s', (mb, loaded, text) => {
  choose('swing.mp4', mb * 1024 * 1024)
  fireEvent.click(button('Analyze my swing'))
  act(() => FakeXhr.sent[0].upload.onprogress!({ lengthComputable: true, loaded, total: 1000 }))
  expect(screen.getByText(text)).toBeTruthy()
  expect(screen.getByText('Keep this page open')).toBeTruthy()
})
