import { act, cleanup, fireEvent, render, screen, waitFor } from '@testing-library/react'
import { afterEach, beforeEach, expect, test, vi } from 'vitest'
import App from './App'
import type { AnalysisReport } from './types'

const MAX_BYTES = 100 * 1024 * 1024
const DROPPED = /couldn't reach the server/
const REPORT: AnalysisReport = {
  metrics: [
    { zone: 'hips', label: 'Hip hinge', value: 32.9, status: 'low', proRange: [35, 45] },
    { zone: 'knees', label: 'Knee flex', value: 18.2, status: 'good', proRange: [15, 25] },
  ],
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

beforeEach(() => {
  FakeXhr.sent = []
  fetchMock.mockReset()
  vi.stubGlobal('XMLHttpRequest', FakeXhr)
  vi.stubGlobal('fetch', fetchMock)
  render(<App />)
})

afterEach(() => {
  cleanup()
  vi.unstubAllGlobals()
})

const json = (status: number, body: unknown) => new Response(JSON.stringify(body), { status })
const input = () => screen.getByLabelText<HTMLInputElement>('Choose a video')
const button = (name: string) => screen.getByRole<HTMLButtonElement>('button', { name })
const isOff = (name: string) => button(name).getAttribute('aria-disabled') === 'true'
const errorText = () => screen.getByRole('alert').textContent

function choose(name = 'swing.mp4', size = 1000) {
  const file = new File(['x'], name)
  Object.defineProperty(file, 'size', { value: size })
  fireEvent.change(input(), { target: { files: [file] } })
}

/** Presses the button and has the upload succeed. */
async function upload(videoId = 'abc') {
  fireEvent.click(button('Upload video'))
  await act(async () => FakeXhr.sent.at(-1)!.answer(201, JSON.stringify({ videoId })))
}

test('there is nothing to upload and no angles at the start', () => {
  expect(isOff('Upload video')).toBe(true)
  expect(screen.queryByText('Hip hinge')).toBeNull()
})

test.each(['swing.avi', 'mp4', '.mp4'])('%s is refused before sending', (name) => {
  choose(name)
  expect(errorText()).toBe(`${name} isn't an MP4 or MOV. Choose an MP4 or MOV video.`)
  expect(isOff('Upload video')).toBe(true)
})

test.each(['.swing.MOV', 'swing..mp4'])('%s is accepted, like on the server', (name) => {
  choose(name)
  expect(errorText()).toBe('')
  expect(isOff('Upload video')).toBe(false)
})

test.each([
  ['avi', 1000],
  ['mp4', MAX_BYTES + 1],
])('each bad .%s in a row gets its own message, tied to the file picker', (ending, size) => {
  for (const name of [`first.${ending}`, `second.${ending}`]) {
    choose(name, size)
    expect(errorText()).toContain(name)
    expect(isOff('Upload video')).toBe(true)
  }
  const describedBy = input().getAttribute('aria-describedby')!.split(' ')
  expect(describedBy.map((id) => document.getElementById(id))).toContain(screen.getByRole('alert'))
})

test('a file over 100 MB is refused before sending', () => {
  choose('swing.mp4', MAX_BYTES + 1)
  expect(errorText()).toMatch(/over 100 MB/)
  expect(isOff('Upload video')).toBe(true)
})

test('a file of exactly 100 MB with a capital extension is accepted', () => {
  choose('IMG_1.MOV', MAX_BYTES)
  expect(errorText()).toBe('')
  expect(isOff('Upload video')).toBe(false)
})

test('a bad choice replaces the good one before it', () => {
  choose('swing.mp4')
  choose('notes.txt')
  expect(screen.queryByText('swing.mp4')).toBeNull()
  expect(isOff('Upload video')).toBe(true)
})

test('the button does nothing without a video or during an upload', () => {
  fireEvent.click(button('Upload video'))
  expect(FakeXhr.sent).toHaveLength(0)

  choose()
  fireEvent.click(button('Upload video'))
  fireEvent.click(button('Upload video'))
  expect(FakeXhr.sent).toHaveLength(1)
})

test('the button keeps keyboard focus through a failed upload', async () => {
  choose()
  button('Upload video').focus()
  fireEvent.click(button('Upload video'))
  expect(document.activeElement).toBe(button('Upload video'))
  await act(async () => FakeXhr.sent[0].onerror!())
  expect(document.activeElement).toBe(button('Upload again'))
})

test('canceling the file picker keeps the chosen video', () => {
  choose('swing.mp4')
  fireEvent.change(input(), { target: { files: [] } })
  expect(screen.getByText('swing.mp4')).toBeTruthy()
  expect(isOff('Upload video')).toBe(false)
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
  fireEvent.click(button('Upload video'))

  const [xhr] = FakeXhr.sent
  expect(xhr.method).toBe('POST')
  expect(xhr.url).toBe('/api/upload')
  expect((xhr.form!.get('file') as File).name).toBe('swing.mp4')
  act(() => xhr.upload.onprogress!({ lengthComputable: true, loaded: 42, total: 100 }))
  expect(screen.getByRole('progressbar').getAttribute('aria-valuenow')).toBe('42')
  expect(screen.getByText('42%')).toBeTruthy()
  expect(input().disabled).toBe(true)
  fireEvent.click(button('Upload video'))
  expect(FakeXhr.sent).toHaveLength(1)

  await act(async () => xhr.answer(201, '{"videoId": "abc"}'))
  expect(screen.getByRole('status').textContent).toMatch(/Reading your setup/)
  expect(screen.getByRole('progressbar').hasAttribute('aria-valuenow')).toBe(false)
  expect(input().disabled).toBe(true)
  expect(isOff('Upload video')).toBe(true)
  expect(fetchMock.mock.calls[0][0]).toBe('/api/analyze')
  expect(fetchMock.mock.calls[0][1]).toEqual({
    method: 'POST',
    headers: { 'Content-Type': 'application/json' }, // without it, Flask ignores the body
    body: '{"videoId":"abc"}',
  })

  await act(async () => finishAnalysis(json(200, REPORT)))
  expect(await screen.findByText('32.9°')).toBeTruthy()
  expect(screen.getByText('18.2°')).toBeTruthy()
  expect(screen.getByText('Pro range: 35° - 45°')).toBeTruthy()
  expect(screen.getAllByText('Provisional')).toHaveLength(2)
  expect(screen.queryByText(/^(good|low|high)$/i)).toBeNull()
  expect(input().disabled).toBe(false)
})

test("a problem with the video shows the server's message and needs another video", async () => {
  fetchMock.mockResolvedValueOnce(json(400, { error: 'No swing found.', code: 'no_setup' }))
  choose()
  await upload()
  await waitFor(() => expect(errorText()).toBe('No swing found.'))
  expect(screen.getByRole('status').textContent).toBe('')
  expect(isOff('Upload video')).toBe(true)

  choose()
  expect(errorText()).toBe('')
  expect(isOff('Upload video')).toBe(false)
})

test('an HTML error page during the upload gets a readable message and a retry', async () => {
  choose()
  fireEvent.click(button('Upload video'))
  await act(async () => FakeXhr.sent[0].answer(502, '<html>Bad gateway</html>'))
  expect(errorText()).toMatch(/couldn't read/)
  expect(isOff('Upload again')).toBe(false)
})

const HIPS = JSON.stringify(REPORT.metrics[0])
test.each([
  'null',
  '{"metrics": []}',
  `{"metrics": [${HIPS}, null]}`,
  `{"metrics": [${HIPS}, {"label": {}, "value": 18, "proRange": [15, 25]}]}`,
  `{"metrics": [${HIPS}, {"label": "Knee flex", "value": null, "proRange": [15, 25]}]}`,
  `{"metrics": [${HIPS}, {"label": "Knee flex", "value": 1e400, "proRange": [15, 25]}]}`, // Infinity
  `{"metrics": [${HIPS}, {"label": "Knee flex", "value": 18, "proRange": null}]}`,
  `{"metrics": [${HIPS}, {"label": "Knee flex", "value": 18, "proRange": [15]}]}`,
  `{"metrics": [${HIPS}, {"label": "Knee flex", "value": 18, "proRange": [15, "25"]}]}`,
])('a broken report shows an error instead of crashing: %s', async (body) => {
  fetchMock.mockResolvedValueOnce(new Response(body))
  choose()
  await upload()
  await waitFor(() => expect(errorText()).toMatch(/couldn't read/))
  expect(screen.queryByText('Hip hinge')).toBeNull()
  expect(button('Try again')).toBeTruthy()
})

test('a connection dropped during the upload uploads again', async () => {
  choose()
  fireEvent.click(button('Upload video'))
  await act(async () => FakeXhr.sent[0].onerror!())
  expect(errorText()).toMatch(DROPPED)

  fireEvent.click(button('Upload again'))
  expect(FakeXhr.sent).toHaveLength(2)
  expect(errorText()).toBe('')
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
  expect(await screen.findByText('32.9°')).toBeTruthy()
  expect(FakeXhr.sent).toHaveLength(1)
  expect(fetchMock.mock.calls[1][1]?.body).toBe('{"videoId":"abc"}')
  expect(errorText()).toBe('')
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
  expect(FakeXhr.sent).toHaveLength(2)
  await act(async () => FakeXhr.sent[1].answer(201, '{"videoId": "new-id"}'))
  expect(await screen.findByText('32.9°')).toBeTruthy()
  expect(fetchMock.mock.calls[1][1]?.body).toBe('{"videoId":"new-id"}')
})

test('choosing a second video clears the angles and uploads the new one', async () => {
  fetchMock.mockImplementation(async () => json(200, REPORT))
  choose('first.mp4')
  await upload('first-id')
  await screen.findByText('32.9°')

  choose('second.mov')
  expect(screen.queryByText('32.9°')).toBeNull()
  expect(screen.getByRole('status').textContent).toBe('')

  await upload('second-id')
  await screen.findByText('32.9°')
  expect((FakeXhr.sent[1].form!.get('file') as File).name).toBe('second.mov')
  expect(fetchMock.mock.calls[1][1]?.body).toBe('{"videoId":"second-id"}')
})
