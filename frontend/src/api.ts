import type { AnalysisReport, ApiError, Point, Pose, SetupPicture, SwingMetric } from './types'

// With no URL set, requests go to the site that served the page.
const API_URL: string = import.meta.env.VITE_API_URL ?? ''

/** A failed request. `code` is the server's own code, `connection_lost` or `bad_response`. */
export class RequestError extends Error {
  readonly code: string

  constructor(code: string, message: string) {
    super(message)
    this.code = code
  }
}

function connectionLost(): RequestError {
  return new RequestError(
    'connection_lost',
    "We couldn't reach the server. Check your connection, then try again.",
  )
}

/** Uploads a video and returns its ID. `onProgress` gets the exact percentage sent, not rounded. */
export function uploadVideo(file: File, onProgress: (percent: number) => void): Promise<string> {
  const form = new FormData()
  form.append('file', file)

  return new Promise((resolve, reject) => {
    // fetch has no simple way to report upload progress.
    const xhr = new XMLHttpRequest()
    xhr.upload.onprogress = (e) => {
      if (e.lengthComputable) onProgress((e.loaded * 100) / e.total)
    }
    xhr.onerror = () => reject(connectionLost())
    xhr.onload = () => {
      try {
        const ok = xhr.status >= 200 && xhr.status < 300
        resolve(readResponse(ok, xhr.responseText, isUpload).videoId)
      } catch (e) {
        reject(e)
      }
    }
    xhr.open('POST', `${API_URL}/api/upload`)
    xhr.send(form)
  })
}

export async function analyzeVideo(videoId: string): Promise<AnalysisReport> {
  let ok: boolean
  let body: string
  try {
    const response = await fetch(`${API_URL}/api/analyze`, {
      method: 'POST',
      headers: { 'Content-Type': 'application/json' },
      body: JSON.stringify({ videoId }),
    })
    ok = response.ok
    body = await response.text()
  } catch {
    throw connectionLost()
  }
  return readResponse(ok, body, isReport)
}

function readResponse<T>(ok: boolean, body: string, isExpected: (data: unknown) => data is T): T {
  const data = parseJson(body)
  if (ok && isExpected(data)) return data
  if (!ok && isApiError(data)) throw new RequestError(data.code, data.error)
  // Something between us and the server, such as a proxy, may have answered with its own page.
  throw new RequestError(
    'bad_response',
    "The server sent an answer we couldn't read. Wait a moment, then try again.",
  )
}

function parseJson(body: string): unknown {
  try {
    return JSON.parse(body)
  } catch {
    return undefined
  }
}

function isUpload(data: unknown): data is { videoId: string } {
  return typeof (data as { videoId?: unknown } | null)?.videoId === 'string'
}

function isReport(data: unknown): data is AnalysisReport {
  const report = data as Partial<AnalysisReport> | null
  const metrics: unknown = report?.metrics
  return (
    Array.isArray(metrics) &&
    metrics.length > 0 &&
    metrics.every(isMetric) &&
    isPicture(report?.picture) &&
    isPose(report?.pose) &&
    // The arm's line ends at the wrist.
    (isPoint(report.pose.near.wrist) || !metrics.some(({ zone }) => zone === 'arms'))
  )
}

// These check what the screen shows. A missing value would crash the whole page while it's drawn.

function isMetric(data: unknown): data is SwingMetric {
  const metric = data as Partial<SwingMetric> | null
  const range: unknown = metric?.proRange
  return (
    (metric?.zone === 'hips' || metric?.zone === 'knees' || metric?.zone === 'arms') &&
    typeof metric.label === 'string' &&
    Number.isFinite(metric.value) &&
    Array.isArray(range) &&
    range.length === 2 &&
    range.every(Number.isFinite)
  )
}

function isPicture(data: unknown): data is SetupPicture {
  const picture = data as Partial<SetupPicture> | null | undefined
  return (
    typeof picture?.src === 'string' &&
    Number.isFinite(picture.width) &&
    Number.isFinite(picture.height)
  )
}

function isPose(data: unknown): data is Pose {
  const pose = data as Partial<Pose> | null | undefined
  const { near, far } = pose ?? {}
  return [near?.shoulder, near?.hip, near?.knee, near?.ankle, far?.shoulder, far?.hip].every(
    isPoint,
  )
}

function isPoint(data: unknown): data is Point {
  return Array.isArray(data) && data.length === 2 && data.every(Number.isFinite)
}

function isApiError(data: unknown): data is ApiError {
  const error = data as Partial<ApiError> | null | undefined
  return typeof error?.error === 'string' && typeof error.code === 'string'
}
