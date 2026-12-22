// The same limit as the server (backend/app.py), checked here so nobody waits for a doomed upload.
export const MAX_VIDEO_MB = 100

/** Says why the server would refuse this file, or returns null if it looks fine. */
export function findProblem(file: File): string | null {
  // The messages name the file, so screen readers also announce a second bad choice in a row.
  // The server goes by the name too. Browsers don't agree on the type they report for MOV.
  // Like the server, this doesn't count ".mp4" with nothing before it.
  if (!/[^.].*\.(mp4|mov)$/i.test(file.name)) {
    return `${file.name} isn't an MP4 or MOV. Choose an MP4 or MOV video.`
  }
  if (file.size > MAX_VIDEO_MB * 1024 * 1024) {
    return (
      `${file.name} is over ${MAX_VIDEO_MB} MB. ` +
      'Trim it, but keep the whole swing and a few seconds of you standing still before it.'
    )
  }
  return null
}

/** For example "24 MB", or "2.4 MB" for a small video. */
export function describeSize(bytes: number): string {
  return `${shownMb(bytes, 100)} MB`
}

/** For example "8 of 24 MB". `percent` is how much has been sent, from 0 to 100. */
export function describeSent(bytes: number, percent: number): string {
  return `${shownMb(bytes, percent)} of ${describeSize(bytes)}`
}

// Takes the percentage of the size as shown, rounded down. Rounding the two amounts separately
// could say "24 of 24 MB" while part of the video is still being sent.
function shownMb(bytes: number, percent: number): string {
  const mb = bytes / (1024 * 1024)
  const decimals = Math.round(mb * 10) < 100 ? 1 : 0
  const scale = 10 ** decimals
  const size = Math.max(1, Math.round(mb * scale))
  return (Math.floor((size * percent) / 100) / scale).toFixed(decimals)
}

/** For example "8 sec", "1 min" or "1 min 5 sec". */
export function describeLength(seconds: number): string {
  const total = Math.max(1, Math.round(seconds))
  const minutes = Math.floor(total / 60)
  const rest = total % 60
  if (minutes === 0) return `${rest} sec`
  return rest === 0 ? `${minutes} min` : `${minutes} min ${rest} sec`
}
