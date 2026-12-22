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
