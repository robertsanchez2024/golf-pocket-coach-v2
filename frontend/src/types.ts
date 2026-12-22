// These match the JSON from POST /api/analyze (backend/analysis.py).
export interface SwingMetric {
  /** There's only an 'arms' metric when the near wrist can be seen. */
  zone: 'hips' | 'knees' | 'arms'
  label: string
  value: number
  status: 'good' | 'low' | 'high'
  proRange: [number, number]
}

/** The golfer's setup, the right way up. */
export interface SetupPicture {
  /** A data URL. */
  src: string
  width: number
  height: number
}

/** x and y in pixels of the SetupPicture. y grows downward. */
export type Point = [number, number]

/** Where the golfer's joints are. A joint is null if it's hidden or out of the picture. */
export interface Pose {
  /** The side of the picture the golfer looks toward. */
  facing: 'left' | 'right'
  /** The side of the body that faces the camera. */
  near: {
    shoulder: Point
    elbow: Point | null
    wrist: Point | null
    hip: Point
    knee: Point
    ankle: Point
  }
  far: {
    shoulder: Point
    elbow: Point | null
    wrist: Point | null
    hip: Point
    knee: Point | null
    ankle: Point | null
  }
}

export interface AnalysisReport {
  metrics: SwingMetric[]
  picture: SetupPicture
  pose: Pose
}

// What upload and analyze return when they fail.
export interface ApiError {
  error: string
  code: string
}
