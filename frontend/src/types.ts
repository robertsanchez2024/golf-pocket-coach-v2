// These match the JSON from POST /api/analyze (backend/analysis.py).
export interface SwingMetric {
    zone: 'hips' | 'knees';
    label: string;
    value: number;
    status: 'good' | 'low' | 'high';
    proRange: [number, number];
}

export interface AnalysisReport {
    metrics: SwingMetric[];
}

// What upload and analyze return when they fail.
export interface ApiError {
    error: string;
    code: string;
}

export interface SwingSession {
    id: number;
    date: string;
    club: string;
    metrics: SwingMetric[];
}