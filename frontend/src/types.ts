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

// Every failed API call returns this.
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