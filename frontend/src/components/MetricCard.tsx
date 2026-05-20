import type { SwingMetric } from '../types';

function MetricCard({ label, value, status, proRange }: SwingMetric) {
    let colorClass;
if (status === "good") {
    colorClass = "bg-green-100 border-green-500";
} else {
    colorClass = "bg-red-100 border-red-500";
}
    return (
    <div className={`border-2 rounded-lg p-4 ${colorClass}`}>
        <h3>{label}</h3>
        <p>{value}°</p>
        <p>{status}</p>
        <p>Pro range: {proRange[0]}° - {proRange[1]}°</p>
    </div>
);
}


export default MetricCard;