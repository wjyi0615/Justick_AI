import React from 'react';

// A 30-day price trend with no axes: shape only, the card carries the numbers.
export default function Sparkline({ values, width = 120, height = 32, color = '#3b82f6' }) {
  const points = values.filter(Number.isFinite);
  if (points.length < 2) return null;
  const min = Math.min(...points), max = Math.max(...points), span = max - min || 1;
  const xy = points.map((value, index) => [index / (points.length - 1) * width, height - 2 - (value - min) / span * (height - 4)]);
  const [lastX, lastY] = xy.at(-1);
  return <svg className="sparkline" width={width} height={height} viewBox={`0 0 ${width} ${height}`} aria-hidden="true">
    <polyline points={xy.map(([x, y]) => `${x.toFixed(1)},${y.toFixed(1)}`).join(' ')} fill="none" stroke={color} strokeWidth="1.5" strokeLinejoin="round" />
    <circle cx={lastX} cy={lastY} r="2.5" fill={color} />
  </svg>;
}
