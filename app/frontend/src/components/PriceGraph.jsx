import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { number } from '../lib/api';

export function label(value, period) {
  if (period === 'monthly') return `${value.slice(0, 4)}년 ${Number(value.slice(5))}월`;
  if (period === 'weekly') return `${value.slice(0, 4)}년 ${Number(value.slice(5))}주`;
  return `${Number(value.slice(5, 7))}월 ${Number(value.slice(8))}일`;
}

// Same keys as the API's SQLite strftime('%Y-%W') and '%Y-%m'.
export function periodKey(date, period) {
  if (period === 'daily') return date;
  if (period === 'monthly') return date.slice(0, 7);
  const day = new Date(`${date}T00:00:00Z`);
  const dayOfYear = Math.round((day - Date.UTC(day.getUTCFullYear(), 0, 1)) / 86400000);
  const weekday = (day.getUTCDay() + 6) % 7;
  return `${day.getUTCFullYear()}-${String(Math.floor((dayOfYear + 7 - weekday) / 7)).padStart(2, '0')}`;
}

function forecastByPeriod(points, period) {
  const groups = new Map();
  for (const point of points) {
    const key = periodKey(point.date, period);
    groups.set(key, [...(groups.get(key) || []), point.price]);
  }
  return [...groups].map(([date, prices]) => ({ date, price: prices.reduce((a, b) => a + b, 0) / prices.length }));
}

export default function PriceGraph({ rows, forecast, metric, period }) {
  const data = rows.map(row => ({ date: row.label, observed: row[metric] }));
  const showPrediction = metric === 'price' && forecast?.forecasts?.length > 0;
  if (showPrediction) {
    for (const point of forecastByPeriod(forecast.forecasts, period)) {
      const existing = data.find(row => row.date === point.date);
      if (existing) existing.predicted = point.price;
      else data.push({ date: point.date, predicted: point.price });
    }
    data.sort((a, b) => a.date.localeCompare(b.date));
  }
  const observedName = metric === 'intake' ? '반입량' : '현재가 (과거 관측)';
  return <div className="price-chart" role="img" aria-label={metric === 'intake' ? '과거 반입량 추이' : '과거 도매 가격 추이'}>
    <ResponsiveContainer width="100%" height="100%">
      <LineChart data={data} margin={{ top: 30, right: 30, left: 40, bottom: 5 }}>
        <CartesianGrid strokeDasharray="3 3" vertical={false} />
        <XAxis dataKey="date" padding={{ left: 30, right: 30 }} tickFormatter={date => label(date, period)} minTickGap={28} />
        <YAxis domain={['auto', 'auto']} tickFormatter={number} width={60} />
        <Tooltip labelFormatter={date => label(date, period)} formatter={(value, name) => [number(value), name]} />
        <Legend />
        <Line type="monotone" dataKey="observed" stroke="#4287f5" strokeWidth={2} dot={{ r: 4, fill: "#4287f5" }} activeDot={{ r: 6 }} name={observedName} connectNulls={false} isAnimationActive={false} />
        {showPrediction && <Line type="linear" dataKey="predicted" stroke="orange" strokeWidth={2} dot={{ r: 4, fill: "orange" }} activeDot={{ r: 6 }} name={period === 'daily' ? '예측가 (1·7·28일)' : `예측가 (해당 ${period === 'weekly' ? '주' : '월'} 평균)`} connectNulls={false} isAnimationActive={false} />}
      </LineChart>
    </ResponsiveContainer>
  </div>;
}
