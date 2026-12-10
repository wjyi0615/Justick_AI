import React from 'react';
import { LineChart, Line, XAxis, YAxis, CartesianGrid, Tooltip, ResponsiveContainer, Legend } from 'recharts';
import { number } from '../lib/api';

function label(value, period) {
  if (period === 'monthly') return `${value.slice(0, 4)}년 ${Number(value.slice(5))}월`;
  if (period === 'weekly') return `${value.slice(0, 4)}년 ${Number(value.slice(5))}주`;
  return `${Number(value.slice(5, 7))}월 ${Number(value.slice(8))}일`;
}

export default function PriceGraph({ rows, forecast, metric, period }) {
  const data = rows.map(row => ({ date: row.label, observed: row[metric] }));
  const showPrediction = metric === 'price' && period === 'daily' && forecast?.forecasts?.length > 0;
  if (showPrediction) {
    for (const point of forecast.forecasts) {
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
        {showPrediction && <Line type="linear" dataKey="predicted" stroke="orange" strokeWidth={2} dot={{ r: 4, fill: "orange" }} activeDot={{ r: 6 }} name="예측가 (1·7·28일)" connectNulls={false} isAnimationActive={false} />}
      </LineChart>
    </ResponsiveContainer>
  </div>;
}
