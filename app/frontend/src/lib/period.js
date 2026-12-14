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
