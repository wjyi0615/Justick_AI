import { periodKey } from '../components/PriceGraph';

// Weekly and monthly candles from daily average prices: open is the first
// trading day's average, close the last, high and low the extremes. These
// describe movement over time, which a single day's auctions cannot.
export function candles(history, period) {
  const groups = new Map();
  history.date.forEach((date, index) => {
    const price = history.price[index];
    if (!Number.isFinite(price)) return;
    const key = periodKey(date, period);
    const group = groups.get(key);
    if (!group) groups.set(key, { time: date, open: price, high: price, low: price, close: price, intake: history.intake[index] || 0, days: 1 });
    else Object.assign(group, { high: Math.max(group.high, price), low: Math.min(group.low, price), close: price, intake: group.intake + (history.intake[index] || 0), days: group.days + 1 });
  });
  return [...groups.values()];
}

// Where a forecast date sits on a weekly or monthly axis: the Monday of its
// week or the first of its month. Future buckets have no trading day yet.
export function bucketStart(date, period) {
  if (period === 'monthly') return `${date.slice(0, 7)}-01`;
  const day = new Date(`${date}T00:00:00Z`);
  day.setUTCDate(day.getUTCDate() - ((day.getUTCDay() + 6) % 7));
  return day.toISOString().slice(0, 10);
}
