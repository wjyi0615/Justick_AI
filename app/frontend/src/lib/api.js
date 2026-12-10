import { useEffect, useState } from 'react';

export const asset = path => `${import.meta.env.BASE_URL}${path}`;

// Must match static_path in app/backend/export_static.py.
const staticUrl = url => asset(`${url.slice(1).replace('?', '/').replaceAll('=', '-').replaceAll('&', '_')}.json`);

export async function getJSON(url, signal) {
  const response = await fetch(import.meta.env.VITE_STATIC ? staticUrl(url) : url, { signal });
  if (!response.ok) throw new Error(response.status === 404 ? '등록된 데이터가 없습니다.' : '데이터를 불러오지 못했습니다.');
  return response.json();
}

export function useRequest(url) {
  const [result, setResult] = useState({});
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setResult({ url, loading: true });
    getJSON(url, controller.signal)
      .then(data => { if (!controller.signal.aborted) setResult({ url, data }); })
      .catch(error => { if (!controller.signal.aborted) setResult({ url, error: error.message }); });
    return () => controller.abort();
  }, [url, attempt]);
  return { ...(result.url === url ? result : { loading: true }), retry: () => setAttempt(n => n + 1) };
}

export const number = value => Number.isFinite(value) ? value.toLocaleString('ko-KR', { maximumFractionDigits: 0 }) : '—';
export const money = value => Number.isFinite(value) ? `${number(value)}원` : '—';

export function change(current, previous) {
  if (!Number.isFinite(current) || !Number.isFinite(previous)) return null;
  const gap = current - previous;
  return { gap, percent: previous === 0 ? null : gap / previous * 100, color: gap > 0 ? '#dc2626' : gap < 0 ? '#2563eb' : '#777' };
}

export function isPreviousDay(rows) {
  return rows.length > 1 && Date.parse(rows.at(-1).label) - Date.parse(rows.at(-2).label) === 86400000;
}
