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

// Half the usual intake or less: prices on such days often jump on thin trading.
export const THIN_RATIO = 0.5;
export const isThin = row => Number.isFinite(row?.intake) && row.usual_intake > 0 && row.intake <= row.usual_intake * THIN_RATIO;

export const MODEL_NAMES = { 'hist-gradient-boosting': 'HGB', xgboost: 'XGBoost', dlinear: 'DLinear', lstm: 'LSTM', persistence: '직전 가격' };
// Each horizon block (1–7, 14, 28 days) is chosen on its own; persistence means the gate
// withheld a model forecast for that block.
export const blockLabel = label => `${label.replace('-', '~')}일`;
export const horizonChoice = (forecast, horizon) =>
  Object.values(forecast?.selection?.blocks || {}).find(block => block.horizons.includes(Number(horizon)));
// Blocks in horizon order; JavaScript lists the integer-like keys "14" and "28" before "1-7".
export const blocksInOrder = forecast =>
  Object.entries(forecast?.selection?.blocks || {}).sort(([, a], [, b]) => a.horizons[0] - b.horizons[0]);
export const withheldBlocks = forecast =>
  blocksInOrder(forecast).filter(([, block]) => block.decision === 'persistence').map(([label]) => label);
export const isWithheld = (forecast, horizon) => horizonChoice(forecast, horizon)?.decision === 'persistence';
// Why a block was withheld, in the gate's own terms (app/backend/promotion.py `choose`):
// either no model beat persistence on the selection windows, or the ones that did lost
// in the recent 60 days. `gap` is how much larger the best such error was, in percent.
export function withheldReason(block) {
  const ratios = obj => Object.values(obj || {}).filter(Number.isFinite);
  const recentLoss = block?.reason === 'lost to persistence in the recent window';
  const passed = Object.keys(block?.candidates || {}).filter(key => block.candidates[key] < 1);
  const best = Math.min(...(recentLoss ? ratios(Object.fromEntries(passed.map(key => [key, block.recent?.[key]]))) : ratios(block?.candidates)));
  const gap = Number.isFinite(best) ? Math.round((best - 1) * 100) : null;
  const when = recentLoss ? '최근 60일 평가' : '과거 평가';
  return { when, gap, text: gap > 0 ? `${when}에서 가장 나은 모델도 직전 가격보다 오차가 ${gap}% 컸어요` : `${when}에서 예측이 직전 가격보다 부정확했어요` };
}
export const withheldNotes = forecast => blocksInOrder(forecast)
  .filter(([, block]) => block.decision === 'persistence')
  .map(([label, block]) => ({ label, horizons: block.horizons, ...withheldReason(block) }));
// Forecast points a model actually published (persistence horizons left out).
export const publishedForecasts = forecast => (forecast?.forecasts || []).filter(point => !isWithheld(forecast, point.horizon));

// The 7-day forecast is shown only when the promotion gate published a model for
// that horizon; when persistence was published, the card says it is withheld.
// When the latest day traded thin (5 t against a usual ~800 t), its price is
// mostly noise, so the change is measured from the observation before it.
// Only one day is skipped: a run of thin days is a real supply drop, not noise.
export function weekAhead(forecast, rows = []) {
  if (!forecast) return null;
  if (isWithheld(forecast, 7)) return { withheld: true, reason: withheldReason(horizonChoice(forecast, 7)).text };
  const point = forecast.forecasts?.find(item => item.horizon === 7);
  if (!point) return null;
  const reference = isThin(rows.at(-1)) && rows.length > 1 ? rows.at(-2) : rows.at(-1);
  return { ...point, reference, skippedThin: reference !== rows.at(-1), delta: change(point.price, reference?.price) };
}
