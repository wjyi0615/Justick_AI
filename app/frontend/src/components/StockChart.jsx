import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createChart, LineSeries, CandlestickSeries, HistogramSeries, AreaSeries } from 'lightweight-charts';
import { isThin, isWithheld, number, publishedForecasts } from '../lib/api';
import { bucketStart, candles } from '../lib/candles';

const UP = '#dc2626', DOWN = '#2563eb', PRICE = '#2563eb', FORECAST = '#f97316';
export const RANGES = { '1m': ['1개월', 31], '3m': ['3개월', 92], '1y': ['1년', 366], all: ['전체', null] };

// Axis labels: the month at a month boundary, otherwise month/day.
const tick = (time, type) => {
  const [y, m, d] = typeof time === 'object' ? [time.year, time.month, time.day] : String(time).split('-').map(Number);
  if (type === 0) return `${y}년`;
  if (type === 1) return `${m}월`;
  return `${m}/${d}`;
};

// Mon–Sat after `from` up to `to`, as whitespace points (Garak is closed on Sundays).
function futureDays(from, to) {
  const out = [];
  for (let day = addDays(from, 1); to && day <= to; day = addDays(day, 1)) {
    if (new Date(`${day}T00:00:00Z`).getUTCDay() !== 0) out.push({ time: day });
  }
  return out;
}

const addDays = (date, days) => new Date(Date.parse(`${date}T00:00:00Z`) + days * 86400000).toISOString().slice(0, 10);

// Forecast points with the model's mean absolute error from its holdout
// evaluation, so the chart shows how far off it has typically been.
function forecastPoints(forecast) {
  if (!forecast) return [];
  const error = Object.fromEntries((forecast.evaluation || []).map(row => [row.horizon_days, row.model?.mae]));
  return publishedForecasts(forecast).map(point => ({ ...point, mae: error[point.horizon] }));
}

export default function StockChart({ history, forecast, period, range }) {
  const box = useRef(null);
  const [hover, setHover] = useState(null);
  const daily = useMemo(() => history.date.map((date, i) => ({ time: date, value: history.price[i], intake: history.intake[i], usual_intake: history.usual_intake[i] }))
    .filter(row => Number.isFinite(row.value)), [history]);
  const bars = useMemo(() => (period === 'daily' ? null : candles(history, period)), [history, period]);
  const points = forecastPoints(forecast);
  const withheld = (forecast?.forecasts || []).map(point => point.horizon).filter(horizon => isWithheld(forecast, horizon));

  useEffect(() => {
    if (!box.current || daily.length === 0) return undefined;
    const chart = createChart(box.current, {
      autoSize: true,
      // The Lightweight Charts license asks for this TradingView link; keep it on.
      layout: { attributionLogo: true, background: { color: '#fff' }, textColor: '#444', fontFamily: 'inherit', panes: { separatorColor: '#eee' } },
      grid: { vertLines: { visible: false }, horzLines: { color: '#f1f1f1' } },
      rightPriceScale: { borderVisible: false },
      localization: { locale: 'ko-KR', priceFormatter: value => number(Math.round(value)), timeFormatter: time => time },
      timeScale: { borderVisible: false, rightOffset: 4, minBarSpacing: 0.1, tickMarkFormatter: tick },
      crosshair: { mode: 0 },
    });
    const last = daily.at(-1);
    let price;
    if (period === 'daily') {
      price = chart.addSeries(AreaSeries, { lineColor: PRICE, topColor: 'rgba(37,99,235,.18)', bottomColor: 'rgba(37,99,235,0)', lineWidth: 2, priceLineVisible: false });
      // The time axis spaces bars by index, not by date. Empty slots for the
      // trading days up to the last forecast keep 28 days ahead looking 28 days away.
      price.setData([...daily.map(({ time, value }) => ({ time, value })), ...futureDays(last.time, points.at(-1)?.date)]);
      if (points.length) {
        // Dashed path through the forecasts plus a faint ±MAE fan around it.
        // Values between forecast dates are not forecasts; the legend says so.
        const path = [{ time: last.time, value: last.value }, ...points.map(p => ({ time: p.date, value: p.price }))];
        chart.addSeries(LineSeries, { color: FORECAST, lineWidth: 2, lineStyle: 2, pointMarkersVisible: true, pointMarkersRadius: 4, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }).setData(path);
        for (const sign of [1, -1]) {
          const fan = [{ time: last.time, value: last.value }, ...points.filter(p => Number.isFinite(p.mae)).map(p => ({ time: p.date, value: p.price + sign * p.mae }))];
          chart.addSeries(LineSeries, { color: 'rgba(249,115,22,.45)', lineWidth: 1, lineStyle: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }).setData(fan);
        }
      }
    } else {
      price = chart.addSeries(CandlestickSeries, { upColor: UP, downColor: DOWN, borderVisible: false, wickUpColor: UP, wickDownColor: DOWN, priceLineVisible: false });
      price.setData(bars.map(({ time, open, high, low, close }) => ({ time, open, high, low, close })));
      if (points.length) {
        // One point per future week or month (averaged when two horizons share one).
        const groups = new Map();
        for (const p of points) {
          const time = bucketStart(p.date, period);
          if (time > bars.at(-1).time) groups.set(time, [...(groups.get(time) || []), p.price]);
        }
        chart.addSeries(LineSeries, { color: FORECAST, lineVisible: false, pointMarkersVisible: true, pointMarkersRadius: 5, priceLineVisible: false, lastValueVisible: false })
          .setData([...groups].sort(([a], [b]) => a.localeCompare(b)).map(([time, prices]) => ({ time, value: prices.reduce((a, b) => a + b, 0) / prices.length })));
      }
    }
    // Intake in its own pane below, like trading volume; thin days in amber.
    const intake = chart.addSeries(HistogramSeries, { priceFormat: { type: 'volume' }, priceLineVisible: false, lastValueVisible: false }, 1);
    intake.setData(period === 'daily'
      ? daily.map(row => ({ time: row.time, value: row.intake || 0, color: isThin(row) ? '#f59e0b' : 'rgba(100,116,139,.45)' }))
      : bars.map(bar => ({ time: bar.time, value: bar.intake, color: bar.close >= bar.open ? 'rgba(220,38,38,.35)' : 'rgba(37,99,235,.35)' })));
    chart.panes()[1]?.setHeight(80);

    const end = !points.length ? (bars?.at(-1).time || last.time) : period === 'daily' ? points.at(-1).date : bucketStart(points.at(-1).date, period);
    const days = RANGES[range][1];
    if (days) chart.timeScale().setVisibleRange({ from: addDays(last.time, -days), to: end });
    else chart.timeScale().fitContent();

    const lookup = new Map(period === 'daily' ? daily.map(row => [row.time, row]) : bars.map(bar => [bar.time, bar]));
    const forecastAt = new Map(points.map(p => [period === 'daily' ? p.date : bucketStart(p.date, period), p]));
    chart.subscribeCrosshairMove(param => {
      const time = typeof param.time === 'string' ? param.time : null;
      setHover(time ? { time, row: lookup.get(time), forecast: forecastAt.get(time) } : null);
    });
    return () => chart.remove();
  }, [daily, bars, period, range, forecast]); // eslint-disable-line react-hooks/exhaustive-deps

  const latest = period === 'daily' ? daily.at(-1) : bars?.at(-1);
  const shown = hover || { time: latest?.time, row: latest };
  return <div className="stock-chart">
    <div className="stock-legend" aria-live="polite">
      <strong>{shown.time}</strong>
      {shown.row && (period === 'daily'
        ? <> 평균가 {number(shown.row.value)}원 · 반입량 {number(shown.row.intake)}톤{isThin(shown.row) && <span className="card-thin">거래 적음</span>}</>
        : <> 시 {number(shown.row.open)} 고 {number(shown.row.high)} 저 {number(shown.row.low)} 종 {number(shown.row.close)} · 반입량 {number(shown.row.intake)}톤</>)}
      {shown.forecast && <> <span style={{ color: FORECAST }}>{shown.forecast.horizon}일 후 예측 {number(shown.forecast.price)}원{Number.isFinite(shown.forecast.mae) && ` · 과거 평균 오차 ±${number(Math.round(shown.forecast.mae))}원`}</span></>}
    </div>
    {withheld.length > 0 && <div className="stock-withheld">{withheld.join('·')}일 예측 보류 · 최근 평가에서 예측이 직전 가격보다 부정확했어요</div>}
    <div ref={box} className="stock-canvas" role="figure" aria-label={`가격 차트 (${period === 'daily' ? '일별 평균가' : period === 'weekly' ? '주봉' : '월봉'}), 아래는 반입량`} />
    <p className="chart-note">
      {period === 'daily'
        ? '파란 선은 일별 평균 낙찰가입니다. 주황 점선은 1·7·28일 후 예측을 이은 선이며, 그 사이 날짜의 예측은 아닙니다. 옅은 주황 선은 과거 평가에서의 평균 오차 범위입니다.'
        : `${period === 'weekly' ? '주' : '월'}봉의 시가·종가는 그 기간 첫·마지막 거래일의 평균가, 고가·저가는 기간 중 일평균가의 최고·최저입니다. 주황 점은 예측가입니다.`}
      {' '}아래 막대는 반입량이며, 일별 화면의 주황 막대는 거래가 평소의 절반 이하인 날입니다.
    </p>
  </div>;
}
