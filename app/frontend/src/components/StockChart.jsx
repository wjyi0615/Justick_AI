import React, { useEffect, useMemo, useRef, useState } from 'react';
import { createChart, LineSeries, CandlestickSeries, HistogramSeries, AreaSeries } from 'lightweight-charts';
import { blockLabel, blocksInOrder, isThin, number, publishedForecasts, recentMove, withheldNotes } from '../lib/api';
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

// The daily forecast path, split where the gate withheld a block: each run is drawn on its
// own, and each withheld block becomes a gray band from the end of the block before it
// (or today) to its last date, so no line crosses a period that has no forecast.
function forecastPlan(forecast, points, today) {
  const dates = Object.fromEntries((forecast?.forecasts || []).map(p => [p.horizon, p.date]));
  const runs = [], bands = [];
  let run = [today], from = today.time;
  for (const [label, block] of blocksInOrder(forecast)) {
    const end = dates[block.horizons.at(-1)] || from;
    if (block.decision === 'persistence') {
      if (run.length > 1 || (run.length === 1 && run[0] !== today)) runs.push(run);
      run = [];
      bands.push({ label, from, to: end });
    } else {
      run.push(...points.filter(p => block.horizons.includes(p.horizon)));
    }
    from = end;
  }
  if (run.length > 1 || (run.length === 1 && run[0] !== today)) runs.push(run);
  return { runs, bands, end: Object.values(dates).sort().at(-1) };
}

export default function StockChart({ history, forecast, period, range }) {
  const box = useRef(null);
  const [hover, setHover] = useState(null);
  const daily = useMemo(() => history.date.map((date, i) => ({ time: date, value: history.price[i], intake: history.intake[i], usual_intake: history.usual_intake[i] }))
    .filter(row => Number.isFinite(row.value)), [history]);
  const bars = useMemo(() => (period === 'daily' ? null : candles(history, period)), [history, period]);
  const points = forecastPoints(forecast);
  const notes = withheldNotes(forecast);
  const move = useMemo(() => recentMove(history.date.map((date, i) => ({ date, price: history.price[i] }))), [history]);
  const when = new Set(notes.map(n => n.when)).size === 1 ? notes[0]?.when : '평가';
  const [bands, setBands] = useState([]);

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
    const today = { time: last.time, value: last.value };
    const plan = forecastPlan(forecast, points, today);
    let price;
    if (period === 'daily') {
      price = chart.addSeries(AreaSeries, { lineColor: PRICE, topColor: 'rgba(37,99,235,.18)', bottomColor: 'rgba(37,99,235,0)', lineWidth: 2, priceLineVisible: false });
      // The time axis spaces bars by index, not by date. Empty slots for the
      // trading days up to the last forecast keep 28 days ahead looking 28 days away.
      price.setData([...daily.map(({ time, value }) => ({ time, value })), ...futureDays(last.time, plan.end && addDays(plan.end, 5))]);
      // Dashed path through the forecasts plus a faint ±MAE fan around it, one per run of
      // published blocks. Values between forecast dates are not forecasts; the note says so.
      for (const run of plan.runs) {
        const at = p => (p === today ? today : { time: p.date, value: p.price });
        chart.addSeries(LineSeries, { color: FORECAST, lineWidth: 2, lineStyle: 2, pointMarkersVisible: true, pointMarkersRadius: 4, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }).setData(run.map(at));
        for (const sign of [1, -1]) {
          const fan = run.filter(p => p === today || Number.isFinite(p.mae)).map(p => (p === today ? today : { time: p.date, value: p.price + sign * p.mae }));
          if (fan.length > 1) chart.addSeries(LineSeries, { color: 'rgba(249,115,22,.45)', lineWidth: 1, lineStyle: 1, priceLineVisible: false, lastValueVisible: false, crosshairMarkerVisible: false }).setData(fan);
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

    const end = period === 'daily' ? (plan.end || last.time) : !points.length ? bars.at(-1).time : bucketStart(points.at(-1).date, period);
    const days = RANGES[range][1];
    // A few blank days after the last forecast keep its point clear of the price axis.
    if (days) chart.timeScale().setVisibleRange({ from: addDays(last.time, -days), to: period === 'daily' ? addDays(end, 5) : end });
    else chart.timeScale().fitContent();

    const lookup = new Map(period === 'daily' ? daily.map(row => [row.time, row]) : bars.map(bar => [bar.time, bar]));
    const forecastAt = new Map(points.map(p => [period === 'daily' ? p.date : bucketStart(p.date, period), p]));
    // Withheld bands sit over the canvas as HTML, placed from the time scale on every pan or resize.
    const place = () => {
      const x = time => chart.timeScale().timeToCoordinate(time);
      setBands(period !== 'daily' ? [] : plan.bands.map(band => {
        const left = x(band.from), right = x(band.to);
        return left == null || right == null ? null : { label: band.label, left, width: Math.max(right - left, 18) };
      }).filter(Boolean));
    };
    chart.timeScale().subscribeVisibleLogicalRangeChange(place);
    chart.timeScale().subscribeSizeChange(place);
    place();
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
    {notes.length > 0 && <div className="stock-withheld" role="note">
      <strong>{notes.length === blocksInOrder(forecast).length ? '모든 기간' : notes.map(n => blockLabel(n.label)).join(' · ')} 예측 보류</strong>
      <span> · 예측값을 내지 않았어요</span>
      <p>{move
        ? `${move.text} 실제로 ${when}에서 모델 예측이 직전 가격을 그대로 쓰는 것보다 부정확해서 내보내지 않았어요.`
        : '직전 가격보다 정확하지 않은 예측은 내보내지 않아요.'}</p>
      <ul>{notes.map(n => <li key={n.label}><b>{blockLabel(n.label)}</b> {n.text}</li>)}</ul>
    </div>}
    <div className="stock-canvas-wrap">
      <div ref={box} className="stock-canvas" role="figure" aria-label={`가격 차트 (${period === 'daily' ? '일별 평균가' : period === 'weekly' ? '주봉' : '월봉'}), 아래는 반입량`} />
      {/* Narrow bands (phones) have no room for a line and a label each: they merge into one
          from the first start line, with one label; the notice above lists the periods. */}
      {(bands.some(b => b.width < 56) ? [{ label: 'all', left: bands[0].left, width: bands.at(-1).left + bands.at(-1).width - bands[0].left }] : bands)
        .map(band => <div key={band.label} className="withheld-band" style={{ left: band.left, width: band.width }} aria-hidden="true">
          <span>{band.label === 'all' ? '예측' : blockLabel(band.label)}<br />보류</span>
        </div>)}
    </div>
    <p className="chart-note">
      {period === 'daily'
        ? `파란 선은 일별 평균 낙찰가입니다. 주황 점선은 1~7일·14일·28일 후 예측을 이은 선이며, 7일 이후 점 사이 날짜의 예측은 아닙니다. 경매가 없는 일요일은 예측하지 않습니다. 옅은 주황 선은 과거 평가에서의 평균 오차 범위입니다.${notes.length ? " 세로 점선과 '보류' 표시는 직전 가격보다 정확하지 않아 예측을 내지 않은 기간입니다." : ''}`
        : `${period === 'weekly' ? '주' : '월'}봉의 시가·종가는 그 기간 첫·마지막 거래일의 평균가, 고가·저가는 기간 중 일평균가의 최고·최저입니다. 주황 점은 예측가입니다.`}
      {' '}아래 막대는 반입량이며, 일별 화면의 주황 막대는 거래가 평소의 절반 이하인 날입니다.
    </p>
  </div>;
}
