import React, { useEffect, useRef, useState } from 'react';
import { createChart, LineSeries } from 'lightweight-charts';
import { MODEL_NAMES, blockLabel, money, number, useRequest } from '../lib/api';
import RequestState from './RequestState';

// Below this many scored forecasts a live number is mostly noise.
const SMALL = 20;
const pct = value => (value == null ? '—' : `${Math.round(value * 100)}%`);
const day = date => (date ? `${Number(date.slice(5, 7))}/${Number(date.slice(8))}` : '—');

// Persistence published as itself scores exactly 100%: the reference, not a loss.
const ratioClass = ratio => (ratio < 1 ? 'perf-better' : ratio > 1 ? 'perf-worse' : 'perf-reference');

function Scores({ scores, live }) {
  if (!scores?.n) return <td colSpan={3} className="perf-pending">{live ? '쌓이는 중' : '—'}</td>;
  return <>
    <td className={ratioClass(scores.ratio)}>{pct(scores.ratio)}{scores.ratio === 1 && <span className="perf-trend">기준</span>}</td>
    <td>{pct(scores.direction)}{scores.trend_direction != null && <span className="perf-trend">추세 {pct(scores.trend_direction)}</span>}</td>
    <td>{number(scores.n)}{live && scores.n < SMALL && <span className="perf-small">표본 적음</span>}</td>
  </>;
}

function BacktestChart({ series }) {
  const box = useRef(null);
  const horizons = Object.keys(series).map(Number).sort((a, b) => a - b);
  const [chosen, setChosen] = useState(horizons.includes(7) ? 7 : horizons[0]);
  const rows = series[chosen];
  useEffect(() => {
    if (!box.current || !rows) return undefined;
    const chart = createChart(box.current, {
      autoSize: true,
      // The Lightweight Charts license asks for this TradingView link; keep it on.
      layout: { attributionLogo: true, background: { color: '#fff' }, textColor: '#444', fontFamily: 'inherit' },
      grid: { vertLines: { visible: false }, horzLines: { color: '#f1f1f1' } },
      rightPriceScale: { borderVisible: false },
      localization: { locale: 'ko-KR', priceFormatter: value => number(Math.round(value)) },
      timeScale: { borderVisible: false },
    });
    const line = (color, values, style = 0) => chart.addSeries(LineSeries, { color, lineWidth: 2, lineStyle: style, priceLineVisible: false, lastValueVisible: false })
      .setData(rows.target_date.map((time, i) => ({ time, value: values[i] })));
    line('#2563eb', rows.actual);
    line('#f97316', rows.forecast, 2);
    chart.timeScale().fitContent();
    return () => chart.remove();
  }, [rows]);
  if (!rows) return null;
  return <div className="perf-chart">
    <div className="reason-tabs" role="group" aria-label="최근 60일 확인 예측 기간">
      {horizons.map(h => <button key={h} type="button" aria-pressed={h === chosen} className={h === chosen ? 'active' : ''} onClick={() => setChosen(h)}>{h}일 후</button>)}
    </div>
    <p className="perf-legend"><span className="key actual" /> 실제 가격 <span className="key forecast" /> {chosen}일 전에 낸 예측 (최근 60일 확인, 과거 재현)</p>
    <div ref={box} className="perf-canvas" role="figure" aria-label={`최근 60일 확인 ${chosen}일 예측과 실제 가격`} />
  </div>;
}

function LiveStatus({ live }) {
  if (!live.first_as_of) return <p>실전 기록이 아직 없습니다.</p>;
  if (live.matured === 0) return <p>실전 기록은 {day(live.first_as_of)} 예측부터 쌓이고 있으며, 첫 결과는 {day(live.next_target)}에 나옵니다.</p>;
  return <p>실전 기록: {day(live.first_as_of)} 예측부터 · 결과 확인 {number(live.matured)}건 · 대기 {number(live.pending)}건{live.next_target ? ` (다음 확인 ${day(live.next_target)})` : ''}</p>;
}

export default function PerformancePanel({ item, grade }) {
  const request = useRequest(`/api/performance/${item.apiKey}/${grade.toUpperCase()}`);
  const report = request.data;
  if (!report) return <RequestState request={request} />;
  const shadow = report.blocks.filter(block => Object.keys(block.shadow).length > 0);
  return <section className="perf-panel" aria-label="예측 실적">
    <h2>예측 실적</h2>
    <LiveStatus live={report.live} />
    <div className="table-wrap"><table>
      <thead>
        <tr><th rowSpan={2}>예측 기간</th><th rowSpan={2}>게시 모델</th><th colSpan={3}>최근 60일 확인 (과거 재현)</th><th colSpan={3}>실전 (게시한 예측)</th></tr>
        <tr><th>오차</th><th>방향 적중</th><th>건수</th><th>오차</th><th>방향 적중</th><th>건수</th></tr>
      </thead>
      <tbody>{report.blocks.map(block => <tr key={block.block}>
        <th scope="row">{blockLabel(block.block)}</th>
        <td>{MODEL_NAMES[block.backtest.model_key] || block.backtest.model_key || '—'}</td>
        <Scores scores={block.backtest} />
        <Scores scores={block.live} live />
      </tr>)}</tbody>
    </table></div>
    <p className="table-note">오차는 직전 가격(예측하는 날의 가격을 그대로 쓰는 방법)의 평균 오차를 100%로 둔 비율로, 100%보다 작으면 직전 가격보다 정확합니다. 방향 적중은 가격이 실제로 오르거나 내린 경우 중 예측한 방향이 맞은 비율이고, "추세"는 최근 7거래일의 흐름이 이어진다고 봤을 때의 적중률입니다.</p>
    {shadow.length > 0 && <p className="table-note">실전 후보 비교 (오차): {shadow.map(block => `${blockLabel(block.block)} ${Object.entries(block.shadow).map(([key, s]) => `${MODEL_NAMES[key] || key} ${pct(s.ratio)}`).join(' · ')}`).join(' / ')}</p>}
    {report.recent.length > 0 && <div className="table-wrap"><table className="perf-recent">
      <caption>최근 실전 결과</caption>
      <thead><tr><th>예측한 날</th><th>대상일</th><th>예측</th><th>실제</th><th>오차</th><th>방향</th></tr></thead>
      <tbody>{report.recent.slice(0, 10).map(row => {
        const moved = row.actual !== row.base && row.model_key !== 'persistence';
        const hit = (row.forecast - row.base) * (row.actual - row.base) > 0;
        return <tr key={`${row.as_of}-${row.horizon}`}>
          <td>{day(row.as_of)}</td><td>{day(row.target_date)} ({row.horizon}일 후)</td>
          <td>{money(row.forecast)}</td><td>{money(row.actual)}</td>
          <td>{money(Math.abs(row.forecast - row.actual))}</td>
          <td>{moved ? (hit ? '맞음' : '틀림') : '—'}</td>
        </tr>;
      })}</tbody>
    </table></div>}
    <BacktestChart series={report.backtest_series} />
    <p className="chart-note">최근 60일 확인({day(report.backtest_window.from)}~{day(report.backtest_window.to)})은 그 이전 데이터로만 학습한 모델로 다시 계산한 과거 재현이며, 실제로 게시했던 예측이 아닙니다. 모델 순위는 그 전 4개월(30일씩 4번 나눠 학습·평가)로 정하고, 이 60일에서도 직전 가격보다 나은 모델만 게시하므로 이 숫자는 약간 좋게 나올 수 있습니다. 실전 기록과 함께 보세요.</p>
  </section>;
}
