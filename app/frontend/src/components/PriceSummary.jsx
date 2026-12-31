import React from 'react';
import { grades } from '../data/produce';
import { source } from '../data/source';
import { change, isPreviousDay, isThin, money, number, usualGap, weekAhead } from '../lib/api';
import './PriceSummary.css';

// With this year's column, as many as a phone has room to label.
const PAST_YEARS = 8;

function Change({ now, before, unit = '' }) {
  const delta = change(now, before);
  if (!delta) return '—';
  const arrow = delta.gap > 0 ? '▲ ' : delta.gap < 0 ? '▼ ' : '';
  return <span style={{ color: delta.color }}>{arrow}{number(Math.abs(delta.gap))}{unit}{delta.percent != null && ` (${Math.abs(delta.percent).toFixed(1)}%)`}</span>;
}

// The same time of year in each year, with the usual price as a dashed line across.
function SeasonChart({ report }) {
  const gap = usualGap(report);
  const columns = [...report.season.slice(-PAST_YEARS).map(row => ({ ...row, label: `${String(row.year).slice(2)}년` })),
    { price: report.now, label: '올해', now: true }];
  const top = Math.max(...columns.map(column => column.price));
  return <figure className="season-chart" aria-label={`해마다 이맘때 가격: ${columns.map(column => `${column.label} ${money(column.price)}`).join(', ')}`}>
    <figcaption>해마다 이맘때 가격{report.usual != null && <span className="season-key">평소 {money(report.usual)}</span>}</figcaption>
    <div className="season-plot" aria-hidden="true">
      {report.usual != null && <span className="season-usual" style={{ bottom: `${report.usual / top * 100}%` }} />}
      {columns.map(column => <div key={column.label} className={`season-column ${column.now ? `now ${gap.kind}` : ''}`}>
        <i style={{ height: `${column.price / top * 100}%` }}><b>{number(column.price)}</b></i>
        <span>{column.label}</span>
      </div>)}
    </div>
    <p>{report.usual != null && '평소는 최근 5년 중 가장 비싼 해와 싼 해를 뺀 평균, '}올해는 최근 5거래일의 중간값이에요.{report.holiday && ' 설·추석은 해마다 날짜가 달라 이 무렵 비교는 어긋날 수 있어요.'}</p>
  </figure>;
}

function WeekAhead({ ahead, latest }) {
  return <div className={`price-ahead ${ahead.withheld ? 'withheld' : ''}`}>
    <dt>7일 후 예측{!ahead.withheld && <small>{Number(ahead.date.slice(5, 7))}월 {Number(ahead.date.slice(8))}일</small>}</dt>
    {ahead.withheld
      ? <dd><strong>보류</strong><small>{ahead.reason}</small></dd>
      : <dd><strong>{money(ahead.price)}</strong><small>지금보다 <Change now={ahead.price} before={latest?.price} unit="원" /></small></dd>}
  </div>;
}

export default function PriceSummary({ item, grade, recent, forecast, history, report, settled }) {
  const rows = recent.data || [];
  const [before, latest] = [rows.at(-2), rows.at(-1)];
  const gap = usualGap(report);
  // A month of days, for the reason a forecast is withheld.
  const month = (history?.date || []).map((label, index) => ({ label, price: history.price[index] })).slice(-30);
  const ahead = month.length > 0 && weekAhead(forecast, month);
  const tons = source.intakeUnit.startsWith('톤') ? '톤' : '';
  const price = <div className="price-value">{recent.loading ? '조회 중' : money(latest?.price)} <small>{item.unit}</small>{isThin(latest) && <span className="card-thin">거래 적음</span>}</div>;
  // The price comes first, where it will stay: the empty chart holds the other column.
  if (!settled) return <section className="price-summary" aria-label="가격 요약"><div className="price-now">{price}</div><div className="season-chart" /></section>;
  return <section className="price-summary" aria-label="가격 요약">
    <div className="price-now">
      {price}
      {report?.usual != null && <div className={`price-usual ${gap.kind}`}>최근 5일은 {gap.text || '평소와 비슷해요'}</div>}
      <dl>
        {ahead && <WeekAhead ahead={ahead} latest={latest} />}
        <div><dt>{isPreviousDay(rows) ? '전일대비' : '이전 관측대비'}</dt><dd><Change now={latest?.price} before={before?.price} unit="원" /></dd></div>
        <div><dt>{grades[grade]} 등급 반입량</dt><dd>{number(latest?.intake)}{tons} <Change now={latest?.intake} before={before?.intake} unit={tons} /></dd></div>
      </dl>
      {latest && <p>가락시장 도매가격 · {source.org} · {latest.label} 기준</p>}
    </div>
    {report?.season.length > 0 && <SeasonChart report={report} />}
  </section>;
}
