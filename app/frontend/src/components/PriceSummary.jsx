import React from 'react';
import { grades } from '../data/produce';
import { source } from '../data/source';
import { change, isPreviousDay, money, number, usualGap, useRequest } from '../lib/api';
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

export default function PriceSummary({ item, grade, recent }) {
  // Without this report the prices still show, only without the comparison.
  const { data: report } = useRequest(`/api/usual/${item.key}/${grade.toUpperCase()}`);
  const rows = recent.data || [];
  const [before, latest] = [rows.at(-2), rows.at(-1)];
  const gap = usualGap(report);
  // The big price is one day's; the comparison uses five, so both are named.
  return <section className="price-summary" aria-label="가격 요약">
    <div className="price-now">
      <div className="price-value">{recent.loading ? '조회 중' : money(latest?.price)} <small>{item.unit}</small></div>
      {report?.usual != null && <div className={`price-usual ${gap.kind}`}>최근 5일은 {gap.text || '평소와 비슷해요'}</div>}
      <dl>
        {report?.now != null && <div><dt>최근 5일 가격</dt><dd>{money(report.now)}</dd></div>}
        <div><dt>{isPreviousDay(rows) ? '전일대비' : '이전 관측대비'}</dt><dd><Change now={latest?.price} before={before?.price} unit="원" /></dd></div>
        <div><dt>{grades[grade]} 등급 반입량</dt><dd>{number(latest?.intake)}{source.intakeUnit.startsWith('톤') ? '톤' : ''} <Change now={latest?.intake} before={before?.intake} /></dd></div>
      </dl>
      {latest && <p>가락시장 도매가격 · {source.org} · {latest.label} 기준</p>}
    </div>
    {report?.season.length > 0 && <SeasonChart report={report} />}
  </section>;
}
