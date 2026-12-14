import React, { useState } from 'react';
import { change, money, number } from '../lib/api';
import { label } from './PriceGraph';
import { source } from '../data/source';

const FIRST_ROWS = 10;
// Half the usual intake or less: prices on such days often jump on thin trading.
const THIN_RATIO = 0.5;
const isThin = row => Number.isFinite(row.intake) && row.usual_intake > 0 && row.intake <= row.usual_intake * THIN_RATIO;
const unitName = { daily: '일자', weekly: '주', monthly: '월' };

// Newest first, each row compared with the observation before it.
export default function PriceTable({ rows, forecast, period }) {
  const [expanded, setExpanded] = useState(false);
  const observed = rows.map((row, index) => ({ ...row, delta: change(row.price, rows[index - 1]?.price) })).reverse();
  const shown = expanded ? observed : observed.slice(0, FIRST_ROWS);
  const predictions = period === 'daily' ? [...(forecast?.forecasts || [])].reverse() : [];
  const priceName = period === 'daily' ? '도매가격' : '평균 도매가격';
  return <section className="price-table" aria-label={`${unitName[period]}별 가격`}>
    <h2>{unitName[period]}별 가격</h2>
    <table>
      <thead><tr><th scope="col">{unitName[period]}</th><th scope="col">{priceName}</th><th scope="col">{period === 'daily' ? '이전 관측대비' : '이전 기간대비'}</th><th scope="col" title={source.intakeUnit}>반입량{source.intakeUnit.startsWith('톤') ? '(톤)' : ''}</th></tr></thead>
      <tbody>
        {predictions.map(point => <tr key={`f${point.horizon}`} className="forecast-row">
          <th scope="row">{label(point.date, period)} <span className="badge-forecast">{point.horizon}일 후 예측</span></th>
          <td>{money(point.price)}</td><td>—</td><td>—</td>
        </tr>)}
        {shown.map(row => <tr key={row.label}>
          <th scope="row">{label(row.label, period)}</th>
          <td>{money(row.price)}</td>
          <td style={{ color: row.delta?.color || '#777' }}>{row.delta ? `${row.delta.gap > 0 ? '▲ ' : row.delta.gap < 0 ? '▼ ' : ''}${number(Math.abs(row.delta.gap))}${row.delta.percent == null ? '' : ` (${Math.abs(row.delta.percent).toFixed(1)}%)`}` : '—'}</td>
          <td>{number(row.intake)}{isThin(row) && <span className="badge-thin" title={`평소(직전 관측 최대 20일의 중앙값) ${number(row.usual_intake)}톤`}>거래 적음 · 평소의 {Math.round(row.intake / row.usual_intake * 100)}%</span>}</td>
        </tr>)}
      </tbody>
    </table>
    {shown.some(isThin) && <p className="table-note">거래 적음: 반입량이 평소(직전 관측 최대 20일의 중앙값)의 절반 이하인 날입니다. 이런 날은 적은 거래로 가격이 크게 움직이기 쉽습니다.</p>}
    {observed.length > FIRST_ROWS && <button type="button" className="table-more" aria-expanded={expanded} onClick={() => setExpanded(!expanded)}>{expanded ? '접기' : `더 보기 (${observed.length}개)`}</button>}
  </section>;
}
