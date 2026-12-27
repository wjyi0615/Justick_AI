import React from 'react';
import { Link } from 'react-router-dom';
import './PriceCard.css';
import { detailPath } from '../data/produce';
import { asset, change, isPreviousDay, isThin, money, number, usualGap, weekAhead } from '../lib/api';
import Sparkline from './Sparkline';

export default function PriceCard({ item, grade, rows = [], forecast, usual, error, loading }) {
  const latest = rows.at(-1);
  const delta = change(latest?.price, rows.at(-2)?.price);
  const ahead = weekAhead(forecast, rows);
  const gap = usualGap(usual);
  const arrow = gap => (gap > 0 ? '▲' : gap < 0 ? '▼' : '');
  return <Link className="price-card" to={detailPath(item, grade)} aria-label={`${item.name} 상세 보기`}>
    <img className="card-icon" src={asset(`icons/${item.name}컬.png`)} alt="" width="48" height="48" />
    <div className="item-info">
      <div className="item-name">{item.name} <span className="item-unit">{item.unit}</span></div>
      <div className="item-price">{loading ? '조회 중' : money(latest?.price)}</div>
    </div>
    {rows.length > 1 && <Sparkline values={rows.map(row => row.price)} />}
    <div className="price-diff">
      {error ? <div className="diff-label">조회 실패</div> : <>
        <div className="diff-label">{isPreviousDay(rows) ? '전일대비' : '이전 관측대비'}</div>
        {/* One line for the change: direction, amount and rate together. */}
        <div className="diff-value" style={{ color: delta?.color || '#777' }}>{delta ? `${arrow(delta.gap)} ${number(Math.abs(delta.gap))}원${delta.percent == null ? '' : ` (${Math.abs(delta.percent).toFixed(1)}%)`}` : '—'}</div>
        {isThin(latest) && <span className="card-thin">거래 적음</span>}
      </>}
    </div>
    {gap.text && <div className="price-diff"><div className="diff-label">최근 5일</div><div className={`card-usual ${gap.kind}`}>{gap.text}</div></div>}
    {ahead && <div className="card-forecast">
      {ahead.withheld
        // Shown as text, not a tooltip: tooltips need a hover that phones don't have.
        ? <><span className="withheld">7일 예측 보류</span><small className="withheld-reason">{ahead.reason}</small></>
        : <>7일 후 예측 <strong className="nowrap" style={{ color: ahead.delta?.color }}>{arrow(ahead.delta?.gap)} {money(ahead.price)}</strong>{ahead.delta?.percent != null && <span className="nowrap" style={{ color: ahead.delta.color }}> ({ahead.skippedThin ? `${Number(ahead.reference.label.slice(5, 7))}/${Number(ahead.reference.label.slice(8))} 대비 ` : ''}{ahead.delta.gap > 0 ? '+' : ''}{ahead.delta.percent.toFixed(1)}%)</span>}</>}
    </div>}
  </Link>;
}
