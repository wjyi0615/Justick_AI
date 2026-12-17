import React from 'react';
import { Link } from 'react-router-dom';
import { CardWrapper, ItemInfo, ItemName, ItemUnit, ItemPrice, PriceDiffBox, DiffLabel, DiffValue } from './PriceCard.styles';
import { detailPath } from '../data/produce';
import { asset, change, isPreviousDay, isThin, money, number, weekAhead } from '../lib/api';
import Sparkline from './Sparkline';

export default function PriceCard({ item, grade, rows = [], forecast, error, loading }) {
  const latest = rows.at(-1);
  const delta = change(latest?.price, rows.at(-2)?.price);
  const ahead = weekAhead(forecast, rows);
  const arrow = gap => (gap > 0 ? '▲' : gap < 0 ? '▼' : '');
  return <CardWrapper as={Link} to={detailPath(item, grade)} aria-label={`${item.name} 상세 보기`}>
    <img className="card-icon" src={asset(`icons/${item.name}컬.png`)} alt="" width="48" height="48" />
    <ItemInfo>
      <ItemName>{item.name} <ItemUnit as="span">{item.unit}</ItemUnit></ItemName>
      <ItemPrice>{loading ? '조회 중' : money(latest?.price)}</ItemPrice>
    </ItemInfo>
    {rows.length > 1 && <Sparkline values={rows.map(row => row.price)} />}
    <PriceDiffBox>
      {error ? <DiffLabel>조회 실패</DiffLabel> : <>
        <DiffLabel>{isPreviousDay(rows) ? '전일대비' : '이전 관측대비'}</DiffLabel>
        {/* One line for the change: direction, amount and rate together. */}
        <DiffValue style={{ color: delta?.color || '#777' }}>{delta ? `${arrow(delta.gap)} ${number(Math.abs(delta.gap))}원${delta.percent == null ? '' : ` (${Math.abs(delta.percent).toFixed(1)}%)`}` : '—'}</DiffValue>
        {isThin(latest) && <span className="card-thin">거래 적음</span>}
      </>}
    </PriceDiffBox>
    {ahead && <div className="card-forecast">
      {ahead.withheld
        // Shown as text, not a tooltip: tooltips need a hover that phones don't have.
        ? <><span className="withheld">7일 예측 보류</span><small className="withheld-reason">최근 평가에서 예측이 직전 가격보다 부정확했어요</small></>
        : <>7일 후 예측 <strong className="nowrap" style={{ color: ahead.delta?.color }}>{arrow(ahead.delta?.gap)} {money(ahead.price)}</strong>{ahead.delta?.percent != null && <span className="nowrap" style={{ color: ahead.delta.color }}> ({ahead.skippedThin ? `${Number(ahead.reference.label.slice(5, 7))}/${Number(ahead.reference.label.slice(8))} 대비 ` : ''}{ahead.delta.gap > 0 ? '+' : ''}{ahead.delta.percent.toFixed(1)}%)</span>}</>}
    </div>}
  </CardWrapper>;
}
