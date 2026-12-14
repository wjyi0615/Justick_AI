import React from 'react';
import { Link } from 'react-router-dom';
import { CardWrapper, ItemInfo, ItemName, ItemUnit, ItemPrice, PriceDiffBox, DiffLabel, DiffValue } from './PriceCard.styles';
import { detailPath } from '../data/produce';
import { change, isPreviousDay, money, number } from '../lib/api';

export default function PriceCard({ item, grade, rows = [], error, loading }) {
  const latest = rows.at(-1);
  const delta = change(latest?.price, rows.at(-2)?.price);
  const arrow = delta?.gap > 0 ? '▲' : delta?.gap < 0 ? '▼' : '';
  return <CardWrapper as={Link} to={detailPath(item, grade)} aria-label={`${item.name} 상세 보기`}>
    <ItemInfo>
      <ItemName>{item.name} <ItemUnit as="span">{item.unit}</ItemUnit></ItemName>
      <ItemPrice>{loading ? '조회 중' : money(latest?.price)}</ItemPrice>
    </ItemInfo>
    <PriceDiffBox>
      {error ? <DiffLabel>조회 실패</DiffLabel> : <>
        <DiffLabel>{isPreviousDay(rows) ? '전일대비' : '이전 관측대비'}</DiffLabel>
        {/* One line for the change: direction, amount and rate together. */}
        <DiffValue style={{ color: delta?.color || '#777' }}>{delta ? `${arrow} ${number(Math.abs(delta.gap))}원${delta.percent == null ? '' : ` (${Math.abs(delta.percent).toFixed(1)}%)`}` : '—'}</DiffValue>
      </>}
    </PriceDiffBox>
  </CardWrapper>;
}
