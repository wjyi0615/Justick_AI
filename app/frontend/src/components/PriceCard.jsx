import React from 'react';
import { Link } from 'react-router-dom';
import { CardWrapper, ItemInfo, ItemName, ItemUnit, ItemPrice, PriceDiffBox, DiffLabel, DiffValue, DiffRate } from './PriceCard.styles';
import { detailPath } from '../data/produce';
import { hasGrade } from '../data/source';
import { change, isPreviousDay, money, number } from '../lib/api';

export default function PriceCard({ item, grade, rows = [], error, loading, extra = false }) {
  const specialOnly = !extra && !hasGrade(item, grade);
  const latest = rows.at(-1);
  const delta = change(latest?.price, rows.at(-2)?.price);
  return <CardWrapper as={extra ? 'div' : Link} to={extra ? undefined : detailPath(item, grade)} aria-label={extra ? undefined : `${item.name} 상세 보기`}>
    <ItemInfo>
      <ItemName>{item.name}</ItemName>
      <ItemUnit>{item.unit || '준비중'}</ItemUnit>
      <ItemPrice>{specialOnly ? '특만 제공' : loading ? '조회 중' : money(latest?.price)}</ItemPrice>
    </ItemInfo>
    <PriceDiffBox>
      {extra ? <DiffLabel>서비스<br />준비중</DiffLabel> : specialOnly ? <DiffLabel>상 등급<br />거래 적음</DiffLabel> : error ? <DiffLabel>조회 실패</DiffLabel> : <>
        <DiffLabel>{isPreviousDay(rows) ? '전일대비' : '이전 관측대비'}</DiffLabel>
        <DiffValue style={{ color: delta?.color }}>{delta ? `${number(delta.gap)}원` : '—'}</DiffValue>
        <DiffRate $color={delta?.color || '#777'}>{delta?.percent == null ? '—' : `${delta.gap > 0 ? '▲' : delta.gap < 0 ? '▼' : '-'} ${Math.abs(delta.percent).toFixed(1)}%`}</DiffRate>
      </>}
    </PriceDiffBox>
  </CardWrapper>;
}
