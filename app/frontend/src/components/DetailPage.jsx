import React, { useState } from 'react';
import { useParams, Link, Navigate, useNavigate } from 'react-router-dom';
import { Card } from 'react-bootstrap';
import { grades, periods, detailPath, findProduce, hasGrade, useCatalog } from '../data/produce';
import { asset, useRequest, change, isPreviousDay, money, number } from '../lib/api';
import { PageWrapper, HeaderTitle, PeriodButtons, PeriodButton, GraphSection } from './DetailPageStyle';
import StockChart, { RANGES } from './StockChart';
import ForecastReason from './ForecastReason';
import PriceTable from './PriceTable';
import ExperimentPanel from './ExperimentPanel';
import PerformancePanel from './PerformancePanel';
import RequestState from './RequestState';
import { source } from '../data/source';

function Detail({ item, grade }) {
  const navigate = useNavigate();
  const [period, setPeriod] = useState('daily');
  const [range, setRange] = useState('3m');
  const base = `${item.key}/${grade.toUpperCase()}`;
  const recent = useRequest(`/api/series/${base}?period=daily&limit=2`);
  const series = useRequest(`/api/series/${base}?period=${period}&limit=${period === 'daily' ? 30 : period === 'weekly' ? 26 : 24}`);
  const forecast = useRequest(`/api/forecast/${base}`);
  const history = useRequest(`/api/history/${base}`);
  const rows = recent.data || [];
  const latest = rows.at(-1);
  const cards = [
    { key: 'price', title: '가락시장 도매가격', unit: `(${item.unit} 상품 기준)`, org: source.org, value: money(latest?.price), delta: change(latest?.price, rows.at(-2)?.price) },
    { key: 'intake', title: '가락시장 반입량', unit: `(${source.intakeUnit})`, org: source.org, value: number(latest?.intake), delta: change(latest?.intake, rows.at(-2)?.intake) },
  ];
  return <PageWrapper>
    <HeaderTitle as="h1"><img className="detail-icon" src={asset(`icons/${item.name}컬.png`)} alt="" width="44" height="44" /><span className="highlight">{item.name}({grades[grade]}) 거래 가격</span>{' '}<span className="normal">바로 보기</span></HeaderTitle>
    <div className="detail-grade"><label>등급 <select aria-label="등급" value={grade} onChange={e => navigate(detailPath(item, e.target.value))}>{Object.entries(grades).filter(([key]) => hasGrade(item, key)).map(([key, label]) => <option key={key} value={key}>{label} 등급</option>)}</select></label></div>
    <div className="detail-cards">
      {cards.map(card => <Card key={card.key} className={`detail-card ${card.key === 'price' ? 'selected' : ''}`}>
        <Card.Body>
          <Card.Title>{card.title}</Card.Title>
          <div className="detail-value">{recent.loading ? '조회 중' : card.value}</div>
          <div className="detail-unit">{card.unit}</div>
          <div className="detail-change" style={{ color: card.delta?.color || '#777' }}>
            {isPreviousDay(rows) ? '전일대비' : '이전 관측대비'} {card.delta ? `${card.delta.gap > 0 ? '+' : ''}${number(card.delta.gap)} (${card.delta.percent == null ? '—' : card.delta.percent.toFixed(1) + '%'})` : '—'}
          </div>
          <div className="detail-source">{card.org}</div>
          <div className="detail-date">{latest ? `${latest.label} 기준` : ''}</div>
        </Card.Body>
      </Card>)}
    </div>
    {recent.error && <RequestState request={recent} />}
    <GraphSection>
      <div className="period-row">
        <PeriodButtons aria-label="차트 단위">{Object.entries(periods).map(([key, label]) => <PeriodButton key={key} $active={period === key} aria-pressed={period === key} onClick={() => setPeriod(key)}>{label}</PeriodButton>)}</PeriodButtons>
        <PeriodButtons aria-label="조회 기간">{Object.entries(RANGES).map(([key, [label]]) => <PeriodButton key={key} $active={range === key} aria-pressed={range === key} onClick={() => setRange(key)}>{label}</PeriodButton>)}</PeriodButtons>
      </div>
        <RequestState request={history} empty={history.data?.date.length === 0} />
        {history.data?.date.length > 0 && <StockChart history={history.data} forecast={forecast.data} period={period} range={range} />}
        {history.data?.date.length > 0 && <ForecastReason forecast={forecast.data} latest={{ date: history.data.date.at(-1), price: history.data.price.at(-1), intake: history.data.intake.at(-1) }} />}
        {forecast.error && <RequestState request={forecast} />}
        <RequestState request={series} empty={series.data?.length === 0} />
        {series.data?.length > 0 && <PriceTable rows={series.data} forecast={forecast.data} period={period} />}
    </GraphSection>
    <PerformancePanel item={item} grade={grade} />
    <p className="historical-note">{source.note(latest?.label || '관측일 확인 중')}</p>
    <ExperimentPanel item={item} grade={grade} forecast={forecast} />
  </PageWrapper>;
}

export default function DetailPage() {
  const { key, grade } = useParams();
  const catalog = useCatalog();
  if (!catalog.items) return <RequestState request={{ ...catalog, loading: !catalog.error }} />;
  const item = findProduce(catalog.items, key);
  if (!item || !Object.hasOwn(grades, grade)) return <main className="not-found"><h1>품목을 찾을 수 없습니다.</h1><Link to="/">홈으로 돌아가기</Link></main>;
  if (!hasGrade(item, grade) || item.key !== key) return <Navigate to={detailPath(item, grade)} replace />;
  return <Detail key={`${item.key}/${grade}`} item={item} grade={grade} />;
}
