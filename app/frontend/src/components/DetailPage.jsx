import React, { useState } from 'react';
import { useParams, Link, Navigate, useNavigate } from 'react-router-dom';
import { Card } from 'react-bootstrap';
import { produce, grades, periods, detailPath } from '../data/produce';
import { useRequest, change, isPreviousDay, money, number } from '../lib/api';
import { PageWrapper, HeaderTitle, PeriodButtons, PeriodButton, GraphSection } from './DetailPageStyle';
import PriceGraph from './PriceGraph';
import PriceTable from './PriceTable';
import ExperimentPanel from './ExperimentPanel';
import RequestState from './RequestState';
import { hasGrade, source } from '../data/source';

function Detail({ item, grade }) {
  const navigate = useNavigate();
  const [period, setPeriod] = useState('daily');
  const [metric, setMetric] = useState('price');
  const base = `${item.apiKey}/${grade.toUpperCase()}`;
  const recent = useRequest(`/api/series/${base}?period=daily&limit=2`);
  const series = useRequest(`/api/series/${base}?period=${period}&limit=${period === 'daily' ? 30 : period === 'weekly' ? 26 : 24}`);
  const forecast = useRequest(`/api/forecast/${base}`);
  const rows = recent.data || [];
  const latest = rows.at(-1);
  const cards = [
    { key: 'price', title: '가락시장 도매가격', unit: `(${item.unit} 상품 기준)`, org: source.org, value: money(latest?.price), delta: change(latest?.price, rows.at(-2)?.price) },
    { key: 'intake', title: '가락시장 반입량', unit: `(${source.intakeUnit})`, org: source.org, value: number(latest?.intake), delta: change(latest?.intake, rows.at(-2)?.intake) },
    { key: 'retail', title: '소매가격', unit: '소매가격 미연동', org: 'KAMIS', value: '—' },
  ];
  return <PageWrapper>
    <HeaderTitle as="h1"><span className="highlight">{item.name}({grades[grade]}) 거래 가격</span>{' '}<span className="normal">바로 보기</span></HeaderTitle>
    <div className="detail-grade"><label>등급 <select aria-label="등급" value={grade} onChange={e => navigate(detailPath(item, e.target.value))}>{Object.entries(grades).filter(([key]) => hasGrade(item, key)).map(([key, label]) => <option key={key} value={key}>{label} 등급</option>)}</select></label></div>
    <div className="detail-cards">
      {cards.map(card => <Card as="button" type="button" key={card.key} className={`detail-card ${metric === card.key ? 'selected' : ''}`} aria-pressed={metric === card.key} onClick={() => { setMetric(card.key); setPeriod('daily'); }}>
        <Card.Body>
          <Card.Title>{card.title}</Card.Title>
          <div className="detail-value">{recent.loading && card.key !== 'retail' ? '조회 중' : card.value}</div>
          <div className="detail-unit">{card.unit}</div>
          <div className="detail-change" style={{ color: card.delta?.color || '#777' }}>
            {card.key !== 'retail' && <>{isPreviousDay(rows) ? '전일대비' : '이전 관측대비'} {card.delta ? `${card.delta.gap > 0 ? '+' : ''}${number(card.delta.gap)} (${card.delta.percent == null ? '—' : card.delta.percent.toFixed(1) + '%'})` : '—'}</>}
          </div>
          <div className="detail-source">{card.org}</div>
          <div className="detail-date">{card.key !== 'retail' && latest ? `${latest.label} 기준` : ''}</div>
        </Card.Body>
      </Card>)}
    </div>
    {recent.error && <RequestState request={recent} />}
    <GraphSection>
      <div className="period-row"><PeriodButtons aria-label="조회 기간">{Object.entries(periods).filter(([key]) => metric !== 'retail' || key === 'daily').map(([key, label]) => <PeriodButton key={key} $active={period === key} aria-pressed={period === key} onClick={() => setPeriod(key)}>{label}</PeriodButton>)}</PeriodButtons></div>
      {metric === 'retail' ? <div className="empty-chart" role="status">소매가격 데이터는 아직 연결되지 않았습니다.</div> : <>
        <RequestState request={series} empty={series.data?.length === 0} />
        {series.data?.length > 0 && <PriceGraph rows={series.data} forecast={forecast.data} metric={metric} period={period} />}
        <p className="chart-note">{metric === 'price' ? '주·월별 가격은 관측일 평균입니다. 예측가는 1·7·28일 후 값이며, 주·월 화면에서는 예측일이 속한 주·월에 표시하고 같은 주·월의 예측은 평균합니다.' : `주·월별 반입량은 관측값의 합계입니다. 단위: ${source.intakeUnit}.`}</p>
        {metric === 'price' && forecast.error && <RequestState request={forecast} />}
        {series.data?.length > 0 && <PriceTable rows={series.data} forecast={forecast.data} period={period} />}
      </>}
    </GraphSection>
    <p className="historical-note">{source.note(latest?.label || '관측일 확인 중')}</p>
    <ExperimentPanel item={item} grade={grade} forecast={forecast} />
  </PageWrapper>;
}

export default function DetailPage() {
  const { key, grade } = useParams();
  const item = produce.find(item => item.key === key || item.apiKey === key);
  if (!item || !Object.hasOwn(grades, grade)) return <main className="not-found"><h1>품목을 찾을 수 없습니다.</h1><Link to="/">홈으로 돌아가기</Link></main>;
  if (!hasGrade(item, grade)) return <Navigate to={detailPath(item, grade)} replace />;
  return <Detail key={`${item.key}/${grade}`} item={item} grade={grade} />;
}
