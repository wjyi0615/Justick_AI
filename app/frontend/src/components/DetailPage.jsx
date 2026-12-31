import React, { useState } from 'react';
import { useParams, Link, Navigate, useNavigate } from 'react-router-dom';
import { grades, periods, detailPath, findProduce, hasGrade, useCatalog } from '../data/produce';
import { asset, itemTitle, useRequest, useSettled, useTitle } from '../lib/api';
import './DetailPage.css';
import StockChart, { RANGES } from './StockChart';
import ForecastReason from './ForecastReason';
import PriceTable from './PriceTable';
import ExperimentPanel from './ExperimentPanel';
import PerformancePanel from './PerformancePanel';
import PolicyStrip from './PolicyStrip';
import PriceSummary from './PriceSummary';
import RequestState from './RequestState';
import { source } from '../data/source';

function Detail({ item, grade }) {
  const navigate = useNavigate();
  useTitle(itemTitle(item.name, grades[grade]));
  const [period, setPeriod] = useState('daily');
  const [range, setRange] = useState('3m');
  const base = `${item.key}/${grade.toUpperCase()}`;
  const recent = useRequest(`/api/series/${base}?period=daily&limit=2`);
  const series = useRequest(`/api/series/${base}?period=${period}&limit=${period === 'daily' ? 30 : period === 'weekly' ? 26 : 24}`);
  const forecast = useRequest(`/api/forecast/${base}`);
  const history = useRequest(`/api/history/${base}`);
  // Without this report the prices still show, only without the comparison.
  const usual = useRequest(`/api/usual/${base}`);
  const policies = useRequest('/api/policies');
  const settled = useSettled(recent, forecast, history, usual, policies);
  const rows = recent.data || [];
  const latest = rows.at(-1);
  return <div className="detail-page">
    <h1 className="detail-title"><img className="detail-icon" src={asset(`icons/${item.name}컬.png`)} alt="" width="44" height="44" /><span className="highlight">{item.name}({grades[grade]}) 거래 가격</span>{' '}<span className="normal">바로 보기</span></h1>
    <div className="detail-grade"><label>등급 <select aria-label="등급" value={grade} onChange={e => navigate(detailPath(item, e.target.value))}>{Object.entries(grades).filter(([key]) => hasGrade(item, key)).map(([key, label]) => <option key={key} value={key}>{label} 등급</option>)}</select></label></div>
    <PriceSummary item={item} grade={grade} recent={recent} forecast={forecast.data} history={history.data} report={usual.data} settled={settled} />
    {!settled ? <RequestState request={{ loading: !recent.loading }} /> : <>
    <PolicyStrip policies={policies.data} item={item} />
    {recent.error && <RequestState request={recent} />}
    <div className="graph-section">
      <div className="period-row">
        <div className="period-buttons" aria-label="차트 단위">{Object.entries(periods).map(([key, label]) => <button type="button" className="period-button" key={key} aria-pressed={period === key} onClick={() => setPeriod(key)}>{label}</button>)}</div>
        <div className="period-buttons" aria-label="조회 기간">{Object.entries(RANGES).map(([key, [label]]) => <button type="button" className="period-button" key={key} aria-pressed={range === key} onClick={() => setRange(key)}>{label}</button>)}</div>
      </div>
        <RequestState request={history} empty={history.data?.date.length === 0} />
        {history.data?.date.length > 0 && <StockChart history={history.data} forecast={forecast.data} period={period} range={range} />}
        {history.data?.date.length > 0 && <ForecastReason forecast={forecast.data} latest={{ date: history.data.date.at(-1), price: history.data.price.at(-1), intake: history.data.intake.at(-1) }} />}
        {forecast.error && <RequestState request={forecast} />}
        <RequestState request={series} empty={series.data?.length === 0} />
        {series.data?.length > 0 && <PriceTable rows={series.data} forecast={forecast.data} period={period} />}
    </div>
    <PerformancePanel item={item} grade={grade} />
    <p className="historical-note">{source.note(latest?.label || '관측일 확인 중')}</p>
    <ExperimentPanel item={item} grade={grade} forecast={forecast} />
    </>}
  </div>;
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
