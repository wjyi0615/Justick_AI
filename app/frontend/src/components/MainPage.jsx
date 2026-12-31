import React, { useState } from 'react';
import { grades, hasGrade, useCatalog } from '../data/produce';
import { asset, isPreviousDay, SITE_TITLE, useRequest, useSettled, useTitle } from '../lib/api';
import PolicyStrip from './PolicyStrip';
import PriceCard from './PriceCard';
import SearchForm from './SearchForm';
import WeatherBox from './WeatherBox';
import RequestState from './RequestState';
import './MainPage.css';

// One day per entry, as the card reads them; the intake is only needed for the latest day.
const homeRows = ({ date, price, intake, usual_intake }) =>
  date.map((label, index) => ({ label, price: price[index], ...(index === date.length - 1 && { intake, usual_intake }) }));

export default function MainPage() {
  useTitle(SITE_TITLE);
  const [grade, setGrade] = useState('special');
  const [picked, setGroup] = useState('');
  const catalog = useCatalog();
  // A grade a crop barely trades in (onion 상 on katSale) is never published, so it has no card.
  const shown = (catalog.items || []).filter(item => hasGrade(item, grade));
  const market = useRequest(`/api/home/${grade.toUpperCase()}`);
  const policies = useRequest('/api/policies');
  const settled = useSettled({ loading: !catalog.items && !catalog.error }, market, policies);
  const cards = new Map((market.data || []).map(({ key, ...card }) => [key, { ...card, rows: homeRows(card) }]));
  const groups = [...new Set(shown.map(item => item.group))];
  const group = groups.includes(picked) ? picked : '';
  const priced = [...cards.values()].filter(card => card.rows.length > 1);
  const dates = [...new Set([...cards.values()].map(card => card.date.at(-1)))];

  return <div className="main-page">
    <section className="intro">
      <div className="intro-title2">가락시장 도매가</div>
      <h1 className="intro-title1">농산물 예측서비스 <span className="brand">&quot;딱대&quot;</span></h1>
      <SearchForm />
    </section>
    {!settled ? <RequestState request={{ loading: true }} /> : <>
    <PolicyStrip policies={policies.data} />
    <div className="card-section">
      <div className="market-box">
        <div className="title-row">
          <select className="market-grade" aria-label="등급" value={grade} onChange={e => setGrade(e.target.value)}>
            {Object.entries(grades).map(([key, name]) => <option value={key} key={key}>최근 ({name})</option>)}
          </select>
          <h2 className="market-title">가락시장 도매가격</h2>
          {dates.length > 0 && <div className="price-date">기준일({dates.length === 1 ? dates[0].replaceAll('-', '.') : '품목별 상이'})</div>}
        </div>
        {groups.length > 1 && <div className="crop-groups" role="group" aria-label="품목 분류">
          {['', ...groups].map(name => <button type="button" key={name} aria-pressed={group === name} onClick={() => setGroup(name)}>
            {name || '전체'} <span>{shown.filter(item => !name || item.group === name).length}</span>
          </button>)}
        </div>}
        {!catalog.items && <RequestState request={{ ...catalog, loading: !catalog.error }} />}
        {market.error && <div className="market-error" role="alert">가격을 불러오지 못했습니다. <button onClick={market.retry}>다시 시도</button></div>}
        {priced.length > 0 && <div className="change-basis">등락: {priced.every(card => isPreviousDay(card.rows)) ? '전일대비' : '이전 관측대비'} · 평소 비교: 최근 5일 가격</div>}
        <div className="card-grid" aria-label="농산물 가격 목록">
          {shown.filter(item => !group || item.group === group).map(item => <PriceCard key={item.key} item={item} grade={grade} {...cards.get(item.key)} error={market.error} loading={market.loading} />)}
        </div>
      </div>
      <div className="side-boxes">
        <WeatherBox />
        <a className="side-box auction-box" href="https://temp.garak.co.kr/price/OZViewer.do?R010680=10&R010690=10&R010700=10" target="_blank" rel="noopener noreferrer">
          <div className="bottom-text-box"><div className="bottom-title">실시간 경매 결과</div><div className="bottom-subtitle">오늘의 실시간 경매 결과를<br /> 바로 확인해보세요</div></div>
          <img src={asset('icons/경매.png')} alt="경매 아이콘" width="160" height="160" />
        </a>
      </div>
    </div>
    </>}
  </div>;
}
