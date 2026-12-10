import React, { useEffect, useState } from 'react';
import { Link } from 'react-router-dom';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faCloud } from '@fortawesome/free-solid-svg-icons';
import { produce, extraProduce, grades, detailPath } from '../data/produce';
import { asset, getJSON } from '../lib/api';
import PriceCard from './PriceCard';
import SearchForm from './SearchForm';
import {
  MainPageWrapper, IntroSection, IntroTitle1, IntroTitle2, CategoryWrapper,
  CategoryCircle, CategoryText, CardSectionWithWeather, CardWrapperBox,
  TitleRow, Title, PriceDate, ScrollContainer, CardGrid, WeatherTopBox, WeatherBottomBox,
} from './MainPage.styles';

export default function MainPage() {
  const [grade, setGrade] = useState('high');
  const [market, setMarket] = useState({});
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    const controller = new AbortController();
    setMarket({ grade, loading: true });
    Promise.allSettled(produce.map(item => getJSON(`/api/series/${item.apiKey}/${grade.toUpperCase()}?period=daily&limit=2`, controller.signal)))
      .then(results => { if (!controller.signal.aborted) setMarket({ grade, results }); });
    return () => controller.abort();
  }, [grade, attempt]);
  const results = market.grade === grade ? market.results : undefined;
  const dates = [...new Set((results || []).flatMap(result => result.status === 'fulfilled' && result.value.length ? [result.value.at(-1).label] : []))];
  const failed = results?.some(result => result.status === 'rejected');

  return <MainPageWrapper>
    <IntroSection>
      <IntroTitle2>가락시장 도매가</IntroTitle2>
      <IntroTitle1 as="h1">농산물 예측서비스 <span style={{ color: '#2DB400' }}>&quot;딱대&quot;</span></IntroTitle1>
      <SearchForm />
      <CategoryWrapper aria-label="농산물 품목">
        {produce.map(item => <CategoryCircle as={Link} to={detailPath(item, grade)} key={item.key}>
          <img src={asset(`icons/${item.name}컬.png`)} alt="" width="100" height="100" style={{ marginBottom: '8px' }} />
          <CategoryText>{item.name}</CategoryText>
        </CategoryCircle>)}
      </CategoryWrapper>
    </IntroSection>
    <CardSectionWithWeather>
      <CardWrapperBox>
        <TitleRow>
          <select className="market-grade" aria-label="등급" value={grade} onChange={e => setGrade(e.target.value)}>
            {Object.entries(grades).map(([key, name]) => <option value={key} key={key}>최근 ({name})</option>)}
          </select>
          <Title as="h2">가락시장 도매가격</Title>
          {dates.length > 0 && <PriceDate>기준일({dates.length === 1 ? dates[0].replaceAll('-', '.') : '품목별 상이'})</PriceDate>}
        </TitleRow>
        {failed && <div className="market-error" role="alert">일부 가격을 불러오지 못했습니다. <button onClick={() => setAttempt(n => n + 1)}>다시 시도</button></div>}
        <ScrollContainer aria-label="농산물 가격 목록" tabIndex={0}>
          <CardGrid>
            {produce.map((item, index) => <PriceCard key={item.key} item={item} grade={grade} rows={results?.[index].value} error={results?.[index].status === 'rejected'} loading={!results} />)}
            {extraProduce.map(name => <PriceCard key={name} item={{ name }} extra />)}
          </CardGrid>
        </ScrollContainer>
      </CardWrapperBox>
      <div className="side-boxes">
        <WeatherTopBox>
          <FontAwesomeIcon icon={faCloud} size="4x" style={{ color: '#a0aec0' }} className="weather-icon" />
          <div className="weather-text"><strong>날씨 정보</strong><div>서울: —℃</div><div>습도: —%</div><div>풍속: —m/s</div><small>실시간 날씨 미연동</small></div>
        </WeatherTopBox>
        <WeatherBottomBox as="a" href="https://temp.garak.co.kr/price/OZViewer.do?R010680=10&R010690=10&R010700=10" target="_blank" rel="noopener noreferrer">
          <div className="bottom-text-box"><div className="bottom-title">실시간 경매 결과</div><div className="bottom-subtitle">오늘의 실시간 경매 결과를<br /> 바로 확인해보세요</div></div>
          <img src={asset('icons/경매.png')} alt="경매 아이콘" width="160" height="160" />
        </WeatherBottomBox>
      </div>
    </CardSectionWithWeather>
  </MainPageWrapper>;
}
