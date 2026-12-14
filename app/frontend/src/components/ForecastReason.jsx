import React, { useState } from 'react';
import { money, number, publishedForecasts } from '../lib/api';

const MODEL = { 'hist-gradient-boosting': 'HGB', xgboost: 'XGBoost', dlinear: 'DLinear', lstm: 'LSTM' };
const WEEKDAY = ['일', '월', '화', '수', '목', '금', '토'];

// Plain-language names for the input groups the batch explains (rebuild/justick.py GROUPS).
function groupLabel(group, latest, horizon) {
  const day = latest && new Date(`${latest.date}T00:00:00Z`);
  return {
    level: `최근 가격 수준${latest ? ` (오늘 ${money(latest.price)})` : ''}`,
    volatility: '최근 7일 변동폭',
    intake: `반입량${latest ? ` (오늘 ${number(latest.intake)}톤)` : ''}`,
    season: `연중 시기${day ? ` (${day.getUTCMonth() + 1}월)` : ''}`,
    weekday: `요일${day ? ` (${WEEKDAY[day.getUTCDay()]}요일 기준)` : ''}`,
    horizon: `예측 기간 (${horizon}일 뒤)`,
    trend: '최근 28일 추세',
    seasonal: '추세를 뺀 단기 등락',
  }[group] || group;
}

// Why the model forecast this price: base plus each input group's contribution, in won.
export default function ForecastReason({ forecast, latest }) {
  const points = publishedForecasts(forecast).filter(point => forecast?.explanations?.[point.horizon]);
  const [chosen, setChosen] = useState(null);
  if (points.length === 0) return null;
  const point = points.find(p => p.horizon === chosen) || points.find(p => p.horizon === 7) || points[0];
  const reason = forecast.explanations[point.horizon];
  const parts = Object.entries(reason.groups).filter(([, value]) => Math.abs(value) >= 1).sort((a, b) => Math.abs(b[1]) - Math.abs(a[1]));
  const largest = Math.max(...parts.map(([, value]) => Math.abs(value)), 1);
  const total = reason.base + parts.reduce((sum, [, value]) => sum + value, 0);
  return <section className="forecast-reason" aria-label="예측 근거">
    <h2>예측 근거</h2>
    <div className="reason-tabs" role="group" aria-label="예측 기간">
      {points.map(p => <button key={p.horizon} type="button" aria-pressed={p === point} className={p === point ? 'active' : ''} onClick={() => setChosen(p.horizon)}>{p.horizon}일 후</button>)}
    </div>
    <p className="reason-title"><strong>{point.horizon}일 후 예측 {money(point.price)}</strong> · 모델 {MODEL[forecast.horizon_models?.[point.horizon]] || ''}</p>
    <table>
      <tbody>
        <tr className="reason-base"><th scope="row">{reason.method === 'linear' ? '출발점: 오늘 가격' : '출발점: 2018년~ 평균 예측'}</th><td colSpan={2}>{money(reason.base)}</td></tr>
        {parts.map(([group, value]) => <tr key={group}>
          <th scope="row">{groupLabel(group, latest, point.horizon)}</th>
          <td className={value > 0 ? 'up' : 'down'}>{value > 0 ? '▲ +' : '▼ −'}{number(Math.round(Math.abs(value)))}원</td>
          <td className="reason-bar"><span className={value > 0 ? 'up' : 'down'} style={{ width: `${(Math.abs(value) / largest) * 100}%` }} /></td>
        </tr>)}
        <tr className="reason-total"><th scope="row">예측가</th><td colSpan={2}>{money(Math.max(0, total))}</td></tr>
      </tbody>
    </table>
    <p className="chart-note">
      {reason.method === 'linear'
        ? 'DLinear는 오늘 가격에서 출발해, 최근 28일 가격의 추세와 단기 등락이 각각 예측을 얼마나 바꿨는지로 나눕니다(모델 계수로 정확히 계산).'
        : '트리 모델은 학습 기간(2018년~) 전체의 평균 예측에서 출발해, 각 입력이 평소와 다를 때 예측을 얼마나 올리고 내렸는지로 나눕니다(Tree SHAP). 예를 들어 오늘 가격이 평소보다 낮으면 "최근 가격 수준"이 예측을 내립니다.'}
      {' '}모델이 과거 데이터에서 찾은 관계이며, 시장 가격이 움직인 실제 원인을 뜻하지는 않습니다.
    </p>
  </section>;
}
