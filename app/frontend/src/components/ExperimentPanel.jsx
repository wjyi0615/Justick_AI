import React from 'react';
import { money, useRequest } from '../lib/api';
import RequestState from './RequestState';

const modelNames = { 'hist-gradient-boosting': 'HGB', xgboost: 'XGBoost', persistence: '직전 가격' };
const reasons = {
  'first selection': '첫 선정',
  'champion kept': '기존 모델 유지',
  promoted: '새 모델로 교체',
  'no candidate beat persistence': '모든 후보가 직전 가격보다 부정확',
};

function Selection({ selection }) {
  if (!selection) return null;
  const scores = Object.entries(selection.candidates).map(([key, score]) => `${modelNames[key] || key} ${score == null ? '—' : score.toFixed(3)}`).join(', ');
  return <>
    <p>모델 선택: {modelNames[selection.decision] || selection.decision} · {reasons[selection.reason] || selection.reason}</p>
    <p>후보 점수(직전 가격 대비 MAE 비율, 1보다 작아야 게시): {scores}</p>
    {selection.decision === 'persistence' && <p>후보 모델이 직전 가격보다 정확하지 않아 마지막 관측 가격을 예측값으로 표시합니다.</p>}
  </>;
}

export default function ExperimentPanel({ item, grade, forecast }) {
  const history = useRequest(`/api/runs/${item.apiKey}/${grade.toUpperCase()}`);
  return <details className="experiment-panel">
    <summary>ML 실험 및 모델 성능</summary>
    <RequestState request={forecast} />
    {forecast.data && <>
      <h2>ML 실험 및 모델 성능</h2>
      <p>{forecast.data.model} · 기준 모델: 마지막 관측 가격</p>
      <Selection selection={forecast.data.selection} />
      <div className="table-wrap"><table><thead><tr><th>예측 기간</th><th>평가 건수</th><th>Baseline MAE</th><th>Model MAE</th><th>Model R²</th></tr></thead>
        <tbody>{forecast.data.evaluation.map(row => <tr key={row.horizon_days}><td>{row.horizon_days}일</td><td>{row.test_samples}</td><td>{money(row.baseline.mae)}</td><td>{money(row.model.mae)}</td><td>{row.model.r2 == null ? '—' : row.model.r2.toFixed(3)}</td></tr>)}</tbody>
      </table></div>
      <p>Run ID: {forecast.data.run_id}</p>
      <p>Dataset SHA-256: {forecast.data.dataset_sha256}</p>
      <p>Training code SHA-256: {forecast.data.training_code_sha256 || '—'}</p>
      <p>학습·평가 분리 기준일: {forecast.data.cutoff || '—'}</p>
      <h3>최근 실행</h3>
      <RequestState request={history} empty={history.data?.length === 0} />
      {history.data?.map(run => <p key={run.run_id}>{run.run_id} · {run.as_of}</p>)}
    </>}
  </details>;
}
