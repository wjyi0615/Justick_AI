import React from 'react';
import { blockLabel, money, useRequest } from '../lib/api';
import RequestState from './RequestState';

const modelNames = { 'hist-gradient-boosting': 'HGB', xgboost: 'XGBoost', dlinear: 'DLinear', lstm: 'LSTM', persistence: '직전 가격' };
const reasons = {
  'first selection': '첫 선정',
  'champion kept': '기존 모델 유지',
  promoted: '새 모델로 교체',
  'no candidate beat persistence': '모든 후보가 직전 가격보다 부정확',
};

// One row per horizon block: the gate decides 1–7, 14 and 28 days separately.
function Selection({ selection }) {
  if (!selection?.blocks) return null;
  const score = value => (value == null ? '—' : value.toFixed(3));
  return <>
    <div className="table-wrap"><table><thead><tr><th>예측 기간</th><th>게시 모델</th><th>선택 이유</th><th>후보 점수 (직전 가격 대비 MAE 비율의 기간 평균, 1 미만이어야 게시)</th></tr></thead>
      <tbody>{Object.entries(selection.blocks).map(([label, choice]) => <tr key={label}>
        <td>{blockLabel(label)}</td>
        <td>{modelNames[choice.decision] || choice.decision}</td>
        <td>{reasons[choice.reason] || choice.reason}</td>
        <td>{Object.entries(choice.candidates).map(([key, value]) => `${modelNames[key] || key} ${score(value)}`).join(', ')}</td>
      </tr>)}</tbody>
    </table></div>
    {Object.values(selection.blocks).some(choice => choice.decision === 'persistence') && <p>직전 가격으로 표시된 기간은 모든 후보 모델이 직전 가격보다 정확하지 않아 예측을 게시하지 않은 기간입니다.</p>}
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
