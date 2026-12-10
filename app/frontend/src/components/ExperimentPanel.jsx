import React from 'react';
import { money, useRequest } from '../lib/api';
import RequestState from './RequestState';

export default function ExperimentPanel({ item, grade, forecast }) {
  const history = useRequest(`/api/runs/${item.apiKey}/${grade.toUpperCase()}`);
  return <details className="experiment-panel">
    <summary>ML 실험 및 모델 성능</summary>
    <RequestState request={forecast} />
    {forecast.data && <>
      <h2>ML 실험 및 모델 성능</h2>
      <p>{forecast.data.model} · 기준 모델: 마지막 관측 가격</p>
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
