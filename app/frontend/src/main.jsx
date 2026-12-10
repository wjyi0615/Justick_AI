import React, {useEffect,useState} from 'react';
import {createRoot} from 'react-dom/client';
import './style.css';
const labels={cabbage:'배추',onion:'양파',potato:'감자',radish:'무',sweetpotato:'고구마',tomato:'토마토'};
const money=n=>Number(n).toLocaleString('ko-KR',{maximumFractionDigits:0})+'원';
async function get(url,signal){const r=await fetch(url,{signal});if(!r.ok)throw Error('요청 실패: '+r.status);return r.json();}
function Graph({rows}){
 if(!rows.length)return <p>표시할 데이터가 없습니다.</p>;
 const nums=rows.map(r=>r.price),lo=Math.min(...nums),hi=Math.max(...nums);
 const points=nums.map((n,i)=>[55+690*i/Math.max(nums.length-1,1),190-150*(n-lo)/Math.max(hi-lo,1)]);
 return <svg viewBox="0 0 780 235" role="img" aria-label="과거 도매 가격 추이"><path d="M55 30V190H745" stroke="#cbd5e1" fill="none"/>{[0,.5,1].map(v=><g key={v}><path d={'M55 '+(190-v*150)+'H745'} stroke="#e5e7eb"/><text x="3" y={194-v*150} fontSize="10">{Math.round(lo+v*(hi-lo)).toLocaleString()}</text></g>)}<polyline points={points.map(p=>p.join(',')).join(' ')} stroke="#286752" strokeWidth="2.5" fill="none"/><text x="55" y="213" fontSize="11">{rows[0].label}</text><text x="745" y="213" textAnchor="end" fontSize="11">{rows.at(-1).label}</text></svg>
}
function App(){
 const [catalog,setCatalog]=useState([]),[crop,setCrop]=useState('cabbage'),[grade,setGrade]=useState('HIGH'),[period,setPeriod]=useState('daily'),[rows,setRows]=useState([]),[result,setResult]=useState(null),[history,setHistory]=useState([]),[error,setError]=useState(''),[loading,setLoading]=useState(true);
 useEffect(()=>{const c=new AbortController();get('/api/catalog',c.signal).then(setCatalog).catch(e=>{if(e.name!=='AbortError')setError(e.message)});return()=>c.abort()},[]);
 useEffect(()=>{const c=new AbortController();setLoading(true);setError('');setRows([]);setResult(null);setHistory([]);
 Promise.all([get('/api/series/'+crop+'/'+grade+'?period='+period+'&limit='+(period==='daily'?90:period==='weekly'?26:24),c.signal),get('/api/forecast/'+crop+'/'+grade,c.signal),get('/api/runs/'+crop+'/'+grade,c.signal)]).then(([a,b,d])=>{if(!c.signal.aborted){setRows(a);setResult(b);setHistory(d)}}).catch(e=>{if(e.name!=='AbortError')setError(e.message)}).finally(()=>{if(!c.signal.aborted)setLoading(false)});return()=>c.abort()},[crop,grade,period]);
 return <main><header><div><span className="eyebrow">JUSTICK / ML PIPELINE</span><h1>딱대 농산물 가격 분석</h1><p>가락시장 과거 데이터 기반 예측 및 모델 실험 조회</p></div><span className="status">HISTORICAL DEMO</span></header>
 <aside>2025년 과거 데이터 재현 화면입니다. 현재 시세 또는 실시간 예측 서비스가 아닙니다.</aside>
 <section className="filters">{Object.entries(labels).map(([k,v])=><button key={k} className={k===crop?'active':''} aria-pressed={k===crop} onClick={()=>setCrop(k)}>{v}</button>)}<select aria-label="등급" value={grade} onChange={e=>setGrade(e.target.value)}><option value="HIGH">상 등급</option><option value="SPECIAL">특 등급</option></select></section>
 {loading?<p>조회 중…</p>:error?<p role="alert">{error} · 배치 실행 상태를 확인하세요.</p>:result&&<>
 <section className="cards"><article><small>마지막 관측일</small><strong>{result.as_of}</strong></article>{result.forecasts.map(f=><article key={f.horizon}><small>{f.horizon}일 후 예측 · {f.date}</small><strong>{money(f.price)}</strong></article>)}</section>
 <section className="panel"><div className="panelhead"><h2>{labels[crop]} · {grade==='HIGH'?'상':'특'} 등급 도매가격 추이</h2><select aria-label="조회 기간" value={period} onChange={e=>setPeriod(e.target.value)}><option value="daily">일별</option><option value="weekly">주별</option><option value="monthly">월별</option></select></div><Graph rows={rows}/><p className="muted">주·월별 가격은 관측일 평균이며, 반입량은 합계입니다.</p><div className="tablewrap"><table><thead><tr><th>기간</th><th>평균 가격</th><th>반입량 (원본 단위)</th></tr></thead><tbody>{rows.slice(-5).reverse().map(r=><tr key={r.label}><td>{r.label}</td><td>{money(r.price)}</td><td>{r.intake.toLocaleString()}</td></tr>)}</tbody></table></div></section>
 <section className="panel"><h2>ML 실험 및 모델 성능</h2><p>{result.model} · 기준 모델: 마지막 관측 가격</p><div className="tablewrap"><table><thead><tr><th>예측 기간</th><th>평가 건수</th><th>Baseline MAE</th><th>Model MAE</th><th>Model R²</th></tr></thead><tbody>{result.evaluation.map(e=><tr key={e.horizon_days}><td>{e.horizon_days}일</td><td>{e.test_samples}</td><td>{money(e.baseline.mae)}</td><td>{money(e.model.mae)}</td><td>{e.model.r2==null?'—':e.model.r2.toFixed(3)}</td></tr>)}</tbody></table></div><p className="muted">Run ID: {result.run_id}</p><p className="muted hash">Dataset SHA-256: {result.dataset_sha256}</p>{result.training_code_sha256&&<p className="muted hash">Training code SHA-256: {result.training_code_sha256}</p>}{result.cutoff&&<p className="muted">학습·평가 분리 기준일: {result.cutoff}</p>}<h3>최근 실행</h3>{history.map(r=><p className="muted" key={r.run_id}>{r.run_id} · {r.as_of}</p>)}</section></>}
 <footer>등록된 품목/등급: {catalog.length} · 2026 독립 재구현 · 2025 캡스톤 원본과 별도</footer></main>
}
createRoot(document.getElementById('root')).render(<App/>);
