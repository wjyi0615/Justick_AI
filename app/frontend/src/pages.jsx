import React,{useEffect,useState} from 'react';
import {Link,useNavigate,useParams,useLocation} from 'react-router-dom';
import {ResponsiveContainer,LineChart,Line,XAxis,YAxis,CartesianGrid,Tooltip,Legend} from 'recharts';

const crops=[
  {key:'sweetpotato',name:'고구마',unit:'10kg'},
  {key:'onion',name:'양파',unit:'1kg'},
  {key:'cabbage',name:'배추',unit:'10kg'},
  {key:'potato',name:'감자',unit:'20kg'},
  {key:'radish',name:'무',unit:'20kg'},
  {key:'tomato',name:'토마토',unit:'5kg'}
];
const grades={high:'상',special:'특'};
const icon=name=>'/icons/'+name+'컬.png';
const format=n=>n==null?'—':Number(n).toLocaleString('ko-KR',{maximumFractionDigits:0});
const won=n=>n==null?'—':format(n)+'원';
const gradeLabel=g=>grades[g]||'';
const url=(crop,grade)=>'/detail/'+crop+'/'+grade;
async function api(path,signal){
  const r=await fetch('/api'+path,{signal});
  if(!r.ok)throw Error('조회 실패 ('+r.status+')');
  return r.json();
}
function useQuery(load,deps){
  const [state,setState]=useState({loading:true,data:null,error:''});
  useEffect(()=>{
    const c=new AbortController();
    setState({loading:true,data:null,error:''});
    load(c.signal).then(data=>{if(!c.signal.aborted)setState({loading:false,data,error:''})})
      .catch(e=>{if(!c.signal.aborted)setState({loading:false,data:null,error:e.message})});
    return()=>c.abort();
  },deps);
  return state;
}
function Search({compact=false}){
  const navigate=useNavigate(),[term,setTerm]=useState(''),[error,setError]=useState('');
  function search(e){
    e.preventDefault();
    const t=term.trim().replace(/\s+/g,'').toLowerCase();
    const g=t.endsWith('특')?'special':'high',name=t.replace(/[상특]$/,'');
    const found=crops.find(c=>c.name===name||c.key===name);
    if(found){setError('');setTerm('');navigate(url(found.key,g));}
    else setError('품목을 찾을 수 없습니다. 배추, 양파 등 6개 품목을 검색하세요.');
  }
  return <form className={'search '+(compact?'compact':'')} onSubmit={search}>
    <div className="search-field"><input aria-label="품목 검색" placeholder="품목을 입력하세요." value={term} onChange={e=>{setTerm(e.target.value);setError('')}}/><button aria-label="검색" type="submit"><svg width="22" height="22" viewBox="0 0 24 24" fill="none" stroke="currentColor" strokeWidth="2"><circle cx="10.5" cy="10.5" r="6.5"/><path d="m16 16 5 5"/></svg></button></div>
    {error&&<p role="alert" className="search-error">{error}</p>}
  </form>;
}
export function Header(){
  const location=useLocation();
  return <header className="nav"><Link to="/" aria-label="딱대 홈" className="logo"><img src="/icons/logo.png" alt="딱대 로고"/></Link>
    {location.pathname!=='/'&&<Search compact/>}<span className="nav-badge">과거 데이터 재현</span></header>;
}
function change(rows,key){
  if(!rows||rows.length<2)return {diff:null,pct:null};
  const a=rows.at(-1)[key],b=rows.at(-2)[key];
  return {diff:a-b,pct:b===0?null:(a-b)/b*100};
}
function Delta({rows,field='price',suffix='원'}){
  const {diff,pct}=change(rows,field);
  const cls=diff>0?'up':diff<0?'down':'flat';
  return <div className={'delta '+cls}><small>직전 관측 대비</small><b>{diff==null?'—':(diff>0?'+':'')+format(diff)+suffix}</b><span>{pct==null?'—':(pct>0?'▲ ':pct<0?'▼ ':'')+Math.abs(pct).toFixed(1)+'%'}</span></div>;
}
export function Home(){
  const [grade,setGrade]=useState('high');
  const {data,error,loading}=useQuery(async signal=>{
    const catalog=await api('/catalog',signal);
    const available=new Map(catalog.map(r=>[r.crop+'/'+r.grade,r]));
    return await Promise.all(crops.map(async c=>{
      const entry=available.get(c.key+'/'+grade.toUpperCase());
      const rows=entry?await api('/series/'+c.key+'/'+grade.toUpperCase()+'?limit=2',signal):[];
      return {...c,rows,date:entry?.as_of};
    }));
  },[grade]);
  const dates=data?.map(x=>x.date).filter(Boolean)||[];
  return <main className="home">
    <section className="intro">
      <p className="intro-sub">가락시장 도매가</p>
      <h1>농산물 예측서비스 <span>"딱대"</span></h1>
      <Search/>
      <div className="categories" aria-label="농산물 품목">
        {crops.map(c=><Link className="category" key={c.key} to={url(c.key,grade)}><img src={icon(c.name)} alt=""/><span>{c.name}</span></Link>)}
      </div>
    </section>
    <section className="market-layout">
      <div className="market-box">
        <div className="market-title"><select aria-label="등급" value={grade} onChange={e=>setGrade(e.target.value)}><option value="high">최근 (상)</option><option value="special">최근 (특)</option></select><h2>가락시장 도매가격</h2></div>
        <p className="date-note">{dates.length?'기준일 '+[...dates].sort().at(-1):'2025년 과거 데이터'} · 현재 시세가 아닙니다.</p>
        {loading?<p role="status">가격 조회 중…</p>:error?<p role="alert">{error} · 배치 실행 상태를 확인하세요.</p>:<div className="price-grid">
          {data.map(c=><Link className="price-card" key={c.key} to={url(c.key,grade)}>
            <div className="item-info"><h3>{c.name}</h3><small>{c.unit}</small><strong>{won(c.rows.at(-1)?.price)}</strong></div><Delta rows={c.rows}/>
          </Link>)}
        </div>}
      </div>
      <div className="side-boxes">
        <section className="side-box weather"><div className="weather-icon" aria-hidden="true">☁</div><div><h3>날씨 정보</h3><p>실시간 날씨 미연동</p><small>과거 데이터 재현 환경에서는<br/>날씨를 제공하지 않습니다.</small></div></section>
        <a className="side-box auction" href="https://temp.garak.co.kr/price/OZViewer.do?R010680=10&R010690=10&R010700=10" target="_blank" rel="noreferrer"><div><h3>실시간 경매 결과</h3><p>가락시장 경매 결과<br/>외부 사이트에서 확인</p></div><img src="/icons/경매.png" alt=""/></a>
      </div>
    </section>
    <Footer/>
  </main>;
}
function Footer(){return <footer>딱대 · 중앙대학교 캡스톤디자인(2025) · 2026 재구현 · <a href="https://github.com/Cha-nu/Justick_front" target="_blank" rel="noreferrer">원본 팀 프론트엔드</a></footer>}
function Graph({rows,forecasts,period,field}){
  const daily=period==='daily',isPrice=field==='price';
  const historical=rows.map(r=>({label:r.label,value:r[field],time:daily?Date.parse(r.label+'T00:00:00Z'):undefined}));
  const points=daily&&isPrice?forecasts.map(f=>({label:f.date,time:Date.parse(f.date+'T00:00:00Z'),prediction:f.price})):[];
  const data=[...historical,...points];
  return <div className="chart" role="img" aria-label={isPrice?'도매가격 추이':'반입량 추이'}>
    <ResponsiveContainer width="100%" height={320}><LineChart data={data} margin={{top:12,right:18,left:0,bottom:8}}>
      <CartesianGrid strokeDasharray="3 3" vertical={false}/>
      {daily?<XAxis dataKey="time" type="number" domain={['dataMin','dataMax']} tickFormatter={n=>new Date(n).toISOString().slice(5,10)} minTickGap={28}/>:<XAxis dataKey="label" minTickGap={22}/>}
      <YAxis domain={['auto','auto']} width={65} tickFormatter={format}/>
      <Tooltip labelFormatter={v=>daily?new Date(v).toISOString().slice(0,10):v} formatter={(v,n)=>[isPrice?won(v):format(v),n]}/>
      <Legend/>
      <Line name={isPrice?'실측 가격':'실측 반입량'} dataKey="value" stroke="#4287f5" strokeWidth={2} dot={false} isAnimationActive={false} connectNulls={false}/>
      {points.length>0&&<Line name="예측 가격 (1·7·28일)" dataKey="prediction" stroke="#f59b22" strokeWidth={0} dot={{r:5,fill:'#f59b22',stroke:'#f59b22'}} activeDot={{r:7}} isAnimationActive={false} connectNulls={false}/>}
    </LineChart></ResponsiveContainer>
  </div>;
}
export function Detail(){
  const {crop:routeCrop,grade}=useParams(),navigate=useNavigate();
  const crop=routeCrop==='sweetPotato'?'sweetpotato':routeCrop;
  const item=crops.find(c=>c.key===crop);
  const [period,setPeriod]=useState('daily'),[field,setField]=useState('price');
  const valid=!!item&&!!grades[grade];
  const {data,error,loading}=useQuery(async signal=>{
    if(!valid)return null;
    const key=crop+'/'+grade.toUpperCase();
    const [daily,rows,forecast,runs]=await Promise.all([
      api('/series/'+key+'?period=daily&limit=2',signal),
      api('/series/'+key+'?period='+period+'&limit='+(period==='daily'?90:period==='weekly'?26:24),signal),
      api('/forecast/'+key,signal),api('/runs/'+key,signal)
    ]);
    return {daily,rows,forecast,runs};
  },[crop,grade,period,valid]);
  if(!valid)return <main className="detail"><h1>품목을 찾을 수 없습니다.</h1><Link to="/">홈으로</Link></main>;
  const latest=data?.daily.at(-1);
  return <main className="detail">
    <div className="detail-heading"><Link to="/" className="back">← 전체 품목</Link><h1><span>{item.name}({gradeLabel(grade)}) 거래 가격</span> 바로 보기</h1><select aria-label="등급" value={grade} onChange={e=>navigate(url(crop,e.target.value))}><option value="high">상 등급</option><option value="special">특 등급</option></select></div>
    <p className="date-note">과거 관측 데이터 기준 · {data?.forecast.as_of||'2025-06'} · 현재 시세 아님</p>
    {loading?<p role="status">가격 조회 중…</p>:error?<p role="alert">{error} · 배치 상태를 확인하세요.</p>:data&&<>
    <section className="detail-cards" aria-label="거래 정보">
      <button className={'info-card '+(field==='price'?'selected':'')} aria-pressed={field==='price'} onClick={()=>{setField('price');setPeriod('daily')}}><h2>가락시장 도매가격</h2><strong>{won(latest?.price)}</strong><small>({item.unit} 상품 기준)</small><Delta rows={data.daily}/><p>가락시장 과거 데이터</p><small>{data.forecast.as_of}</small></button>
      <button className={'info-card '+(field==='intake'?'selected':'')} aria-pressed={field==='intake'} onClick={()=>{setField('intake');setPeriod('daily')}}><h2>가락시장 반입량</h2><strong>{format(latest?.intake)}</strong><small>(원본 데이터 단위)</small><Delta rows={data.daily} field="intake" suffix=""/><p>가락시장 과거 데이터</p><small>{data.forecast.as_of}</small></button>
      <div className="info-card unavailable"><h2>소매가격</h2><strong>—</strong><small>KAMIS 미연동</small><p>현재 재현 데이터에<br/>소매가격이 포함되어 있지 않습니다.</p></div>
    </section>
    <section className="graph-section">
      <div className="graph-title"><h2>{item.name} · {gradeLabel(grade)} 등급 {field==='price'?'도매가격 추이':'반입량 추이'}</h2><div className="period-buttons" aria-label="조회 기간">{[['daily','일'],['weekly','주'],['monthly','월']].map(([k,v])=><button key={k} aria-pressed={period===k} className={period===k?'active':''} onClick={()=>setPeriod(k)}>{v}</button>)}</div></div>
      <Graph rows={data.rows} forecasts={data.forecast.forecasts} period={period} field={field}/>
      <p className="date-note">{period==='daily'?'예측값은 1·7·28일의 개별 시점입니다.': '주·월별 관측 가격은 평균, 반입량은 합계입니다. 예측 주·월 평균은 제공하지 않습니다.'}</p>
    </section>
    <section className="forecast-section"><h2>농산물 가격 예측</h2><div className="forecast-cards">{data.forecast.forecasts.map(f=><article key={f.horizon}><small>{f.horizon}일 후 · {f.date}</small><strong>{won(f.price)}</strong></article>)}</div></section>
    <section className="ml-section"><h2>ML 실험 및 모델 성능</h2><p>{data.forecast.model} · 기준 모델: 마지막 관측 가격</p><div className="tablewrap"><table><thead><tr><th>예측 기간</th><th>평가 건수</th><th>Baseline MAE</th><th>Model MAE</th><th>Model R²</th></tr></thead><tbody>{data.forecast.evaluation.map(e=><tr key={e.horizon_days}><td>{e.horizon_days}일</td><td>{e.test_samples}</td><td>{won(e.baseline.mae)}</td><td>{won(e.model.mae)}</td><td>{e.model.r2==null?'—':e.model.r2.toFixed(3)}</td></tr>)}</tbody></table></div>
      <p className="muted">Run ID: {data.forecast.run_id}</p><p className="muted hash">Dataset SHA-256: {data.forecast.dataset_sha256}</p>{data.forecast.training_code_sha256&&<p className="muted hash">Training code SHA-256: {data.forecast.training_code_sha256}</p>}<p className="muted">학습·평가 분리 기준일: {data.forecast.cutoff||'—'}</p><details><summary>최근 실행 기록</summary>{data.runs.map(r=><p className="muted" key={r.run_id}>{r.run_id} · {r.as_of}</p>)}</details>
    </section></>}
    <Footer/>
  </main>;
}
