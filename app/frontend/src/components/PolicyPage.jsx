import React from 'react';
import { Link, useSearchParams } from 'react-router-dom';
import { detailPath, useCatalog } from '../data/produce';
import { asset, money, usualGap, useRequest, useTitle } from '../lib/api';
import RequestState from './RequestState';
import './PolicyPage.css';

const dotted = date => date.replaceAll('-', '.');

function PriceNow({ item }) {
  const grade = item.grades.includes('special') ? 'special' : item.grades[0];
  const { data } = useRequest(`/api/usual/${item.key}/${grade.toUpperCase()}`);
  if (!data) return null;
  const gap = usualGap(data);
  return <Link className="policy-price" to={detailPath(item)}>
    <img src={asset(`icons/${item.name}컬.png`)} alt="" width="40" height="40" />
    <span>지금 {item.name} 도매가 <strong>{money(data.now)}</strong> <small>({item.unit}, 최근 5거래일 중간값)</small></span>
    <b className={gap.kind}>{gap.text || '평소와 비슷해요'}</b>
  </Link>;
}

export default function PolicyPage() {
  useTitle('농산물 정책 소식 · 딱대');
  const [params, setParams] = useSearchParams();
  const picked = params.get('crop') || '';
  const catalog = useCatalog();
  const request = useRequest('/api/policies');
  const policies = request.data || [];
  const crops = (catalog.items || []).filter(item => policies.some(policy => policy.crops.includes(item.key)));
  const item = crops.find(crop => crop.key === picked);
  const shown = policies.filter(policy => !item || policy.crops.includes(item.key));
  const names = Object.fromEntries((catalog.items || []).map(crop => [crop.key, crop.name]));
  return <main className="policy-page">
    <h1>농산물 정책 소식</h1>
    <p className="policy-intro">딱대에 있는 품목과 관련된 정부 발표를 모았어요.</p>
    <RequestState request={request} empty={request.data && !policies.length} />
    {crops.length > 0 && <div className="crop-groups" role="group" aria-label="품목">
      {[{ key: '', name: '전체' }, ...crops].map(crop => <button type="button" key={crop.key} aria-pressed={(item?.key || '') === crop.key} onClick={() => setParams(crop.key ? { crop: crop.key } : {}, { replace: true })}>
        {crop.name} <span>{policies.filter(policy => !crop.key || policy.crops.includes(crop.key)).length}</span>
      </button>)}
    </div>}
    {item && <PriceNow key={item.key} item={item} />}
    <ul className="policy-list">
      {shown.map(policy => <li key={policy.url + policy.date}>
        <time dateTime={policy.date}>{dotted(policy.date)}</time>
        <div>
          <h2><a href={policy.url} target="_blank" rel="noopener noreferrer">{policy.title}</a></h2>
          <p>{policy.summary}</p>
          <div className="policy-meta">
            <span>{policy.crops.map(key => names[key]).filter(Boolean).join(' · ') || '농산물 전체'}</span>
            <a href={policy.url} target="_blank" rel="noopener noreferrer">{policy.ministry} 원문 보기</a>
          </div>
        </div>
      </li>)}
    </ul>
<<<<<<< HEAD
    {policies.length > 0 && <p className="policy-source">출처: 농림축산식품부 보도자료 (공공누리 제1유형). 보도자료의 첫 문장을 보여 드려요. 기간과 조건은 원문에서 확인하세요.</p>}
=======
    {policies.length > 0 && <p className="policy-source">출처: 농림축산식품부·재정경제부 보도자료 (공공누리 제1유형). 보도자료의 첫 문장을 보여 드려요. 기간과 조건은 원문에서 확인하세요.</p>}
>>>>>>> feat/mofe-policies
  </main>;
}
