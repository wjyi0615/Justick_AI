import React from 'react';
import { Link } from 'react-router-dom';
import { useRequest } from '../lib/api';
import './PolicyPage.css';

// The latest announcements, for all crops or one. Without any, the page stays as it was.
export default function PolicyStrip({ item }) {
  const { data } = useRequest('/api/policies');
  const latest = (data || []).filter(policy => !item || policy.crops.includes(item.key)).slice(0, 2);
  if (!latest.length) return null;
  return <section className="policy-strip" aria-label="정책 소식">
    <strong>{item ? `${item.name} 정책` : '정책 소식'}</strong>
    <ul>{latest.map(policy => <li key={policy.url + policy.date}>
      <a href={policy.url} target="_blank" rel="noopener noreferrer">{policy.title}</a>
      <time dateTime={policy.date}>{policy.date.slice(5).replace('-', '.')}</time>
    </li>)}</ul>
    <Link to={item ? `/policy?crop=${item.key}` : '/policy'}>모두 보기</Link>
  </section>;
}
