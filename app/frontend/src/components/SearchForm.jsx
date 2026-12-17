import React, { useState } from 'react';
import { useNavigate } from 'react-router-dom';
import { searchProduce, useCatalog } from '../data/produce';
import { IntroSearchBar } from './MainPage.styles';

export default function SearchForm({ compact = false }) {
  const [query, setQuery] = useState('');
  const [error, setError] = useState('');
  const navigate = useNavigate();
  const catalog = useCatalog();
  function search(event) {
    event.preventDefault();
    const path = searchProduce(catalog.items || [], query);
    if (!path) { setError('품목을 확인해 주세요. 예: 배추, 양파 특'); return; }
    setError('');
    setQuery('');
    navigate(path);
  }
  return <form onSubmit={search} className={compact ? 'nav-search' : 'intro-search'} role="search">
    {compact ? <div className="d-flex">
      <input className="form-control me-2 custom-success" type="search" placeholder="품종을 입력하세요" aria-label="품목 검색" value={query} onChange={e => setQuery(e.target.value)} />
      <button className="btn btn-outline-success custom-button" type="submit">검색</button>
    </div> : <IntroSearchBar type="search" aria-label="품목 검색" placeholder="품목을 입력하세요." value={query} onChange={e => setQuery(e.target.value)} />}
    {error && <p className="search-error" role="alert">{error}</p>}
  </form>;
}
