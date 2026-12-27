import React, { useEffect, useState } from 'react';
import { Link, useLocation } from 'react-router-dom';
import SearchForm from './SearchForm';
import { asset } from '../lib/api';
import './NavigationBar.css';

export default function NavigationBar() {
  const { pathname } = useLocation();
  const [open, setOpen] = useState(false);
  useEffect(() => setOpen(false), [pathname]);
  return <nav className="navbar-large">
    <Link to="/" className="navbar-brand" aria-label="딱대 홈">
      {/* Cropped, transparent wordmark: the original 1024px square had a white
          background that, scaled up, stuck out below the bar as a white box. */}
      <img src={asset('icons/logo-wordmark.png')} alt="딱대 로고" className="navbar-logo" />
    </Link>
    <Link to="/policy" className="navbar-link" aria-current={pathname === '/policy' ? 'page' : undefined}>정책 소식</Link>
    {pathname !== '/' && <>
      {/* Phones fold the search into a menu; wider screens show it in the bar. */}
      <button type="button" className="navbar-toggle" aria-label="검색 메뉴" aria-controls="navbarSearch" aria-expanded={open} onClick={() => setOpen(o => !o)}>
        <svg viewBox="0 0 30 30" width="30" height="30" aria-hidden="true"><path stroke="rgba(33,37,41,.75)" strokeLinecap="round" strokeWidth="2" d="M4 7h22M4 15h22M4 23h22" /></svg>
      </button>
      <div id="navbarSearch" className={`navbar-search ${open ? 'open' : ''}`}><SearchForm compact /></div>
    </>}
  </nav>;
}
