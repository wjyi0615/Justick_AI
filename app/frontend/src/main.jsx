import React, { lazy, Suspense } from 'react';
import { createRoot } from 'react-dom/client';
import { BrowserRouter, Routes, Route, Link, useLocation } from 'react-router-dom';
import { useEffect } from 'react';
import NavigationBar from './components/NavigationBar';
import MainPage from './components/MainPage';
const DetailPage = lazy(() => import('./components/DetailPage'));
import 'bootstrap/dist/css/bootstrap.min.css';
import './style.css';
import { source } from './data/source';

function App() {
  const { pathname } = useLocation();
  useEffect(() => { window.scrollTo(0, 0); }, [pathname]);
  return <>
    <NavigationBar />
    <div className="page-content"><Routes>
      <Route path="/" element={<MainPage />} />
      <Route path="/detail/:key/:grade" element={<Suspense fallback={<p className="request-state" role="status">조회 중…</p>}><DetailPage /></Suspense>} />
      <Route path="*" element={<main className="not-found"><h1>페이지를 찾을 수 없습니다.</h1><Link to="/">홈으로 돌아가기</Link></main>} />
    </Routes></div>
    <footer>{source.footer}<br />
      원본 디자인·이미지: <a href="https://github.com/Cha-nu/Justick_front">Justick_front 팀 프로젝트</a> · 2026 API 통합
    </footer>
  </>;
}

createRoot(document.getElementById('root')).render(<React.StrictMode><BrowserRouter basename={import.meta.env.BASE_URL}><App /></BrowserRouter></React.StrictMode>);
