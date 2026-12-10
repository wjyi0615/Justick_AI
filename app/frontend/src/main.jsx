import React from 'react';
import {createRoot} from 'react-dom/client';
import {BrowserRouter, Routes, Route, Navigate} from 'react-router-dom';
import {Home, Detail, Header} from './pages.jsx';
import './style.css';

function App(){
  return <BrowserRouter><Header/><Routes>
    <Route path="/" element={<Home/>}/>
    <Route path="/detail/:crop/:grade" element={<Detail/>}/>
    <Route path="*" element={<Navigate to="/" replace/>}/>
  </Routes></BrowserRouter>;
}
createRoot(document.getElementById('root')).render(<App/>);
