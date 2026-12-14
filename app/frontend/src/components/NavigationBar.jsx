import React from 'react';
import { Navbar, Container } from 'react-bootstrap';
import { Link, useLocation } from 'react-router-dom';
import SearchForm from './SearchForm';
import { asset } from '../lib/api';
import './NavigationBar.css';

export default function NavigationBar() {
  const { pathname } = useLocation();
  return <Navbar fixed="top" expand="lg" className="bg-body-tertiary navbar-large">
    <Container fluid>
      <Navbar.Brand as={Link} to="/" className="navbar-brand-custom" aria-label="딱대 홈">
        {/* Cropped, transparent wordmark: the original 1024px square had a white
            background that, scaled up, stuck out below the bar as a white box. */}
        <img src={asset('icons/logo-wordmark.png')} alt="딱대 로고" className="navbar-logo" />
      </Navbar.Brand>
      {pathname !== '/' && <>
        <Navbar.Toggle aria-controls="navbarSearch" label="검색 메뉴" />
        <Navbar.Collapse id="navbarSearch" className="justify-content-end"><SearchForm compact /></Navbar.Collapse>
      </>}
    </Container>
  </Navbar>;
}
