import React, { useEffect, useState } from 'react';
import { FontAwesomeIcon } from '@fortawesome/react-fontawesome';
import { faBolt, faCloud, faCloudRain, faCloudSun, faSmog, faSnowflake, faSun } from '@fortawesome/free-solid-svg-icons';
import { GARAK, currentWeather } from '../lib/weather';
import { WeatherTopBox } from './MainPage.styles';

const icons = {
  sun: [faSun, '#f5a524'], 'cloud-sun': [faCloudSun, '#f5a524'], cloud: [faCloud, '#a0aec0'],
  fog: [faSmog, '#a0aec0'], rain: [faCloudRain, '#4a90d9'], snow: [faSnowflake, '#7fb3e6'], storm: [faBolt, '#d97706'],
};

export default function WeatherBox() {
  const [state, setState] = useState({ loading: true });
  useEffect(() => {
    const controller = new AbortController();
    currentWeather(controller.signal)
      .then(data => setState({ data }))
      .catch(error => { if (!controller.signal.aborted) setState({ error }); });
    return () => controller.abort();
  }, []);
  const { data } = state;
  const [icon, color] = icons[data?.kind || 'cloud'];
  const value = (number, unit) => (data ? `${Math.round(number * 10) / 10}${unit}` : '—');
  return <WeatherTopBox as="section" aria-label="날씨 정보">
    <FontAwesomeIcon icon={icon} size="4x" style={{ color }} className="weather-icon" />
    <div className="weather-text">
      <strong>날씨 정보{data ? ` · ${data.label}` : ''}</strong>
      <div>{GARAK.name}: {value(data?.temperature, '℃')}</div>
      <div>습도: {value(data?.humidity, '%')}</div>
      <div>풍속: {value(data?.wind, 'm/s')}</div>
      <small>
        {state.loading && '불러오는 중…'}
        {state.error && '날씨를 불러오지 못했습니다'}
        {data && <>{data.time.slice(11, 16)} 기준 · <a href="https://open-meteo.com/" target="_blank" rel="noopener noreferrer">Open-Meteo</a></>}
      </small>
    </div>
  </WeatherTopBox>;
}
