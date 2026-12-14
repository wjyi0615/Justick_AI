// Current weather at Garak market from Open-Meteo: free, no key, CORS-enabled,
// so the static site can call it directly. Data CC BY 4.0, credited in the UI.
export const GARAK = { latitude: 37.4925, longitude: 127.1183, name: '송파 가락시장' };

export const weatherUrl = ({ latitude, longitude } = GARAK) =>
  'https://api.open-meteo.com/v1/forecast?' + new URLSearchParams({
    latitude, longitude,
    current: 'temperature_2m,relative_humidity_2m,wind_speed_10m,weather_code',
    wind_speed_unit: 'ms', timezone: 'Asia/Seoul',
  });

// WMO weather interpretation codes, grouped to what the card can show.
export function describe(code) {
  if (code === 0) return { label: '맑음', kind: 'sun' };
  if (code <= 2) return { label: '구름 조금', kind: 'cloud-sun' };
  if (code === 3) return { label: '흐림', kind: 'cloud' };
  if (code <= 48) return { label: '안개', kind: 'fog' };
  if (code <= 67 || (code >= 80 && code <= 82)) return { label: '비', kind: 'rain' };
  if (code <= 77 || code === 85 || code === 86) return { label: '눈', kind: 'snow' };
  if (code >= 95) return { label: '뇌우', kind: 'storm' };
  return { label: '—', kind: 'cloud' };
}

export async function currentWeather(signal) {
  const response = await fetch(weatherUrl(), { signal });
  if (!response.ok) throw new Error(`weather ${response.status}`);
  const { current } = await response.json();
  return {
    temperature: current.temperature_2m,
    humidity: current.relative_humidity_2m,
    wind: current.wind_speed_10m,
    time: current.time,
    ...describe(current.weather_code),
  };
}
