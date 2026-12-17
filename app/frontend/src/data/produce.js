import { useEffect, useState } from 'react';
import { getJSON } from '../lib/api';

// 특 first: it is the grade every crop trades in.
export const grades = { special: '특', high: '상' };
export const periods = { daily: '일별', weekly: '주봉', monthly: '월봉' };

// The crop list lives in rebuild/crops.py; /api/catalog lists the crops and grades that
// were published, in site order. One request serves every page.
let catalog;
function loadCatalog() {
  catalog ??= getJSON('/api/catalog')
    .then(crops => crops.map(crop => ({ key: crop.key, name: crop.name, group: crop.group, unit: crop.unit, grades: crop.grades.map(g => g.grade.toLowerCase()) })))
    .catch(error => { catalog = undefined; throw error; });
  return catalog;
}

export function useCatalog() {
  const [state, setState] = useState({});
  const [attempt, setAttempt] = useState(0);
  useEffect(() => {
    let live = true;
    setState({});
    loadCatalog().then(items => live && setState({ items }), error => live && setState({ error: error.message }));
    return () => { live = false; };
  }, [attempt]);
  return { ...state, retry: () => setAttempt(n => n + 1) };
}

export const hasGrade = (item, grade) => item.grades.includes(grade);
export const detailPath = (item, grade = 'special') => `/detail/${item.key}/${hasGrade(item, grade) ? grade : item.grades[0]}`;
// Old links spelled some keys in camelCase (/detail/sweetPotato).
export const findProduce = (items, key) => items.find(item => item.key === key.toLowerCase());

export function searchProduce(items, query) {
  const term = query.trim().replace(/\s+/g, '').toLowerCase();
  const grade = term.endsWith('상') ? 'high' : 'special';
  const name = term.replace(/[상특]$/, '');
  const item = items.find(item => item.name === name || item.key === name);
  return item ? detailPath(item, grade) : null;
}
