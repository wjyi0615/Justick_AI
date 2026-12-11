import { hasGrade } from './source';

export const produce = [
  { name: '고구마', key: 'sweetPotato', apiKey: 'sweetpotato', unit: '10kg' },
  { name: '양파', key: 'onion', apiKey: 'onion', unit: '1kg' },
  { name: '배추', key: 'cabbage', apiKey: 'cabbage', unit: '10kg' },
  { name: '감자', key: 'potato', apiKey: 'potato', unit: '20kg' },
  { name: '무', key: 'radish', apiKey: 'radish', unit: '20kg' },
  { name: '토마토', key: 'tomato', apiKey: 'tomato', unit: '5kg' },
];

export const extraProduce = ['당근', '호박', '파', '브로콜리'];
export const grades = { high: '상', special: '특' };
export const periods = { daily: '일', weekly: '주', monthly: '월' };
export const detailPath = (item, grade = 'high') => `/detail/${item.key}/${hasGrade(item, grade) ? grade : 'special'}`;

export function searchProduce(query) {
  const term = query.trim().replace(/\s+/g, '').toLowerCase();
  const grade = term.endsWith('특') ? 'special' : 'high';
  const name = term.replace(/[상특]$/, '');
  const item = produce.find(item => item.name === name || item.key.toLowerCase() === name);
  return item ? detailPath(item, grade) : null;
}
