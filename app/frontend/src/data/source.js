const sources = {
  snapshot: {
    org: '농넷',
    intakeUnit: '원본 데이터 단위',
    note: day => `과거 데이터 재현 · ${day} 기준 · 현재 시세 또는 실시간 예측이 아닙니다.`,
    footer: '2025년 과거 데이터 재현 · 현재 시세가 아닙니다.',
    specialOnly: [],
  },
  katSale: {
    org: 'aT 정산정보',
    intakeUnit: '톤, 해당 등급 거래량',
    note: day => `${day} 가락시장 정산 기준 · 예측가는 과거 데이터로 학습한 실험 결과입니다.`,
    footer: '가락시장 정산 데이터: 한국농수산식품유통공사(공공데이터포털) · 매일 자동 갱신',
    specialOnly: ['onion'],
  },
};

export const source = sources[import.meta.env.VITE_DATA_SOURCE || 'snapshot'];

// Crops whose 상 grade is too rarely traded in this source to show.
export const hasGrade = (item, grade) => grade !== 'high' || !source.specialOnly.includes(item.apiKey);
