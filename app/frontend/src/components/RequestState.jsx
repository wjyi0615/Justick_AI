import React from 'react';

export default function RequestState({ request, empty = false }) {
  if (request.loading) return <p className="request-state" role="status">조회 중…</p>;
  if (request.error) return <div className="request-state" role="alert">{request.error} <button type="button" onClick={request.retry}>다시 시도</button></div>;
  if (empty) return <p className="request-state">표시할 데이터가 없습니다.</p>;
  return null;
}
