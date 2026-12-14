import styled from 'styled-components';

export const MainPageWrapper = styled.div`
  padding: 32px;
  @media (max-width: 600px) { padding: 24px 16px; }
  max-width: 1920px;
  margin: 0 auto;
  background-color: white;
  min-height: 100vh;
`;

export const IntroSection = styled.div`
  margin-top: 16px;
  margin-bottom: 24px;
  @media (max-width: 600px) { margin-top: 44px; margin-bottom: 12px; }
  display: flex;
  flex-direction: column;
  align-items: center;
`;

export const IntroTitle1 = styled.div`
  margin: 0;
  line-height: 1.5;
  font-size: 46px;
  font-weight: 600;
  white-space: nowrap;
  @media (max-width: 1280px) { font-size: 28px; }
  @media (max-width: 768px) { font-size: 24px; }
  @media (max-width: 520px) { font-size: 20px; }
`;

export const IntroTitle2 = styled.div`
  font-size: 44px;
  font-weight: 500;
  margin-top: -20px;
  white-space: nowrap;
  @media (max-width: 1280px) { font-size: 22px; }
  @media (max-width: 768px) { font-size: 20px; }
  @media (max-width: 520px) { font-size: 18px; }
`;

export const IntroSearchBar = styled.input`
  margin-top: 55px;
  margin-bottom: 30px; 
  padding: 18px 40px;
  height: 65px;
  width: 100%;             
  max-width: 450px; 
  border: 1px solid #2DB400;
  border-radius: 9999px;
  font-size: 17px;
  outline: none;
  text-align: left;
  white-space: nowrap;
  @media (max-width: 1280px) { 
    font-size: 15px;
    max-width: 40%; 
  }
  @media (max-width: 768px) { 
    font-size: 14px;
    max-width: 50%; 
  }
  @media (max-width: 520px) { 
    font-size: 13px; 
    max-width: 90%;
  }
`;

export const CategoryWrapper = styled.div`
  display: flex;
  justify-content: flex-start;
  gap: 24px;
  margin-top: 16px;
  flex-wrap: nowrap;
  overflow-x: auto;
  padding: 8px 16px;
  max-width: 100%;
  &::-webkit-scrollbar {
    height: 2px;
  }
  &::-webkit-scrollbar-thumb {
    background-color: rgba(0,0,0,0.1);
    border-radius: 4px;
  }
  &::-webkit-scrollbar-track {
    background-color: transparent;
  }
`;

export const CategoryCircle = styled.div`
  width: 96px;
  flex: 0 0 96px;
  height: 96px;
  @media (max-width: 600px) { width: 72px; flex-basis: 72px; height: 72px; }
  border-radius: 50%;
  background-color: white;
  display: flex;
  flex-direction: column; /* 아이콘과 텍스트를 세로로 배치 */
  align-items: center; /* 수평 정렬: 가운데 */
  justify-content: center; /* 수직 정렬: 가운데 */
  margin: 0 -5px;
  transition: filter 0.3s ease, transform 0.2s ease;

  box-shadow: none;

  &:hover {
    box-shadow: 0 4px 12px rgba(37, 99, 235, 0.15);

    transform: translateY(-2px);
  }

  cursor: pointer;
`;

export const CategoryText = styled.div`
  font-size: 14px;
  color: #1e1e1e;
`;

export const CardSectionWithWeather = styled.div`
  display: flex;
  justify-content: center;
  align-items: stretch;
  gap: 24px;
  margin-top: 16px;
  flex-wrap: wrap;
`;

export const CardWrapperBox = styled.div`
  background-color:#f5f5f5;
  border: 1px solid #f5f5f5;
  padding: 40px 24px 24px; /* 위쪽 padding 늘림 */
  border-radius: 16px;
  /*box-shadow: 0 2px 8px rgba(0,0,0,0.05);*/
  max-width: min(100%, calc((192px + 13px) * 4 + 48px));
  position: relative;
  flex: 1 1 560px;
  min-width: 0;
  
`;

export const WeatherTopBox = styled.div`
  background: #f5f5f5;
  border: 1px solid #f5f5f5;
  padding: 16px 20px;
  border-radius: 16px;
  min-width: 400px;
  @media (max-width: 600px) { min-width: 0; width: 100%; gap: 14px; padding: 16px; }
  height: 232px;
  display: flex;
  align-items: center; 
  gap: 40px;

  .weather-icon {
    width: 110px;
    height: 110px;
     margin-left: 30px;
     @media (max-width: 600px) { margin-left: 8px; width: 80px; height: 80px; } 
  }

  .weather-text a { color: inherit; }
  .weather-text {
    display: flex;
    flex-direction: column;
    line-height: 1;
    gap: 8px;
    font-size: 16px;
    color: #333;
  }

  strong {
    font-size: 20px;
    margin-bottom: 10px;
  }
`;

export const WeatherBottomBox = styled.div`
  background: #f5f5f5;
  border: 1px solid #f5f5f5;
  padding: 20px 24px;
  border-radius: 16px;
  min-width: 400px;
  @media (max-width: 600px) { min-width: 0; width: 100%; gap: 14px; padding: 16px; }
  height: 232px;
  display: flex;
  align-items: center;
  justify-content: space-between;
  cursor: pointer;
  transition: background-color 0.2s ease;

  &:hover {
    background-color: #e4e4e4;
  }

  .bottom-text-box {
  display: flex;
  flex-direction: column;
  gap: 8px;
  margin-left: 22px;
  @media (max-width: 600px) { margin-left: 0; }
}

  .bottom-title {
    font-size: 20px;
    font-weight: bold;
    color: #111;
  }

  .bottom-subtitle {
    font-size: 16px;
    color: #555;
  }

`;

export const TitleRow = styled.div`
  display: flex;
  align-items: center;
  gap: 24px;
  @media (max-width: 900px) { gap: 12px; flex-wrap: wrap; }
  margin-bottom: 24px;
  flex-wrap: nowrap;
  white-space: nowrap;
`;

export const Title = styled.div`
  margin: 0;
  line-height: 1.5;
  font-size: 35px;
  @media (max-width: 900px) { font-size: 24px; }
  @media (max-width: 600px) { font-size: 18px; }
  font-weight: bold;
  white-space: nowrap;
`;

export const PriceDate = styled.div`
  font-size: 14px;
  color: #888;
  white-space: nowrap;
  position: absolute;
  top: 80px; 
  right: 16px;
   
  @media (max-width: 900px) {
    position: static;
    flex-basis: 100%;
    font-size: 12px;
  }
`;

// Cards wrap into as many columns as fit, so none are cut off at the edge.
export const CardGrid = styled.div`
  display: grid;
  grid-template-columns: repeat(auto-fill, minmax(176px, 1fr));
  gap: 16px;
  @media (max-width: 600px) { grid-template-columns: repeat(2, minmax(0, 1fr)); gap: 10px; }
`;
