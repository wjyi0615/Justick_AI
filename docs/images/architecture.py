"""Draws docs/images/architecture.png (pip install cairocffi; needs the Noto Sans KR font)."""
import cairocffi as cairo, math
S=2; W,H=2400,840
surf=cairo.ImageSurface(cairo.FORMAT_ARGB32,W*S,H*S); c=cairo.Context(surf); c.scale(S,S)
c.set_source_rgb(1,1,1); c.paint()
F="Noto Sans KR"
def rgb(h): h=h.lstrip('#'); return tuple(int(h[i:i+2],16)/255 for i in (0,2,4))
def rrect(x,y,w,h,r=16):
    c.new_sub_path(); c.arc(x+w-r,y+r,r,-math.pi/2,0); c.arc(x+w-r,y+h-r,r,0,math.pi/2); c.arc(x+r,y+h-r,r,math.pi/2,math.pi); c.arc(x+r,y+r,r,math.pi,1.5*math.pi); c.close_path()
def text(lines,cx,cy,size=19,color="#1e1e1e",bold_first=True,lh=1.4):
    n=len(lines); y0=cy-(n-1)*size*lh/2
    for i,t in enumerate(lines):
        c.select_font_face(F,cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if (i==0 and bold_first) else cairo.FONT_WEIGHT_NORMAL)
        sz=size if i==0 else size-2; c.set_font_size(sz)
        e=c.text_extents(t); c.set_source_rgb(*rgb(color if i==0 else "#444444"))
        c.move_to(cx-e[2]/2-e[0], y0+i*size*lh+sz*0.36); c.show_text(t)
def box(x,y,w,h,lines,fill,stroke,dash=False,size=19):
    rrect(x,y,w,h); c.set_source_rgb(*rgb(fill)); c.fill_preserve(); c.set_source_rgb(*rgb(stroke)); c.set_line_width(2.2)
    c.set_dash([8,6] if dash else []); c.stroke(); c.set_dash([])
    text(lines,x+w/2,y+h/2,size); return (x,y,w,h)
def arrow(x1,y1,x2,y2,color="#555555",dash=False,label=None,lx=None,ly=None,lcolor=None,width=2.2):
    c.set_source_rgb(*rgb(color)); c.set_line_width(width); c.set_dash([9,7] if dash else [])
    c.move_to(x1,y1); c.line_to(x2,y2); c.stroke(); c.set_dash([])
    a=math.atan2(y2-y1,x2-x1); L=14
    c.move_to(x2,y2); c.line_to(x2-L*math.cos(a-0.4),y2-L*math.sin(a-0.4)); c.line_to(x2-L*math.cos(a+0.4),y2-L*math.sin(a+0.4)); c.close_path(); c.fill()
    if label:
        c.select_font_face(F); c.set_font_size(16); e=c.text_extents(label)
        px=lx if lx is not None else (x1+x2)/2+10; py=ly if ly is not None else (y1+y2)/2
        c.set_source_rgb(1,1,1); c.rectangle(px-4,py-15,e[2]+8,22); c.fill()
        c.set_source_rgb(*rgb(lcolor or color)); c.move_to(px,py+2); c.show_text(label)
def group(x,y,w,h,title,stroke,fill=None,dash=False,bottom=False):
    rrect(x,y,w,h,22)
    if fill: c.set_source_rgb(*rgb(fill)); c.fill_preserve()
    c.set_source_rgb(*rgb(stroke)); c.set_line_width(2); c.set_dash([10,7] if dash else []); c.stroke(); c.set_dash([])
    c.select_font_face(F,cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD); c.set_font_size(19); c.set_source_rgb(*rgb("#333333"))
    c.move_to(x+22,(y+h-18) if bottom else (y+36)); c.show_text(title)

GREEN=("#f4faf0","#2DB400"); BLUE=("#eef4ff","#2563eb"); GRAY=("#ffffff","#8a9099"); RED=("#fff1f0","#d4380d")
# title
c.select_font_face(F,cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD); c.set_font_size(26); c.set_source_rgb(*rgb("#1e1e1e")); c.move_to(40,52); c.show_text("딱대 아키텍처")
c.select_font_face(F); c.set_font_size(18); c.set_source_rgb(*rgb("#666666")); c.move_to(220,52); c.show_text("서버 없이 GitHub만으로 매일 수집·학습·평가·배포 (운영비 0원)")
# groups
group(330,90,1420,330,"GitHub Actions  ·  매일 06:31, 12:31 KST",*["#b9d9a6"],fill="#fbfcf9")
group(330,560,1420,230,"git 데이터 브랜치  ·  모든 실행이 커밋으로 남음","#9aa0a6",dash=True,bottom=True)
Y=185; BH=130
api=box(40,Y+5,240,120,["공공데이터포털","가락시장 정산 API"],*BLUE)
ing=box(370,Y,280,BH,["① 수집","10개 품목 · 등급별 평균가","최근 7일은 다시 받기"],*GREEN)
trn=box(710,Y,320,BH,["② 학습 · 평가","HGB · XGBoost · DLinear","walk-forward 5구간"],*GREEN)
# gate diamond
gx,gy,gw,gh=1200,Y+BH/2,250,170
c.move_to(gx,gy-gh/2); c.line_to(gx+gw/2,gy); c.line_to(gx,gy+gh/2); c.line_to(gx-gw/2,gy); c.close_path()
c.set_source_rgb(*rgb("#fff7e6")); c.fill_preserve(); c.set_source_rgb(*rgb("#e8890c")); c.set_line_width(2.4); c.stroke()
text(["③ 승격 게이트","직전 가격보다","정확한가?"],gx,gy,19)
pub=box(1400,Y,310,BH,["④ 배포","결과 → 정적 JSON","React 사이트 빌드"],*GREEN)
site=box(1810,Y+5,240,120,["GitHub Pages","딱대 사이트"],*BLUE)
# user
c.new_path(); c.save(); c.translate(2230,Y+65); c.scale(1.5,1); c.arc(0,0,68,0,2*math.pi); c.restore()
c.set_source_rgb(1,1,1); c.fill_preserve(); c.set_source_rgb(*rgb("#888888")); c.set_line_width(2); c.stroke(); text(["사용자"],2230,Y+65)
# data row
DY=590; DH=120
md=box(370,DY,300,DH,["market-data","가격 CSV (2018년~)"],*GRAY)
ml=box(800,DY,380,DH,["mlflow-data","실험 기록 · 모델 레지스트리"],*GRAY)
fl=box(1320,DY,390,DH,["forecast-log","매일의 예측 → 나중에 실전 채점"],*GRAY)
iss=box(1810,DY,300,DH,["GitHub Issues","실패 · 지연 · 누락 알림"],*RED)
wd=box(1840,DY+DH+40,240,62,["watchdog · 6시간마다 확인"],"#ffffff","#d4380d",size=16)
# main arrows
arrow(280,Y+65,370,Y+65); arrow(650,Y+65,710,Y+65); arrow(1030,Y+65,gx-gw/2,Y+65); arrow(gx+gw/2,Y+65,1400,Y+65)
arrow(1710,Y+65,1810,Y+65); arrow(2050,Y+65,2128,Y+65)
c.select_font_face(F); c.set_font_size(15); c.set_source_rgb(*rgb("#2DB400")); c.move_to(1186,Y-22); c.show_text("예 → 모델 예측 게시")
c.set_source_rgb(*rgb("#e8890c")); c.move_to(1186,Y+170); c.show_text("아니오 → \"예측 보류\" 게시")
# data arrows
arrow(480,Y+BH,480,DY,dash=True,label="저장",lx=490,ly=470)
arrow(600,DY,780,Y+BH,dash=True,label="읽기",lx=650,ly=470)
arrow(900,Y+BH,940,DY,dash=True,label="점수 · 선택 이유",lx=930,ly=470)
arrow(1555,Y+BH,1515,DY,dash=True,label="예측 기록",lx=1545,ly=470)
c.set_source_rgb(*rgb("#d4380d")); c.set_line_width(2.2); c.set_dash([9,7]); c.move_to(1750,380); c.line_to(1960,380); c.line_to(1960,DY-14); c.stroke(); c.set_dash([])
arrow(1960,DY-20,1960,DY,color="#d4380d")
c.select_font_face(F); c.set_font_size(16); c.set_source_rgb(*rgb("#d4380d")); c.move_to(1772,370); c.show_text("실패하면 알림")
arrow(1960,DY+DH+40,1960,DY+DH,dash=True,color="#d4380d")
surf.write_to_png(__file__.replace(".py", ".png"))
