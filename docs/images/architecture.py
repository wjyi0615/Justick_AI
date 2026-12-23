"""Draws docs/images/architecture.png (pip install cairocffi; needs the Noto Sans KR font)."""
import cairocffi as cairo, math
S=2; W,H=2150,770
surf=cairo.ImageSurface(cairo.FORMAT_ARGB32,W*S,H*S); c=cairo.Context(surf); c.scale(S,S)
c.set_source_rgb(1,1,1); c.paint()
F="Noto Sans KR"
def rgb(h): h=h.lstrip('#'); return tuple(int(h[i:i+2],16)/255 for i in (0,2,4))
def rrect(x,y,w,h,r=16):
    c.new_sub_path(); c.arc(x+w-r,y+r,r,-math.pi/2,0); c.arc(x+w-r,y+h-r,r,0,math.pi/2); c.arc(x+r,y+h-r,r,math.pi/2,math.pi); c.arc(x+r,y+r,r,math.pi,1.5*math.pi); c.close_path()
def text(lines,cx,cy,size=24,color="#1e1e1e",bold_first=True,lh=1.4):
    n=len(lines); y0=cy-(n-1)*size*lh/2
    for i,t in enumerate(lines):
        c.select_font_face(F,cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD if (i==0 and bold_first) else cairo.FONT_WEIGHT_NORMAL)
        sz=size if i==0 else size-2; c.set_font_size(sz)
        e=c.text_extents(t); c.set_source_rgb(*rgb(color if i==0 else "#444444"))
        c.move_to(cx-e[2]/2-e[0], y0+i*size*lh+sz*0.36); c.show_text(t)
def box(x,y,w,h,lines,fill,stroke,dash=False,size=24):
    rrect(x,y,w,h); c.set_source_rgb(*rgb(fill)); c.fill_preserve(); c.set_source_rgb(*rgb(stroke)); c.set_line_width(2.2)
    c.set_dash([8,6] if dash else []); c.stroke(); c.set_dash([])
    text(lines,x+w/2,y+h/2,size); return (x,y,w,h)
def arrow(x1,y1,x2,y2,color="#555555",dash=False,label=None,lx=None,ly=None,lcolor=None,width=2.2):
    c.set_source_rgb(*rgb(color)); c.set_line_width(width); c.set_dash([9,7] if dash else [])
    c.move_to(x1,y1); c.line_to(x2,y2); c.stroke(); c.set_dash([])
    a=math.atan2(y2-y1,x2-x1); L=14
    c.move_to(x2,y2); c.line_to(x2-L*math.cos(a-0.4),y2-L*math.sin(a-0.4)); c.line_to(x2-L*math.cos(a+0.4),y2-L*math.sin(a+0.4)); c.close_path(); c.fill()
    if label:
        c.select_font_face(F); c.set_font_size(20); e=c.text_extents(label)
        px=lx if lx is not None else (x1+x2)/2+10; py=ly if ly is not None else (y1+y2)/2
        c.set_source_rgb(1,1,1); c.rectangle(px-4,py-19,e[2]+8,27); c.fill()
        c.set_source_rgb(*rgb(lcolor or color)); c.move_to(px,py+2); c.show_text(label)
def group(x,y,w,h,title,stroke,fill=None,dash=False,bottom=False):
    rrect(x,y,w,h,22)
    if fill: c.set_source_rgb(*rgb(fill)); c.fill_preserve()
    c.set_source_rgb(*rgb(stroke)); c.set_line_width(2); c.set_dash([10,7] if dash else []); c.stroke(); c.set_dash([])
    c.select_font_face(F,cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD); c.set_font_size(23); c.set_source_rgb(*rgb("#333333"))
    c.move_to(x+22,(y+h-18) if bottom else (y+36)); c.show_text(title)

GREEN=("#f4faf0","#2DB400"); BLUE=("#eef4ff","#2563eb"); GRAY=("#ffffff","#8a9099"); RED=("#fff1f0","#d4380d")
# title
# groups
group(300,20,1490,360,"GitHub Actions  ·  매일 06:31, 12:31 KST  ·  서버 없음","#b9d9a6",fill="#fbfcf9",bottom=True)
group(300,500,830,250,"git 데이터 브랜치  ·  실행마다 커밋","#9aa0a6",dash=True,bottom=True)
group(1160,500,630,250,"AWS S3  ·  CloudFormation · 최소 권한 IAM","#e8890c",dash=True,bottom=True)
Y=120; BH=150
api=box(20,Y+10,240,130,["공공데이터포털","가락시장 정산 API"],*BLUE)
ing=box(330,Y,330,BH,["① 수집","10개 품목 · 등급별","최근 7일은 다시 받기"],*GREEN)
trn=box(710,Y,350,BH,["② 학습 · 평가","HGB · XGBoost · DLinear","30일×4 + 최근 60일 평가"],*GREEN)
gx,gy,gw,gh=1225,Y+BH/2,300,200
c.new_path(); c.move_to(gx,gy-gh/2); c.line_to(gx+gw/2,gy); c.line_to(gx,gy+gh/2); c.line_to(gx-gw/2,gy); c.close_path()
c.set_source_rgb(*rgb("#fff7e6")); c.fill_preserve(); c.set_source_rgb(*rgb("#e8890c")); c.set_line_width(2.4); c.stroke()
text(["③ 승격 게이트","직전 가격보다","정확한가?"],gx,gy,21)
pub=box(1420,Y,340,BH,["④ 배포","결과 → 정적 JSON","React 사이트 빌드"],*GREEN)
site=box(1850,Y+10,260,130,["GitHub Pages","딱대 사이트"],*BLUE)
M=Y+BH/2
arrow(260,M,330,M); arrow(660,M,710,M); arrow(1060,M,gx-gw/2,M); arrow(gx+gw/2,M,1420,M); arrow(1760,M,1850,M)
c.select_font_face(F,cairo.FONT_SLANT_NORMAL,cairo.FONT_WEIGHT_BOLD); c.set_font_size(19); c.set_source_rgb(*rgb("#1f9a00")); c.move_to(1385,M-12); c.show_text("예")
c.set_source_rgb(*rgb("#d97706")); c.move_to(1100,Y+BH+44); c.show_text("아니오 → \"예측 보류\"로 게시")
DY=530; DH=130
md=box(330,DY,330,DH,["market-data","가격 CSV (2018년~)"],*GRAY)
fl=box(730,DY,370,DH,["forecast-log","매일의 예측 → 실전 채점"],*GRAY)
ml=box(1185,DY,255,DH,["mlflow.db","최근 7일 · 챔피언"],*GRAY)
ar=box(1535,DY,230,DH,["archive/","지난 후보 run"],*GRAY)
iss=box(1830,DY,290,DH,["GitHub Issues","실패 · 지연 · 누락 알림"],*RED)
wd=box(1855,DY+DH+30,240,58,["watchdog · 6시간마다"],"#ffffff","#d4380d",size=20)
arrow(440,Y+BH,440,DY,dash=True,label="저장",lx=452,ly=455)
arrow(560,DY,780,Y+BH,dash=True,label="읽기",lx=615,ly=455)
arrow(900,Y+BH,900,DY,dash=True,label="예측 기록",lx=912,ly=455)
arrow(1040,Y+BH,1270,DY,dash=True,label="점수 · 선택 이유",lx=1150,ly=455)
arrow(1440,DY+DH/2,1535,DY+DH/2,dash=True)
c.select_font_face(F); c.set_font_size(19); c.set_source_rgb(*rgb("#555555")); c.move_to(1452,DY+DH/2-14); c.show_text("7일 뒤")
# retry loop over the fetch box
c.set_source_rgb(*rgb("#d97706")); c.set_line_width(2.2); c.set_dash([9,7])
c.move_to(560,Y); c.line_to(560,68); c.line_to(430,68); c.line_to(430,Y-16); c.stroke(); c.set_dash([])
arrow(430,Y-22,430,Y,color="#d97706")
c.select_font_face(F); c.set_font_size(20); c.set_source_rgb(*rgb("#d97706")); c.move_to(580,74); c.show_text("연결 안 되면 새 러너로 다시 (최대 2번)")
c.set_source_rgb(*rgb("#d4380d")); c.set_line_width(2.2); c.set_dash([9,7]); c.move_to(1790,330); c.line_to(1975,330); c.line_to(1975,DY-14); c.stroke(); c.set_dash([])
arrow(1975,DY-20,1975,DY,color="#d4380d")
c.select_font_face(F); c.set_font_size(20); c.set_source_rgb(*rgb("#d4380d")); c.move_to(1810,318); c.show_text("실패하면")
arrow(1975,DY+DH+30,1975,DY+DH,dash=True,color="#d4380d")
surf.write_to_png(__file__.replace(".py", ".png"))
