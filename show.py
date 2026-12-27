import html,re
from app.ingest.policy import related_crops
t=open('r.json',encoding='utf-8').read()
P=re.compile(r'"itemId"\s*:\s*"(\d+)",\s*"registDate"\s*:\s*"([^"]*)".*?"groupCode"\s*:\s*"([^"]*)",\s*"title"\s*:\s*"(.*?)",\s*"contents"\s*:\s*"(.*?)"\s*(?:,\s*"files"|\})',re.S)
R=P.findall(t); print('ROW ids',len(re.findall('"itemId"',t)),'parsed',len(R), re.findall(r'"(?:totalCnt|resultMsg|pageUnit)"\s*:\s*"?[^",\n]*',t))
clean=lambda s:' '.join(html.unescape(re.sub(r'<[^>]+>',' ',s.replace('\\"','"').replace('\\n',' '))).split())
for i,d,g,a,b in R:
    a,b=clean(a),clean(b); c=related_crops(a,b)
    if c is not None or re.search('물가|할당관세|농산물|농축|성수품|김장|채소|먹거리|식품',a): print('ROW',i,d[:10],g,c,len(b),a[:90],'||',b[:200])
print('ROW tail',repr(t[-500:]))
