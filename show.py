import json
t=open('r.json',encoding='utf-8').read()
try: d=json.loads(t)
except Exception as e: print('ROW strict error',e)
try: d=json.loads(t,strict=False)
except Exception as e:
    print('ROW loose error',e, repr(t[max(0,getattr(e,'pos',0)-150):getattr(e,'pos',0)+100])); raise SystemExit
def walk(x,p=''):
    if isinstance(x,dict):
        for k,v in x.items(): walk(v,p+'.'+k)
    elif isinstance(x,list):
        print('ROW list',p,len(x)); 
        if x: walk(x[0],p+'[0]')
    else: print('ROW',p,'=',str(x)[:260].replace(chr(10),' '))
walk(d)
def items(x):
    if isinstance(x,dict):
        if 'title' in x: yield x
        else:
            for v in x.values(): yield from items(v)
    elif isinstance(x,list):
        for v in x: yield from items(v)
for i in items(d): print('ROW T',(i.get('files') if '할당' in i['title'] else ''),i.get('itemId'),i.get('registDate'),i.get('groupCode'),len(str(i.get('contents') or '')),i['title'][:60])

import re,html
for i in items(d):
    if re.search('물가|할당관세|농산물|성수품|김장',i['title']): print('ROW C',i['itemId'],i['title'],'||',' '.join(html.unescape(re.sub('<[^>]+>',' ',i['contents'])).split())[:500])
