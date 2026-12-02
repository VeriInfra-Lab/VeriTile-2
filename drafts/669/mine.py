import sys,runpy,io,contextlib,hashlib,json
alts,corpus,touched=sys.argv[1:4]
sys.argv=['x',corpus]
with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path(alts)
sha=lambda s:hashlib.sha256(s.encode()).hexdigest()
T={l[1:].split('\t')[0] for l in open(touched)}
res={}
for nm in ['A','B','AB','C']:
    with contextlib.redirect_stdout(io.StringIO()): new,_=g['run'](nm,g[nm])
    ch=set(); merged=set()
    for k,v in new.items():
        for n,h in v:
            if k!=n or h!=sha(g['D'][n]): ch.add(n)
        if len(v)>1: merged|={n for n,_ in v}
    res[nm]=sorted(ch)
    print(nm,'changed total',len(ch),'of which touched by #773',len(ch&T),'/',len(T),'| rows in merge groups',len(merged),'groups',sum(len(v)>1 for v in new.values()))
json.dump(res,open('changed_main.json','w'))
