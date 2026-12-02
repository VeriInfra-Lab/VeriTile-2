import sys,runpy,io,contextlib,hashlib,collections,re
alts,corpus=sys.argv[1:3]
sys.argv=['x',corpus]
with contextlib.redirect_stdout(io.StringIO()): g=runpy.run_path(alts)
with contextlib.redirect_stdout(io.StringIO()): new,_=g['run']('C',g['C'])
want=['VeriTile.Dist.Occurrence.onlyAddsTo.match_1','VeriTile.Dist.ReadsFrom._sparseCasesOn_1','VeriTile.Dist.ReadsFrom.match_1']
for k,v in new.items():
    ns=sorted(n for n,_ in v)
    if set(ns)&set(want): print(k,ns)
# merge-group composition: are all merged groups same-family; cross-module?
K={}
for l in open(corpus):
    if l.startswith('K\t'):
        a=l.rstrip('\n').split('\t'); K[a[1]]=a[2:]
kinds=collections.Counter()
for k,v in new.items():
    if len(v)>1:
        ns=[n for n,_ in v]
        mods=len({K[n][5] for n in ns}) if K else 0
        kinds[(k.split('[')[0], 'multi-module' if mods>1 else 'one-module', len({K[n][0] for n in ns}))]+=1
print(kinds)
# same-module same-type proofs merged (should the mkAuxLemma cache have prevented it?)
ex=[sorted(n for n,_ in v) for k,v in new.items() if len(v)>1 and len({K[n][5] for n,_ in v})==1][:4]
for e in ex: print(' one-module group:',e[:4])
