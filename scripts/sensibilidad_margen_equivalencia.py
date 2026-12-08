"""Sensibilidad del veredicto de equivalencia (TOST de Tango con Holm) al
margen elegido, sobre la tabla de la fase formal."""
import sys, itertools, csv, numpy as np
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / 'src' / 'tesis_sim'))
from tesis_sim.analisis import tango_tost, tango_ic, holm
R=list(csv.DictReader(open(RAIZ / 'resultados/e6/formal/tabla.csv')))
E={}
for r in R:
    E[(r['nivel_ruido_idx'],r['downwash']=='True',r['estrategia'],r['mapa_id'],r['repeticion'])]=r['exito']=='True'
inst=sorted({(r['mapa_id'],r['repeticion']) for r in R})
def cnt(k1,k2):
    b=sum(E[k1+i] and not E[k2+i] for i in inst); c=sum(E[k2+i] and not E[k1+i] for i in inst); return b,c,len(inst)
for lvl in '012':
    est=sorted({k[2] for k in E if k[0]==lvl and not k[1]})
    pares=list(itertools.combinations(est,2)); info=[]
    res={m:[] for m in (0.05,0.10,0.15)}
    for a,bn in pares:
        b,c,n=cnt((lvl,False,a),(lvl,False,bn)); lo,hi=tango_ic(b,c,n,0.90)
        info.append((a,bn,(b-c)/n,lo,hi,max(abs(lo),abs(hi))))
        for m in res: res[m].append(tango_tost(b,c,n,m))
    for m in res: print(f'nivel {lvl} margen {m}: equivalentes Holm {sum(holm(res[m])<0.05)}/{len(pares)}, sin Holm {sum(np.array(res[m])<0.05)}')
    for t in sorted(info,key=lambda t:t[5])[:4]: print('   ',t[0],t[1],f'dif {t[2]*100:.1f} IC90 [{t[3]*100:.1f},{t[4]*100:.1f}] margen_min {t[5]*100:.1f}')
for m in (0.05,0.10,0.15):
    ps=[];inf=[]
    for e in ['polilla','dqn','kld_clustering']:
        b,c,n=cnt(('0',True,e),('0',False,e)); ps.append(tango_tost(b,c,n,m)); lo,hi=tango_ic(b,c,n,0.90); inf.append(f'{e} [{lo*100:.3f},{hi*100:.3f}]')
    print('downwash',m,[round(v,3) for v in holm(ps)],inf)
