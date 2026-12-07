#!/usr/bin/env python3
"""«El fracaso escolar es masculino»: repetición (veredicto de la escuela) frente a PISA
(lo que se sabe), por sexo y cuartil de ESCS. España frente a los otros países OCDE.
Usa la caché de 06 (incluye REPEAT). VP + BRR."""
import os, numpy as np, pandas as pd, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__))
sp1 = importlib.util.spec_from_file_location('b', os.path.join(BASE, '01_brecha_sexo.py'))
b = importlib.util.module_from_spec(sp1); sp1.loader.exec_module(b)
def cuart(v, w):
    q = np.full(len(v), np.nan); ok = ~np.isnan(v)
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]
    r = np.empty(ok.sum()); r[o] = np.minimum(np.ceil(cw * 4), 4); q[ok] = r; return q
d = pd.read_pickle(os.path.join(BASE, 'salidas', 'composicion_2025.pkl')); filas = []
for c, s in d.groupby('CNT'):
    s = s.reset_index(drop=True)
    if s.ESCS.notna().sum() < 1000 or s.REPEAT.notna().mean() < .5: continue
    q = cuart(s.ESCS.values.astype(float), s.W_FSTUWT.values); w = s.W_FSTUWT.values
    rep = s.REPEAT.values
    for k in (1, 4):
        for sx in (0, 1):
            g = (q == k) & (s.CHICO.values == sx); gr = g & ~np.isnan(rep)
            r = {'CNT': c, 'q': k, 'chico': sx, 'repite': 100 * np.average(rep[gr] == 1, weights=w[gr])}
            nr = g & (rep == 0)
            for dom in b.DOM:
                b.PV_D = b.PV[dom]; lo, _ = b.CORTE[dom]
                r[f'{dom}_norep'], r[f'{dom}_norep_ee'] = b.est(s, b.media, nr)
                r[f'{dom}_low_norep'], _ = b.est(s, b.pct(lambda x: x < lo), nr)
            filas.append(r)
    print(c, flush=True)
pd.DataFrame(filas).to_csv(os.path.join(BASE, 'salidas', 'fracaso_masculino.csv'), index=False); print('ok')
