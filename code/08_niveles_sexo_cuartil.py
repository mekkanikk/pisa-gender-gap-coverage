#!/usr/bin/env python3
"""PISA 2025: por sexo × cuartil nacional de ESCS, media, % bajo nivel 2 y % niveles 5-6,
en los tres dominios. España (con EE) y media simple de los otros países OCDE."""
import os, numpy as np, pandas as pd, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__))
sp1 = importlib.util.spec_from_file_location('b', os.path.join(BASE, '01_brecha_sexo.py'))
b = importlib.util.module_from_spec(sp1); sp1.loader.exec_module(b)
OCDE = ('AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA '
        'JPN KOR LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA').split()
def cuart(v, w):
    q = np.full(len(v), np.nan); ok = ~np.isnan(v)
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]
    r = np.empty(ok.sum()); r[o] = np.minimum(np.ceil(cw * 4), 4); q[ok] = r; return q
d = b.cargar('2025'); filas = []
for c in OCDE:
    s = d[d.CNT == c].reset_index(drop=True)
    if s.ESCS.notna().sum() < 1000: continue
    q = cuart(s.ESCS.values.astype(float), s.W_FSTUWT.values)
    for dom in b.DOM:
        b.PV_D = b.PV[dom]; lo, hi = b.CORTE[dom]
        for k in (1, 2, 3, 4):
            for sx in (0, 1):
                g = (q == k) & (s.CHICO.values == sx)
                r = {'CNT': c, 'dom': dom, 'q': k, 'chico': sx}
                r['m'], r['m_ee'] = b.est(s, b.media, g)
                r['low'], r['low_ee'] = b.est(s, b.pct(lambda x: x < lo), g)
                r['top'], r['top_ee'] = b.est(s, b.pct(lambda x: x >= hi), g)
                filas.append(r)
    print(c, flush=True)
pd.DataFrame(filas).to_csv(os.path.join(BASE, 'salidas', 'niveles_sexo_cuartil_2025.csv'), index=False)
print('ok')
