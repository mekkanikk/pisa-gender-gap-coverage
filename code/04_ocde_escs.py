#!/usr/bin/env python3
"""OCDE 2025: brecha chico − chica en el cuartil nacional bajo y alto de ESCS
(el ESCS 2025 no incluye libros, que las chicas declaran más) y su diferencia,
con EE por VP + BRR. Además, por cuartil, para España y la media OCDE."""
import os, numpy as np, pandas as pd, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('g', os.path.join(BASE, '03_gradiente_libros.py'))
# reutilizamos funciones sin ejecutar 03: copiar lo mínimo
sp1 = importlib.util.spec_from_file_location('b', os.path.join(BASE, '01_brecha_sexo.py'))
b = importlib.util.module_from_spec(sp1); sp1.loader.exec_module(b)
OCDE = ('AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA '
        'JPN KOR LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA').split()


def cuart(v, w):
    q = np.full(len(v), np.nan); ok = ~np.isnan(v)
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]
    r = np.empty(ok.sum()); r[o] = np.minimum(np.ceil(cw * 4), 4); q[ok] = r
    return q


def gapf(ch, g):
    return lambda v, w, _: b.media(v, w, g & ch) - b.media(v, w, g & ~ch)


d = b.cargar('2025'); filas = []
for c in OCDE:
    s = d[d.CNT == c].reset_index(drop=True)
    if s.ESCS.notna().sum() < 1000: continue
    q = cuart(s.ESCS.values.astype(float), s.W_FSTUWT.values); ch = s.CHICO.values == 1
    for dom in b.DOM:
        b.PV_D = b.PV[dom]; r = {'CNT': c, 'dom': dom}
        for k in range(1, 5):
            r[f'q{k}'], r[f'q{k}_ee'] = b.est(s, gapf(ch, q == k), None)
        f1, f4 = gapf(ch, q == 1), gapf(ch, q == 4)
        r['d14'], r['d14_ee'] = b.est(s, lambda v, w, _: f1(v, w, _) - f4(v, w, _), None)
        filas.append(r)
    print(c, flush=True)
pd.DataFrame(filas).to_csv(os.path.join(BASE, 'salidas', 'ocde_gap_escs.csv'), index=False)
print('ok')
