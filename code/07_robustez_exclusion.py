#!/usr/bin/env python3
"""¿Explica la exclusión muestral el desplazamiento Q1−Q4 en España? PISA 2025.
La OCDE (2026, Vol. I, pp. 17-18) localiza el aumento de exclusiones dentro de los centros
en Cataluña (5,6 % → 23,2 %) y Murcia (4,1 % → 12,7 %). Prueba: repetir el cálculo sin esas
dos comunidades (cuartiles recalculados sobre el resto) y con ellas solas no hay muestra
suficiente. Además, 2022 (exclusión nacional 4,0 %) con el mismo método, como contraste."""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__))
sp1 = importlib.util.spec_from_file_location('b', os.path.join(BASE, '01_brecha_sexo.py'))
b = importlib.util.module_from_spec(sp1); sp1.loader.exec_module(b)
_, meta = pyreadstat.read_sav(b.F['2025'], metadataonly=True)
lab = meta.variable_value_labels['REGION']


def cuart(v, w):
    q = np.full(len(v), np.nan); ok = ~np.isnan(v)
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]
    r = np.empty(ok.sum()); r[o] = np.minimum(np.ceil(cw * 4), 4); q[ok] = r
    return q


def d14(s):
    s = s.reset_index(drop=True); q = cuart(s.ESCS.values.astype(float), s.W_FSTUWT.values)
    ch = s.CHICO.values == 1; out = {}
    for dom in b.DOM:
        b.PV_D = b.PV[dom]; r = {}
        for k in (1, 4):
            g = q == k
            r[k] = b.est(s, lambda v, w, _, g=g: b.media(v, w, g & ch) - b.media(v, w, g & ~ch), None)
        g1, g4 = q == 1, q == 4
        f = lambda v, w, _: ((b.media(v, w, g1 & ch) - b.media(v, w, g1 & ~ch)) - (b.media(v, w, g4 & ch) - b.media(v, w, g4 & ~ch)))
        out[dom] = (r[1], r[4], b.est(s, f, None))
    return out


filas = []
e = b.cargar('2025'); e = e[e.CNT == 'ESP']
nom = e.REGION.map(lab)
casos = {'España 2025': e,
         'España 2025 sin Cataluña ni Murcia': e[~nom.str.contains('Catalonia|Murcia', na=False)],
         'España 2025 sin Cataluña': e[~nom.str.contains('Catalonia', na=False)]}
e22 = b.cargar('2022'); casos['España 2022'] = e22[e22.CNT == 'ESP']
for k, s in casos.items():
    for dom, ((q1, q1e), (q4, q4e), (dd, de)) in d14(s).items():
        filas.append({'caso': k, 'dom': dom, 'q1': q1, 'q1_ee': q1e, 'q4': q4, 'q4_ee': q4e, 'd14': dd, 'd14_ee': de, 'n': len(s)})
    print(k, flush=True)
t = pd.DataFrame(filas); t.to_csv(os.path.join(BASE, 'salidas', 'robustez_exclusion.csv'), index=False)
print(t.round(1).to_string())
