#!/usr/bin/env python3
"""Complemento de 18: con la U real de cada país y una fracción a de lo no cubierto en el Q1,
¿qué cuota de chicos b* entre los no cubiertos anula d14? (chicos y chicas en el P10 de su
sexo en el Q1). b* cerca de 0,5 = el desplazamiento solo sobrevive si lo no cubierto es
paritario. a = 0,25 (no cubiertos repartidos como la población) y 0,4 (más pobres)."""
import os, numpy as np, pandas as pd, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('c18', os.path.join(BASE, '18_cota_todos.py'))
c18 = importlib.util.module_from_spec(sp); sp.loader.exec_module(c18); e = c18.e
d = e.cargar(); R = pd.read_csv(os.path.join(OUT, 'eer_cota_todos_paises.csv')); filas = []
for _, r in R.iterrows():
    s = d[(d.CNT == r.CNT) & d.ESCS.notna()].reset_index(drop=True); out = {'CNT': r.CNT, 'U': r.U}
    for a in (0.25, 0.4):
        for dom in e.DOM:
            f = lambda b: c18.d14_aj(s, r.U * a * b, r.U * a * (1 - b))[dom]
            if f(0.0) <= 0: b = 0.0
            elif f(1.0) > 0: b = 1.0
            else:
                lo, hi = 0.0, 1.0
                for _ in range(20):
                    mid = (lo + hi) / 2; lo, hi = (mid, hi) if f(mid) > 0 else (lo, mid)
                b = (lo + hi) / 2
            out[f'{dom}_bstar_a{a}'] = b
    filas.append(out); print(r.CNT, {k: round(v, 2) for k, v in out.items() if 'bstar' in k}, flush=True)
B = pd.DataFrame(filas); B.to_csv(os.path.join(OUT, 'eer_cota_cuota_chicos.csv'), index=False)
print(B.drop(columns=['CNT', 'U']).describe().round(2).to_string())
pos = B[[c for c in B.columns if 'bstar' in c]]
print('países con b*>0,5 (el efecto sobrevive con paridad):'); print((pos > 0.5).sum().to_string())
print('países con b*>0,6:'); print((pos > 0.6).sum().to_string())
