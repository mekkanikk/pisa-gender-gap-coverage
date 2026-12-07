#!/usr/bin/env python3
"""España 2025: brecha chico − chica por origen (libros en casa) y por comunidad.
Reutiliza la caché de 01_brecha_sexo.py. Mismo método (10 VP + 80 BRR-Fay)."""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('b', os.path.join(BASE, '01_brecha_sexo.py'))
b = importlib.util.module_from_spec(sp); sp.loader.exec_module(b)
_, meta = pyreadstat.read_sav(b.F['2025'], metadataonly=True)
lab = meta.variable_value_labels.get('REGION', {})
d = b.cargar('2025'); e = d[d.CNT == 'ESP']
filas = []
grupos = {'Libros 0-25': e.ST255Q01JA <= 3, 'Libros 26+': e.ST255Q01JA >= 4,
          'Libros 0-10': e.ST255Q01JA <= 2, 'Libros 200+': e.ST255Q01JA >= 6}
for g, m in grupos.items():
    for dom in b.DOM:
        filas.append({'grupo': g, 'dom': dom, **b.brechas(e[m.values], dom)})
for r, s in e.groupby('REGION'):
    if len(s) < 800: continue
    for dom in b.DOM:
        filas.append({'grupo': lab.get(r, r), 'dom': dom, **b.brechas(s, dom)})
pd.DataFrame(filas).to_csv(os.path.join(BASE, 'salidas', 'espana_sexo_origen_region_2025.csv'), index=False)
print('ok')
