#!/usr/bin/env python3
"""Validación completa del mapa forma → dominio de 2025 con el fichero cognitivo (quinta revisión). La v5
validaba con los primeros 200.000 alumnos (22 sistemas); aquí se recorre el fichero entero para los 38 de
la OCDE. Un alumno tiene respuestas en un dominio si tiene al menos un ítem codificado con prefijo C/D/P
+ M, R o S (como en 27). Salida: salidas/cog_2025.pkl (CNT, CNTSTUID, BOOKID y n.º de ítems por dominio)
y una tabla por país con la proporción de alumnos con respuestas en las formas del mapa y fuera de él.
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
COG = os.path.join(os.path.dirname(BASE), 'PISA2025', 'CY09_MS_COG_20260806.sav')
DOMS = {'MATH': 'M', 'READ': 'R', 'SCIE': 'S'}


def main():
    p = os.path.join(OUT, 'cog_2025.pkl')
    if not os.path.exists(p):
        _, m = pyreadstat.read_sav(COG, metadataonly=True)
        items = {d: [c for c in m.column_names if len(c) > 6 and c[0] in 'CDP' and c[1] == k and c[2:5].isdigit()]
                 for d, k in DOMS.items()}
        print({d: len(v) for d, v in items.items()}, flush=True)
        cols = ['CNT', 'CNTSTUID', 'BOOKID'] + sum(items.values(), []); trozos = []
        for d, _ in pyreadstat.read_file_in_chunks(pyreadstat.read_sav, COG, chunksize=50000, usecols=cols):
            d = d[d.CNT.isin(e.OCDE)]
            r = d[['CNT', 'CNTSTUID', 'BOOKID']].copy()
            for dm, v in items.items(): r[dm] = d[v].notna().sum(1).astype('int16')
            trozos.append(r); print(len(trozos), end=' ', flush=True)
        pd.concat(trozos, ignore_index=True).to_pickle(p)
    C = pd.read_pickle(p)
    q, _ = pyreadstat.read_sav(e.SAV, usecols=['CNT', 'CNTSTUID', 'W_FSTUWT'])
    M = C.merge(q, on=['CNT', 'CNTSTUID'], how='inner'); print('\ncruzados', len(M), 'de', len(C))
    filas = []
    for c, s in M.groupby('CNT'):
        r = {'CNT': c, 'n': len(s)}
        dos = s.BOOKID < 99
        for dm in DOMS:
            enmapa = s.BOOKID.isin(s21.FORMAS[dm]); tiene = s[dm] > 0
            r[f'{dm}_mapa'] = tiene[enmapa].mean(); r[f'{dm}_fuera'] = tiene[dos & ~enmapa].mean()
        filas.append(r)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v5_cog2025_validacion.csv'), index=False)
    print('países', len(T)); print(T.describe().round(4).to_string())


if __name__ == '__main__':
    main()
