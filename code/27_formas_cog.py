#!/usr/bin/env python3
"""Qué alumnos respondieron ítems de cada dominio en 2015, 2018 y 2022, desde los ficheros cognitivos
(cuarta revisión). Sustituye a la clasificación por Otsu de 25: un alumno «evaluado» en un dominio es
el que tiene al menos una respuesta codificada en un ítem de ese dominio (prefijos C/D/P + M, R, S).
Salida: salidas/cog_{ola}.pkl, alineado con el índice de eer_{ola}.pkl (n.º de ítems con respuesta por
dominio), y una tabla por BOOKID con la proporción de alumnos con respuestas en cada dominio.
Uso: 27_formas_cog.py <ola> <ruta del .sav cognitivo>
"""
import os, sys, numpy as np, pandas as pd, pyreadstat, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s13 = mod('s13', '13_persistencia_olas.py')
DOMS = {'MATH': 'M', 'READ': 'R', 'SCIE': 'S'}


def main(ola, sav):
    _, m = pyreadstat.read_sav(sav, metadataonly=True)
    items = {d: [c for c in m.column_names if len(c) > 6 and c[0] in 'CDP' and c[1] == k and c[2:5].isdigit()]
             for d, k in DOMS.items()}
    print(ola, {d: len(v) for d, v in items.items()}, flush=True)
    trozos = []
    for off in range(0, m.number_rows, 40000):
        cols = ['CNT', 'CNTSTUID', 'BOOKID'] + sum(items.values(), [])
        d, _ = pyreadstat.read_sav(sav, usecols=cols, row_offset=off, row_limit=40000)
        d = d[d.CNT.isin(e.OCDE)]
        r = d[['CNT', 'CNTSTUID', 'BOOKID']].copy()
        for dm, v in items.items(): r[dm] = d[v].notna().sum(1).astype('int16')
        trozos.append(r); print(off, end=' ', flush=True)
    C = pd.concat(trozos, ignore_index=True)
    q, _ = pyreadstat.read_sav(s13.F[ola], usecols=['CNT', 'CNTSTUID'])
    E = pd.read_pickle(os.path.join(OUT, f'eer_{ola}.pkl'))
    q = q.loc[E.index]
    M = q.reset_index().merge(C, on=['CNT', 'CNTSTUID'], how='left').set_index('index')
    print('\nsin cruce:', int(M.BOOKID.isna().sum()), 'de', len(M))
    M[['BOOKID'] + list(DOMS)].to_pickle(os.path.join(OUT, f'cog_{ola}.pkl'))
    w = E.W_FSTUWT
    T = pd.DataFrame({dm: (M[dm] > 0).groupby(M.BOOKID).mean() for dm in DOMS})
    T['peso'] = w.groupby(M.BOOKID).sum() / w.sum(); T['n'] = M.groupby('BOOKID').size()
    T.to_csv(os.path.join(OUT, f'cog_formas_{ola}.csv'))
    pd.set_option('display.max_rows', 200); print(T.round(3).to_string())
    for dm in DOMS:
        x = M[dm] > 0
        print(dm, 'evaluados (peso):', round(np.average(x, weights=w), 3),
              '| formas mixtas (0,02-0,98):', int(((T[dm] > .02) & (T[dm] < .98)).sum()))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2])
