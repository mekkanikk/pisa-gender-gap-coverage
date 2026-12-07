#!/usr/bin/env python3
"""Desplazamiento Q1−Q4 y pendiente continua de la brecha chico − chica en CMPS (resolución
computacional de problemas, PISA 2025), con EE (10 VP + 80 BRR). Signo como en 11."""
import os, numpy as np, pandas as pd, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
for c in e.OCDE:
    s = d[d.CNT == c].reset_index(drop=True)
    if s.ESCS.notna().sum() < 1000 or s.PV1CMPS.isna().all(): continue
    w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = (s.MALE.values == 1).astype(float)
    z = e.zstd(s.ESCS.values.astype(float), w0); q = e.cuart(s.ESCS.values.astype(float), w0); ok = ~np.isnan(z)
    X = np.column_stack([np.ones(ok.sum()), ch[ok], z[ok], ch[ok] * z[ok]])
    G = {k: (q == a) & (ch == b) for k, (a, b) in {'1c': (1, 1), '1f': (1, 0), '4c': (4, 1), '4f': (4, 0)}.items()}
    def f(y, w):
        m = lambda k: np.average(y[G[k]], weights=w[G[k]])
        p10 = lambda k: e.wq(y[G[k]], w[G[k]], .1)
        return np.array([(m('1c') - m('1f')) - (m('4c') - m('4f')), -e.wls(X, y[ok], w[ok])[3],
                         (p10('1c') - p10('1f')) - (p10('4c') - p10('4f'))])
    P = s[[f'PV{i}CMPS' for i in range(1, 11)]].values.astype(float)
    pts = np.array([f(P[:, i], w0) for i in range(10)]); reps = np.array([f(P[:, 0], R[:, j]) for j in range(80)])
    est, ee, _ = e.rubin(pts, reps)
    filas.append({'CNT': c, 'd14': est[0], 'd14_ee': ee[0], 'cont': est[1], 'cont_ee': ee[1], 'p10': est[2], 'p10_ee': ee[2]})
T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_cmps_desplazamiento.csv'), index=False)
for k in ['d14', 'cont', 'p10']:
    m = T[k].mean(); se = np.sqrt((T[k + '_ee'] ** 2).sum()) / len(T)
    print(k, 'n', len(T), 'media', round(m, 2), 'z', round(m / se, 2), 'sig+', int((T[k] / T[k + '_ee'] > 1.96).sum()),
          'sig-', int((T[k] / T[k + '_ee'] < -1.96).sum()), 'ESP', round(float(T.loc[T.CNT == 'ESP', k].iloc[0]), 2),
          round(float(T.loc[T.CNT == 'ESP', k + '_ee'].iloc[0]), 2))
