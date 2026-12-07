#!/usr/bin/env python3
"""Respuesta a la tercera revisión externa (borrador v3, 18-oct-2026).
 (A) Formas que miden cada dominio en 2015, 2018 y 2022, como en 2025: DT de los 10 VP dentro del
     alumno, media por BOOKID, y corte de Otsu ponderado (dos grupos que minimizan la varianza
     intra-grupo) sobre las formas; las formas de una hora (BOOKID ≥ 99) quedan fuera.
 (B) Tendencia de la brecha en matemáticas (media, P10, P50, P90) solo entre quienes hicieron
     matemáticas en cada ola, panel de 37. 10 VP + 80 BRR-Fay.
 (C) Tabla 3 y cotas de Lee 2025 entre quienes hicieron cada dominio: los pesos de los evaluados se
     reescalan por sexo para que sumen W_c y W_f de la muestra completa (π_c, π_f intactas).
 (D) Brecha media en DT de cada ola (comprobación de dispersión de la escala), panel de 37.
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py'); s23 = mod('s23', '23_cotas_peor_caso.py')
s13 = mod('s13', '13_persistencia_olas.py')


def otsu(x, w):
    o = np.argsort(x); x, w = x[o], w[o]; mejor, corte = np.inf, None
    for k in range(1, len(x)):
        a, b = slice(0, k), slice(k, None)
        v = sum(w[s].sum() * np.average((x[s] - np.average(x[s], weights=w[s])) ** 2, weights=w[s]) for s in (a, b))
        if v < mejor: mejor, corte = v, (x[k - 1] + x[k]) / 2
    return corte


def formas(ola):
    d = pd.read_pickle(os.path.join(OUT, f'eer_{ola}.pkl')); p = os.path.join(OUT, f'bookid_{ola}.pkl')
    if not os.path.exists(p):
        b, _ = pyreadstat.read_sav(s13.F[ola], usecols=['CNT', 'BOOKID']); b = b.loc[d.index]
        b[['BOOKID']].to_pickle(p)
    d = d.assign(BOOKID=pd.read_pickle(p).BOOKID.values)
    d = d[d.BOOKID < 99]; mapa = {}
    for dom in e.DOM:
        sd = d[[f'PV{i}{dom}' for i in range(1, 11)]].std(axis=1)
        T = pd.DataFrame({'sd': sd.groupby(d.BOOKID).mean(), 'w': d.groupby('BOOKID').W_FSTUWT.sum()})
        c = otsu(T.sd.values, T.w.values); si = T[T.sd < c]
        mapa[dom] = set(si.index)
        print(ola, dom, 'corte', round(c, 1), 'formas', len(si), 'de', len(T), 'peso', round(si.w.sum() / T.w.sum(), 3),
              'medias', round(np.average(si.sd, weights=si.w), 1), round(np.average(T[T.sd >= c].sd, weights=T[T.sd >= c].w), 1) if (T.sd >= c).any() else '-')
    return d, mapa


def g(y, w, ch):
    sd = lambda m: np.sqrt(np.average((y[m] - np.average(y[m], weights=w[m])) ** 2, weights=w[m]))
    q = lambda p: e.wq(y[ch], w[ch], p) - e.wq(y[~ch], w[~ch], p)
    mg = np.average(y[ch], weights=w[ch]) - np.average(y[~ch], weights=w[~ch])
    return np.array([mg, q(.1), q(.5), q(.9), mg / np.sqrt((sd(ch) ** 2 + sd(~ch) ** 2) / 2)])


def parte_b():
    filas = []
    datos = {o: formas(o) for o in ['2015', '2018', '2022']}
    d25 = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl'))
    datos['2025'] = (d25, {'MATH': s21.FORMAS['MATH']})
    for ola, (d, mapa) in datos.items():
        for c in e.OCDE:
            s0 = d[d.CNT == c]
            if len(s0) == 0 or c == 'LUX': continue
            for mu in ['todos', 'evaluados']:
                s = s0 if mu == 'todos' else s0[s0.BOOKID.isin(mapa['MATH'])]
                w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
                Y = s[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)
                est, ee, _ = e.rubin(np.array([g(Y[:, i], w0, ch) for i in range(10)]),
                                     np.array([g(Y[:, 0], R[:, j], ch) for j in range(80)]))
                r = {'ola': ola, 'CNT': c, 'muestra': mu, 'peso': w0.sum() / s0.W_FSTUWT.sum()}
                for k, a, b in zip(['media', 'p10', 'p50', 'p90', 'media_dt'], est, ee): r[k], r[k + '_ee'] = a, b
                filas.append(r)
        print(ola, flush=True)
    A = pd.DataFrame(filas); A.to_csv(os.path.join(OUT, 'eer_tendencia_evaluados_paises.csv'), index=False)
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']])
    lin = []
    for mu in ['todos', 'evaluados']:
        S = A[(A.muestra == mu) & A.CNT.isin(panel)]
        for k in ['media', 'p10', 'p50', 'p90', 'media_dt', 'peso']:
            x = S.pivot(index='CNT', columns='ola', values=k); fila = {'muestra': mu, 'medida': k, 'n': len(x)}
            for o in ['2015', '2018', '2022', '2025']: fila[o] = x[o].mean()
            if k != 'peso':
                se = S.pivot(index='CNT', columns='ola', values=k + '_ee')
                for a in ['2015', '2022']:
                    dd = x['2025'] - x[a]; s_ = np.sqrt((se['2025'] ** 2 + se[a] ** 2).sum()) / len(dd)
                    fila[f'd{a}'], fila[f'z{a}'], fila[f'pos{a}'] = dd.mean(), dd.mean() / s_, int((dd > 0).sum())
                dd = x['2022'] - x['2015']; s_ = np.sqrt((se['2022'] ** 2 + se['2015'] ** 2).sum()) / len(dd)
                fila['d15_22'], fila['z15_22'] = dd.mean(), dd.mean() / s_
            lin.append(fila)
    L = pd.DataFrame(lin); L.to_csv(os.path.join(OUT, 'eer_tendencia_evaluados_resumen.csv'), index=False)
    print(L.round(2).to_string(index=False))


def parte_c():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; s0 = d[d.CNT == c]
        if len(pp) == 0 or len(s0) == 0 or s0.PV1CMPS.isna().all(): continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
        ch0 = s0.MALE.values == 1; W0 = s0.W_FSTUWT.values.astype(float); R0 = s0[e.RW].values.astype(float)
        for dom in ['MATH', 'READ', 'SCIE', 'CMPS']:
            sel = s0.BOOKID.isin(s21.FORMAS[dom]).values; s = s0[sel]; ch = ch0[sel]
            def esc(wf, wsub):   # reescala por sexo a los totales de la muestra completa
                out = wsub.copy()
                out[ch] *= wf[ch0].sum() / wsub[ch].sum(); out[~ch] *= wf[~ch0].sum() / wsub[~ch].sum()
                return out
            w0 = esc(W0, W0[sel]); R = np.column_stack([esc(R0[:, j], R0[sel, j]) for j in range(80)])
            Y = s[[f'PV{i}{dom}' for i in range(1, 11)]].values.astype(float)
            fun = lambda y, w: np.concatenate([s21.corr(y, w, ch, N, sh)[:4], s23.f(y, w, ch, N, sh)[[4, 5, 6, 7, 8, 9]]])
            est, ee, _ = e.rubin(np.array([fun(Y[:, i], w0) for i in range(10)]),
                                 np.array([fun(Y[:, 0], R[:, j]) for j in range(80)]))
            r = {'CNT': c, 'dom': dom}
            for k, a, b in zip(['obs', 'p25_pais', 'p10_pais', 'p10_sexo', 'lee_lo', 'lee_hi', 'lee_p10_lo', 'lee_p10_hi',
                                'lee_p90_lo', 'lee_p90_hi'], est, ee): r[k], r[k + '_ee'] = a, b
            filas.append(r)
        print(c, end=' ', flush=True)
    C = pd.DataFrame(filas); C.to_csv(os.path.join(OUT, 'eer_cobertura_evaluados_paises.csv'), index=False)
    lin = []
    for dom, S in C.groupby('dom'):
        for k in [x for x in C.columns if x not in ('CNT', 'dom') and not x.endswith('_ee')]:
            m = S[k].mean(); se = np.sqrt((S[k + '_ee'] ** 2).sum()) / len(S)
            lin.append({'dom': dom, 'medida': k, 'n': len(S), 'media': m, 'z': m / se})
    L = pd.DataFrame(lin); L.to_csv(os.path.join(OUT, 'eer_cobertura_evaluados_resumen.csv'), index=False)
    print(); print(L.pivot_table(index='medida', columns='dom', values=['media', 'z']).round(1).to_string())


if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    parte_b(); parte_c()
