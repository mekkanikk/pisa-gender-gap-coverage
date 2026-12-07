#!/usr/bin/env python3
"""Tendencia de la brecha en matemáticas entre quienes hicieron matemáticas, con los evaluados tomados de
los ficheros cognitivos (27) en 2015-2022 y de las formas en 2025 (cuarta revisión; sustituye a 25 parte B).
Evaluado: al menos una respuesta codificada en un ítem de matemáticas y forma de dos horas (las formas UH
quedan fuera en todas las olas, como en 2025). Medidas: media, P10, P50, P90, razón de DT, media en DT y
brecha corregida por cobertura (P25 y P10 del país, P10 del propio sexo) con los pesos de los evaluados
reescalados por sexo a los totales de la muestra completa. 10 VP + 80 BRR-Fay. Panel de 37 países.
"""
import os, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
UH = {'2015': 99, '2018': 99, '2022': 99}   # primer código de las formas UH en cada ola; se comprueba en cog_formas_*.csv
MED = ['media', 'p10', 'p50', 'p90', 'ratio_dt', 'media_dt', 'p25_pais', 'p10_pais', 'p10_sexo']


def g(y, w, ch, wf, ch0, N, s):
    sd = lambda m: np.sqrt(np.average((y[m] - np.average(y[m], weights=w[m])) ** 2, weights=w[m]))
    q = lambda p: e.wq(y[ch], w[ch], p) - e.wq(y[~ch], w[~ch], p)
    mg = np.average(y[ch], weights=w[ch]) - np.average(y[~ch], weights=w[~ch])
    # reescalado por sexo a los totales de la muestra completa para la corrección de cobertura
    wr = w.copy(); wr[ch] *= wf[ch0].sum() / w[ch].sum(); wr[~ch] *= wf[~ch0].sum() / w[~ch].sum()
    cr = s21.corr(y, wr, ch, N, s)
    return np.array([mg, q(.1), q(.5), q(.9), sd(ch) / sd(~ch), mg / np.sqrt((sd(ch) ** 2 + sd(~ch) ** 2) / 2),
                     cr[1], cr[2], cr[3]])


def main():
    P = s21.poblacion(); filas = []
    for ola in ['2015', '2018', '2022', '2025']:
        if ola == '2025':
            d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); ev = d.BOOKID.isin(s21.FORMAS['MATH'])
        else:
            d = pd.read_pickle(os.path.join(OUT, f'eer_{ola}.pkl')); C = pd.read_pickle(os.path.join(OUT, f'cog_{ola}.pkl'))
            ev = (C.MATH > 0) & (C.BOOKID < UH[ola])
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; m0 = (d.CNT == c).values
            if len(pp) == 0 or not m0.any() or c == 'LUX': continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); s0 = d[m0]
            W0 = s0.W_FSTUWT.values.astype(float); R0 = s0[e.RW].values.astype(float); ch0 = s0.MALE.values == 1
            for mu, sel in [('todos', np.ones(m0.sum(), bool)), ('evaluados', ev.values[m0])]:
                w0, R, ch = W0[sel], R0[sel], ch0[sel]
                Y = s0[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)[sel]
                est, ee, _ = e.rubin(np.array([g(Y[:, i], w0, ch, W0, ch0, N, sh) for i in range(10)]),
                                     np.array([g(Y[:, 0], R[:, j], ch, R0[:, j], ch0, N, sh) for j in range(80)]))
                r = {'ola': ola, 'CNT': c, 'muestra': mu, 'peso': w0.sum() / W0.sum()}
                for k, a, b in zip(MED, est, ee): r[k], r[k + '_ee'] = a, b
                filas.append(r)
        print(ola, flush=True)
    A = pd.DataFrame(filas); A.to_csv(os.path.join(OUT, 'eer_v4_tendencia_evaluados_paises.csv'), index=False)
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']])
    lin = []
    for mu in ['todos', 'evaluados']:
        S = A[(A.muestra == mu) & A.CNT.isin(panel)]
        for k in MED + ['peso']:
            x = S.pivot(index='CNT', columns='ola', values=k); fila = {'muestra': mu, 'medida': k, 'n': len(x)}
            for o in ['2015', '2018', '2022', '2025']: fila[o] = x[o].mean()
            if k != 'peso':
                se = S.pivot(index='CNT', columns='ola', values=k + '_ee')
                for a, b in [('2015', '2025'), ('2022', '2025'), ('2015', '2022')]:
                    dd = x[b] - x[a]; s_ = np.sqrt((se[b] ** 2 + se[a] ** 2).sum()) / len(dd)
                    fila[f'd{a[2:]}_{b[2:]}'], fila[f'z{a[2:]}_{b[2:]}'], fila[f'pos{a[2:]}_{b[2:]}'] = dd.mean(), dd.mean() / s_, int((dd > 0).sum())
            lin.append(fila)
    L = pd.DataFrame(lin); L.to_csv(os.path.join(OUT, 'eer_v4_tendencia_evaluados_resumen.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30)
    print(L.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
