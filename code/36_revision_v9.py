#!/usr/bin/env python3
"""Respuesta a la novena evaluación (versión de envío v9, 21-oct-2026).
 (A) Contrastes conjuntos con covarianza (mismos VP y réplicas): entre evaluados de matemáticas, cambio de P90 − P10;
     cuña muestra completa − evaluados en P10 y P90 por ola y su cambio. Panel de 37 países.
 (B) Apéndice S1: por país y ola, N, s, W_m, W_f, proporción no cubierta, b, π_m, π_f y truncamientos.
 (C) Lectura 2018 con España (publicada en 2020 con advertencia).
 (D) Cuota de chicos entre los no cubiertos: media de países y cociente agregado, con EE (réplicas).
Uso: 36_revision_v9.py <letras>
"""
import os, sys, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
OLAS = ['2015', '2018', '2022', '2025']; UH = 99
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)


def datos(ola):
    if ola == '2025':
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); ev = d.BOOKID.isin(s21.FORMAS['MATH']).values
    else:
        d = pd.read_pickle(os.path.join(OUT, f'eer_{ola}.pkl')); C = pd.read_pickle(os.path.join(OUT, f'cog_{ola}.pkl'))
        ev = ((C.MATH > 0) & (C.BOOKID < UH)).values
    return d, ev


def parte_a():
    filas = []
    for ola in OLAS:
        d, ev = datos(ola)
        for c in e.OCDE:
            m0 = (d.CNT == c).values
            if not m0.any() or c == 'LUX': continue
            s = d[m0]; w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1; sel = ev[m0]
            Y = s[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)
            def g(y, w):
                q = lambda m, p: e.wq(y[m & ch], w[m & ch], p) - e.wq(y[m & ~ch], w[m & ~ch], p)
                todos = np.ones(len(y), bool)
                return np.array([q(todos, .1), q(todos, .9), q(sel, .1), q(sel, .9)])
            est, _, V = e.rubin(np.array([g(Y[:, i], w0) for i in range(10)]), np.array([g(Y[:, 0], R[:, j]) for j in range(80)]))
            def comb(a):
                a = np.array(a); return a @ est, np.sqrt(a @ V @ a)
            r = {'ola': ola, 'CNT': c}
            for k, a in {'ev_p90_p10': [0, 0, -1, 1], 'cuna_p10': [1, 0, -1, 0], 'cuna_p90': [0, 1, 0, -1]}.items():
                r[k], r[k + '_ee'] = comb(a)
            filas.append(r)
        print(ola, flush=True); del d
    A = pd.DataFrame(filas); A.to_csv(os.path.join(OUT, 'eer_v9_contrastes_paises.csv'), index=False)
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in OLAS]); A = A[A.CNT.isin(panel)]
    for k in ['ev_p90_p10', 'cuna_p10', 'cuna_p90']:
        x = A.pivot(index='CNT', columns='ola', values=k); se = A.pivot(index='CNT', columns='ola', values=k + '_ee'); n = len(x)
        niv = {o: (x[o].mean(), x[o].mean() / (np.sqrt((se[o] ** 2).sum()) / n)) for o in OLAS}
        print(k, 'n', n, ' '.join(f'{o}: {m:.2f} (z {z:.1f})' for o, (m, z) in niv.items()))
        for a, b in [('2015', '2025'), ('2022', '2025'), ('2015', '2022')]:
            dd = x[b] - x[a]; s_ = np.sqrt((se[b] ** 2 + se[a] ** 2).sum()) / n
            print('   cambio', a, b, round(dd.mean(), 2), 'z', round(dd.mean() / s_, 2), 'positivos', int((dd > 0).sum()))


def parte_b():
    P = s21.poblacion(); filas = []
    for ola in OLAS:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c]
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
            Wm, Wf = w[ch].sum(), w[~ch].sum(); Um, Uf = N * sh - Wm, N * (1 - sh) - Wf
            filas.append({'cycle': ola, 'country': c, 'N': round(N), 's_male_pct': round(100 * sh, 2), 'W_m': round(Wm), 'W_f': round(Wf),
                          'uncovered_pct': round(100 * (Um + Uf) / N, 1), 'b_pct': round(100 * Um / (Um + Uf), 1) if Um + Uf > 0 else np.nan,
                          'pi_m_pct': round(100 * Wm / (N * sh), 1), 'pi_f_pct': round(100 * Wf / (N * (1 - sh)), 1),
                          'truncated': 'both' if (Um < 0 and Uf < 0) else ('boys' if Um < 0 else ('girls' if Uf < 0 else '')),
                          'in_b_average': 'yes' if (Um + Uf) / N >= .03 else 'no'})
        del d
    S = pd.DataFrame(filas); S.to_csv(os.path.join(BASE, 'EER-supplementary-S1-coverage.csv'), index=False)
    print(S.groupby('cycle').size().to_string()); print(S[S.truncated != ''].to_string(index=False))


def parte_c():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2018.pkl')); filas = []
    for c in e.OCDE:
        s = d[d.CNT == c]
        if len(s) == 0: continue
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
        Y = s[[f'PV{i}READ' for i in range(1, 11)]].values.astype(float)
        f = lambda y, w: np.array([np.average(y[ch], weights=w[ch]) - np.average(y[~ch], weights=w[~ch])])
        est, ee, _ = e.rubin(np.array([f(Y[:, i], w0) for i in range(10)]), np.array([f(Y[:, 0], R[:, j]) for j in range(80)]))
        filas.append({'CNT': c, 'g': est[0], 'ee': ee[0]})
    T = pd.DataFrame(filas); T = T[T.CNT != 'LUX']
    print('2018 lectura: sin España', round(T[T.CNT != 'ESP'].g.mean(), 2), 'n', (T.CNT != 'ESP').sum(), '| con España', round(T.g.mean(), 2), 'n', len(T),
          '| España', round(float(T[T.CNT == 'ESP'].g.iloc[0]), 1), 'EE', round(float(T[T.CNT == 'ESP'].ee.iloc[0]), 1))


def parte_d():
    P = s21.poblacion()
    for ola in OLAS:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl')); U = []
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c]
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = s.MALE.values == 1
            Wa = np.column_stack([s.W_FSTUWT.values] + [s[k].values for k in e.RW]).astype(float)
            U.append((N * sh - Wa[ch].sum(0), N * (1 - sh) - Wa[~ch].sum(0), (N - Wa[:, 0].sum()) / N))
        Um = np.array([u[0] for u in U]); Uf = np.array([u[1] for u in U]); k = np.array([u[2] for u in U]) >= .03
        Um, Uf = Um[k], Uf[k]
        agg = Um.sum(0) / (Um.sum(0) + Uf.sum(0)); est, reps = agg[0], agg[1:]
        print(ola, 'agregado', round(100 * est, 1), 'EE', round(100 * np.sqrt(0.05 * ((reps - est) ** 2).sum()), 2), 'n', int(k.sum()))
        del d


if __name__ == '__main__':
    for p in (sys.argv[1] if len(sys.argv) > 1 else 'abcd'):
        print(f'===== parte {p}', flush=True); globals()['parte_' + p]()
