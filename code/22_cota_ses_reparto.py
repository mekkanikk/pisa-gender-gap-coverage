#!/usr/bin/env python3
"""Revisión: desplazamiento Q1 − Q4 corregido por cobertura con reparto explícito (17-oct-2026).
Los no cubiertos de cada sexo (U_c, U_f medidos en 19) se reparten entre cuartiles nacionales de
ESCS: una fracción a al Q1 y (1 − a)/3 a cada uno de Q2, Q3 y Q4 (a = 0,25 reparto como la
población; a = 0,4 y 0,55 más pobres). Dentro de cada cuartil puntúan en el P10 de su sexo en
ese cuartil. Se recalcula d14 dentro de cada VP y cada réplica BRR (U fijo, el de 19).
"""
import os, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
A = (0.25, 0.4, 0.55)


def f(Y, w, ch, q, Uc, Uf):
    W = w.sum(); out = []
    for di in range(Y.shape[1]):
        y = Y[:, di]
        def m(k, sexo, a):
            g = (q == k) & (ch if sexo == 'c' else ~ch)
            u = (Uc if sexo == 'c' else Uf) * W * (a if k == 1 else (1 - a) / 3)
            return (np.sum(w[g] * y[g]) + u * e.wq(y[g], w[g], .1)) / (w[g].sum() + u)
        for a in (0.0,) + A:
            out.append((m(1, 'c', a) - m(1, 'f', a)) - (m(4, 'c', a) - m(4, 'f', a)))
    return np.array(out)


def main():
    d = e.cargar(); N = pd.read_csv(os.path.join(OUT, 'eer_no_cubiertos_sexo.csv')).set_index('CNT'); filas = []
    for c in N.index:
        s = d[(d.CNT == c) & d.ESCS.notna()].reset_index(drop=True)
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
        q = e.cuart(s.ESCS.values.astype(float), w0)
        U, b = N.loc[c, 'U'], float(np.clip(N.loc[c, 'b_real'], 0, 1))
        Uc, Uf = U * b / (1 - U), U * (1 - b) / (1 - U)   # en proporción de la población cubierta
        P = [s[[e.PV[dm][i] for dm in e.DOM]].values.astype(float) for i in range(10)]
        est, ee, _ = e.rubin(np.array([f(P[i], w0, ch, q, Uc, Uf) for i in range(10)]),
                             np.array([f(P[0], R[:, j], ch, q, Uc, Uf) for j in range(80)]))
        r = {'CNT': c}; i = 0
        for dm in e.DOM:
            for a in (0.0,) + A:
                r[f'{dm}_a{a}'], r[f'{dm}_a{a}_ee'] = est[i], ee[i]; i += 1
        filas.append(r); print(c, flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_cota_ses_reparto.csv'), index=False)
    for dm in e.DOM:
        for a in (0.0,) + A:
            k = f'{dm}_a{a}'; m = T[k].mean(); se = np.sqrt((T[k + '_ee'] ** 2).sum()) / len(T)
            print(dm, 'a', a, round(m, 2), 'z', round(m / se, 2), 'positivos', int((T[k] > 0).sum()))


if __name__ == '__main__':
    main()
