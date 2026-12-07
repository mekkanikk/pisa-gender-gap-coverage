#!/usr/bin/env python3
"""Bloque principal del paper: la brecha general chico − chica, todos los alumnos (17-oct-2026).
 (A) Olas 2015, 2018, 2022 y 2025, 37-38 OCDE: brecha en la media, P10, P50, P90 y cociente de DT
     (chicos/chicas), MATH, READ, SCIE (+ CMPS en 2025). 10 VP + 80 BRR-Fay.
 (B) 2025, brecha corregida por cobertura: a la muestra se añade la población no cubierta de cada
     sexo medida en 19 (población ONU × cuota − pesos PISA), con puntuación (i) del P10 de su sexo,
     (ii) del P10 común del país, (iii) del P25 común. Solo VP (ajuste determinista).
Sin filtrar por ESCS. ⚠️ Lectura de España 2018 fuera (no publicada).
"""
import os, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
MED = ['media', 'p10', 'p50', 'p90', 'ratio_sd']


def sd(y, w):
    m = np.average(y, weights=w); return np.sqrt(np.average((y - m) ** 2, weights=w))


def f(y, w, ch):
    c, g = ch, ~ch
    return np.array([np.average(y[c], weights=w[c]) - np.average(y[g], weights=w[g])] +
                    [e.wq(y[c], w[c], p) - e.wq(y[g], w[g], p) for p in (.1, .5, .9)] +
                    [sd(y[c], w[c]) / sd(y[g], w[g])])


def olas():
    filas = []
    for ola in ['2015', '2018', '2022', '2025']:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        doms = e.DOM + (['CMPS'] if ola == '2025' else [])
        for c in e.OCDE:
            s = d[d.CNT == c].reset_index(drop=True)
            if len(s) == 0: continue
            w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
            for dom in doms:
                if s[f'PV1{dom}'].isna().all() or (ola == '2018' and c == 'ESP' and dom == 'READ'): continue
                P = s[[f'PV{i}{dom}' for i in range(1, 11)]].values.astype(float)
                pts = np.array([f(P[:, i], w0, ch) for i in range(10)])
                reps = np.array([f(P[:, 0], R[:, j], ch) for j in range(80)])
                est, ee, _ = e.rubin(pts, reps)
                r = {'ola': ola, 'CNT': c, 'dom': dom}
                for k, a, b in zip(MED, est, ee): r[k], r[k + '_ee'] = a, b
                filas.append(r)
        print(ola, flush=True); del d
    return pd.DataFrame(filas)


def cobertura():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl'))
    N = pd.read_csv(os.path.join(OUT, 'eer_no_cubiertos_sexo.csv')).set_index('CNT')
    filas = []
    for c in N.index:
        s = d[d.CNT == c].reset_index(drop=True); w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
        U = N.loc[c, 'U'] * w.sum() / (1 - N.loc[c, 'U']); b = float(np.clip(N.loc[c, 'b_real'], 0, 1))
        mc, mf = U * b, U * (1 - b); r = {'CNT': c, 'U': N.loc[c, 'U'], 'b': b}
        for dom in e.DOM + ['CMPS']:
            v = {k: [] for k in ['obs', 'p10_sexo', 'p10_comun', 'p25_comun']}
            for i in range(1, 11):
                y = s[f'PV{i}{dom}'].values.astype(float)
                Mc, Mf = np.average(y[ch], weights=w[ch]), np.average(y[~ch], weights=w[~ch])
                Wc, Wf = w[ch].sum(), w[~ch].sum()
                aj = lambda sc, sf: (Mc * Wc + sc * mc) / (Wc + mc) - (Mf * Wf + sf * mf) / (Wf + mf)
                v['obs'].append(Mc - Mf)
                v['p10_sexo'].append(aj(e.wq(y[ch], w[ch], .1), e.wq(y[~ch], w[~ch], .1)))
                p10, p25 = e.wq(y, w, .1), e.wq(y, w, .25)
                v['p10_comun'].append(aj(p10, p10)); v['p25_comun'].append(aj(p25, p25))
            for k, x in v.items(): r[f'{dom}_{k}'] = np.mean(x)
        filas.append(r)
    return pd.DataFrame(filas)


def main():
    T = olas(); T.to_csv(os.path.join(OUT, 'eer_brecha_general_olas_paises.csv'), index=False)
    lin = []
    for (ola, dom), S in T.groupby(['ola', 'dom']):
        for k in MED:
            v = S[[k, k + '_ee']].dropna(); m = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
            ref = 1 if k == 'ratio_sd' else 0; zz = (v.iloc[:, 0] - ref) / v.iloc[:, 1]
            lin.append({'ola': ola, 'dom': dom, 'medida': k, 'n': len(v), 'media': m, 'z': (m - ref) / se,
                        'sig_chicos': int((zz > 1.96).sum()), 'sig_chicas': int((zz < -1.96).sum())})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_brecha_general_olas_resumen.csv'), index=False)
    pd.set_option('display.width', 220); pd.set_option('display.max_rows', 200)
    print(M.pivot_table(index=['dom', 'medida'], columns='ola', values='media').round(2).to_string())
    print(M[M.ola == '2025'][['dom', 'medida', 'n', 'z', 'sig_chicos', 'sig_chicas']].round(1).to_string(index=False))
    C = cobertura(); C.to_csv(os.path.join(OUT, 'eer_brecha_general_cobertura.csv'), index=False)
    print(C[[c for c in C.columns if c not in ('CNT', 'U', 'b')]].mean().round(2).to_string())
    print(C.loc[C.CNT == 'ESP'].round(2).T.to_string())


if __name__ == '__main__':
    main()
