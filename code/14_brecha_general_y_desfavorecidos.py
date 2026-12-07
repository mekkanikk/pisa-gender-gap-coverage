#!/usr/bin/env python3
"""Apartados 1 y 3 del paper para EER (17-oct-2026). PISA 2025, 37 OCDE.

Apartado 1, brecha general (chico − chica) en MATH, READ, SCIE y CMPS (resolución
computacional de problemas, dominio nuevo de 2025): media, P10, P90 y cociente de DT.
Apartado 3, desfavorecidos: gradiente socioeconómico (media Q4 − media Q1 de ESCS) por
separado para chicas y chicos, en la media y en el P10; % bajo el nivel 2 en el Q1 por sexo
(MATH, READ, SCIE; sin cortes publicados para CMPS); repetición (REPEAT) por sexo en Q1 y Q4.
Si el gradiente de las chicas es más empinado que el de los chicos, la desventaja pesa más
sobre ellas (es el desplazamiento de 11, descompuesto por sexo).
Método PISA: 10 VP + 80 BRR-Fay; REPEAT sin VP, solo BRR.
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(BASE); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
DOM4 = ['MATH', 'READ', 'SCIE', 'CMPS']
PV4 = {d: [f'PV{i}{d}' for i in range(1, 11)] for d in DOM4}
CORTE_L2 = {'MATH': 420.07, 'READ': 407.47, 'SCIE': 409.54}


def cargar():
    p = os.path.join(OUT, 'eer_2025_extra.pkl')
    if os.path.exists(p):
        return pd.read_pickle(p)
    cols = ['CNT', 'MALE', 'ESCS', 'REPEAT', 'W_FSTUWT'] + e.RW + sum(PV4.values(), [])
    d, _ = pyreadstat.read_sav(e.SAV, usecols=cols)
    d = d[d.CNT.isin(e.OCDE) & d.MALE.isin([0, 1])].copy()
    d.loc[d.ESCS >= 95, 'ESCS'] = np.nan; d.loc[d.REPEAT > 1, 'REPEAT'] = np.nan
    for c in e.RW + ['W_FSTUWT', 'ESCS'] + sum(PV4.values(), []):
        d[c] = d[c].astype('float32')
    d.to_pickle(p)
    return d


def sd(y, w):
    m = np.average(y, weights=w); return np.sqrt(np.average((y - m) ** 2, weights=w))


def pais(s):
    w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float)
    ch = s.MALE.values == 1; q = e.cuart(s.ESCS.values.astype(float), w0)
    G = {'c': ch, 'f': ~ch, '1c': (q == 1) & ch, '1f': (q == 1) & ~ch, '4c': (q == 4) & ch, '4f': (q == 4) & ~ch}
    nombres = []
    for d in DOM4:
        nombres += [f'{d}_{k}' for k in ['gap_media', 'gap_p10', 'gap_p90', 'ratio_sd',
                                         'grad_chicas', 'grad_chicos', 'grad_p10_chicas', 'grad_p10_chicos']]
        if d in CORTE_L2:
            nombres += [f'{d}_bajoL2_Q1_chicas', f'{d}_bajoL2_Q1_chicos']

    def f(Y, w):
        out = []
        for i, d in enumerate(DOM4):
            y = Y[:, i]
            m = lambda g: np.average(y[G[g]], weights=w[G[g]])
            qq = lambda g, p: e.wq(y[G[g]], w[G[g]], p)
            out += [m('c') - m('f'), qq('c', .1) - qq('f', .1), qq('c', .9) - qq('f', .9),
                    sd(y[G['c']], w[G['c']]) / sd(y[G['f']], w[G['f']]),
                    m('4f') - m('1f'), m('4c') - m('1c'),
                    qq('4f', .1) - qq('1f', .1), qq('4c', .1) - qq('1c', .1)]
            if d in CORTE_L2:
                lo = CORTE_L2[d]
                out += [100 * np.average(y[G['1f']] < lo, weights=w[G['1f']]),
                        100 * np.average(y[G['1c']] < lo, weights=w[G['1c']])]
        return np.array(out)

    P = [s[[PV4[d][i] for d in DOM4]].values.astype(float) for i in range(10)]
    pts = np.array([f(P[i], w0) for i in range(10)])
    reps = np.array([f(P[0], R[:, j]) for j in range(80)])
    est, ee, _ = e.rubin(pts, reps)
    r = dict(zip(nombres, est)); r.update({k + '_ee': v for k, v in zip(nombres, ee)})
    rep = s.REPEAT.values.astype(float)
    if np.isfinite(rep).sum() > 500:
        for g in ['1c', '1f', '4c', '4f']:
            ok = G[g] & np.isfinite(rep)
            fr = lambda ww: 100 * np.average(rep[ok], weights=ww[ok])
            e0 = fr(w0); reps_r = np.array([fr(R[:, j]) for j in range(80)])
            r[f'repite_{g}'], r[f'repite_{g}_ee'] = e0, np.sqrt(0.05 * np.sum((reps_r - e0) ** 2))
    return r


def main():
    d = cargar(); filas = []
    for c in e.OCDE:
        s = d[d.CNT == c].reset_index(drop=True)
        if s.ESCS.notna().sum() < 1000 or s.PV1CMPS.isna().all():
            print('omitido', c); continue
        r = pais(s); r['CNT'] = c; filas.append(r); print(c, flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_general_desfav.csv'), index=False)
    cols = [c for c in T.columns if c != 'CNT' and not c.endswith('_ee')]
    lin = []
    for c in cols:
        v = T[c].dropna(); se = T[c + '_ee'].loc[v.index]
        m = v.mean(); sem = np.sqrt((se ** 2).sum()) / len(v)
        lin.append({'var': c, 'n': len(v), 'media_ocde': m, 'ee': sem,
                    'ESP': float(T.loc[T.CNT == 'ESP', c].iloc[0]) if 'ESP' in set(T.CNT) else np.nan})
    M = pd.DataFrame(lin)
    # diferencia de gradientes chicas − chicos, por país, con su propio EE aproximado (independencia)
    for d in DOM4:
        for k in ['', '_p10']:
            dif = T[f'{d}_grad{k}_chicas'] - T[f'{d}_grad{k}_chicos']
            M = pd.concat([M, pd.DataFrame([{'var': f'{d}_grad{k}_chicas_menos_chicos', 'n': dif.notna().sum(),
                                            'media_ocde': dif.mean(), 'ee': np.nan,
                                            'ESP': float(dif[T.CNT == 'ESP'].iloc[0])}])])
    M.to_csv(os.path.join(OUT, 'eer_general_desfav_resumen.csv'), index=False)
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 200)
    M['z'] = M.media_ocde / M.ee
    print(M.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
