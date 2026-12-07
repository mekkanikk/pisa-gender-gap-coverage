#!/usr/bin/env python3
"""¿Por qué CMPS no muestra el desplazamiento? PISA 2025, 37 OCDE (17-oct-2026).
Cada alumno hace dos dominios de los cuatro (diseño integrado 2025, fig. 6.1); en los demás su VP
se imputa desde el modelo poblacional, que no lleva la interacción sexo × origen, de modo que la
imputación la diluye. Los cuadernillos que miden cada dominio se identifican por la DT de los VP
dentro del alumno (≈ 23-29 si se midió, ≈ 37-47 si no): MATH 1,2,7,8,11,12; READ 3,4,7,8,9,10;
SCIE 1-6; CMPS 5,6,9,10,11,12. Formas UH (199, 201-208) fuera.
Contraste: d14, pendiente continua y P10 en la muestra completa y solo entre los evaluados en
cada dominio (la asignación de cuadernillo es aleatoria dentro del centro). Además el gradiente
Q4 − Q1 por sexo, para expresar el desplazamiento en proporción del gradiente.
Signo como en 11: > 0 = la desventaja pesa más sobre las chicas. 10 VP + 80 BRR-Fay.
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
DOM4 = ['MATH', 'READ', 'SCIE', 'CMPS']
PV4 = {d: [f'PV{i}{d}' for i in range(1, 11)] for d in DOM4}
FORMAS = {'MATH': {1, 2, 7, 8, 11, 12}, 'READ': {3, 4, 7, 8, 9, 10}, 'SCIE': {1, 2, 3, 4, 5, 6},
          'CMPS': {5, 6, 9, 10, 11, 12}}
MED = ['d14', 'cont', 'p10', 'grad_f', 'grad_c']


def cargar():
    p = os.path.join(OUT, 'eer_2025_bookid.pkl')
    if os.path.exists(p):
        return pd.read_pickle(p)
    cols = ['CNT', 'MALE', 'ESCS', 'BOOKID', 'W_FSTUWT'] + e.RW + sum(PV4.values(), [])
    d, _ = pyreadstat.read_sav(e.SAV, usecols=cols)
    d = d[d.CNT.isin(e.OCDE) & d.MALE.isin([0, 1])].copy()
    d.loc[d.ESCS >= 95, 'ESCS'] = np.nan
    for c in e.RW + ['W_FSTUWT', 'ESCS'] + sum(PV4.values(), []):
        d[c] = d[c].astype('float32')
    d.to_pickle(p)
    return d


def estad(Y, w0, R, ch, z, q):
    """Y: lista de 10 vectores de VP. Devuelve est, ee de MED."""
    ok = ~np.isnan(z)
    X = np.column_stack([np.ones(ok.sum()), ch[ok], z[ok], ch[ok] * z[ok]])
    G = {k: (q == a) & (ch == b) for k, (a, b) in {'1c': (1, 1), '1f': (1, 0), '4c': (4, 1), '4f': (4, 0)}.items()}

    def f(y, w):
        m = lambda k: np.average(y[G[k]], weights=w[G[k]])
        p = lambda k: e.wq(y[G[k]], w[G[k]], .1)
        return np.array([(m('1c') - m('1f')) - (m('4c') - m('4f')), -e.wls(X, y[ok], w[ok])[3],
                         (p('1c') - p('1f')) - (p('4c') - p('4f')), m('4f') - m('1f'), m('4c') - m('1c')])
    pts = np.array([f(Y[i], w0) for i in range(10)])
    reps = np.array([f(Y[0], R[:, j]) for j in range(80)])
    est, ee, _ = e.rubin(pts, reps)
    return est, ee


def main():
    d = cargar(); filas = []
    for c in e.OCDE:
        s = d[d.CNT == c].reset_index(drop=True)
        if s.ESCS.notna().sum() < 1000 or s.PV1CMPS.isna().all():
            continue
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float)
        ch = (s.MALE.values == 1).astype(float); esc = s.ESCS.values.astype(float)
        z = e.zstd(esc, w0); q = e.cuart(esc, w0)   # cuartiles y z nacionales, sobre todos
        r = {'CNT': c}
        for dom in DOM4:
            Y = [s[PV4[dom][i]].values.astype(float) for i in range(10)]
            for mu, sel in [('todos', np.ones(len(s), bool)), ('evaluados', s.BOOKID.isin(FORMAS[dom]).values)]:
                est, ee = estad([y[sel] for y in Y], w0[sel], R[sel], ch[sel], z[sel], q[sel])
                for k, a, b in zip(MED, est, ee):
                    r[f'{dom}_{mu}_{k}'], r[f'{dom}_{mu}_{k}_ee'] = a, b
            r[f'{dom}_pct_evaluados'] = 100 * s.BOOKID.isin(FORMAS[dom]).mean()
        filas.append(r); print(c, flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_cmps_evaluados_paises.csv'), index=False)
    lin = []
    for dom in DOM4:
        for mu in ['todos', 'evaluados']:
            for k in MED:
                col = f'{dom}_{mu}_{k}'; v = T[[col, col + '_ee']].dropna()
                m = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
                lin.append({'dom': dom, 'muestra': mu, 'medida': k, 'n': len(v), 'media': m, 'ee': se, 'z': m / se})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_cmps_evaluados_resumen.csv'), index=False)
    pd.set_option('display.width', 200)
    print(M.pivot_table(index=['dom', 'medida'], columns='muestra', values=['media', 'z']).round(2).to_string())
    print(T[[f'{d}_pct_evaluados' for d in DOM4]].mean().round(1).to_string())


if __name__ == '__main__':
    main()
