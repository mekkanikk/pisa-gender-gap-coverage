#!/usr/bin/env python3
"""Cota de selección para todos los países OCDE, PISA 2025 (17-oct-2026). Generaliza
cota_espana de 11. La población no cubierta U = 1 − CI3 (Tabla I.A2.1) se añade al Q1 nacional
de ESCS con la puntuación del P10 de su sexo en el Q1 (en cada VP), y se recalcula d14.
 (a) Umbral: masa u* de chicos del Q1 en su P10 que anula d14 (peor caso: todo lo no cubierto,
     chicos pobres y flojos); se compara con U.
 (b) Escenarios con la U real de cada país: una fracción b de lo no cubierto son chicos y una
     fracción a está en el Q1 (el resto cae en Q2-Q4 y, por construcción, no se toca).
     realista b=2/3, a=0,4 (el de España en 11); adverso b=3/4, a=0,6; extremo b=1, a=1.
EE: el de d14 original (aproximación: el ajuste es determinista dado el VP).
Signo como en 11: > 0 = la desventaja pesa más sobre las chicas.
"""
import os, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s12 = mod('s12', '12_seleccion_paises.py')
ESC = {'realista': (2 / 3, 0.4), 'adverso': (0.75, 0.6), 'extremo': (1.0, 1.0)}


def d14_aj(s, uc, uf):
    """d14 medio sobre los 10 VP con masas uc (chicos) y uf (chicas) añadidas al Q1."""
    w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
    q = e.cuart(s.ESCS.values.astype(float), w); W = w.sum(); res = {}
    g = {'1c': (q == 1) & ch, '1f': (q == 1) & ~ch, '4c': (q == 4) & ch, '4f': (q == 4) & ~ch}
    for dom in e.DOM:
        v = []
        for pv in e.PV[dom]:
            y = s[pv].values.astype(float)
            m = lambda k: np.average(y[g[k]], weights=w[g[k]])
            def m1(k, u):
                p10 = e.wq(y[g[k]], w[g[k]], .1)
                return (np.sum(w[g[k]] * y[g[k]]) + u * W * p10) / (w[g[k]].sum() + u * W)
            v.append((m1('1c', uc) - m1('1f', uf)) - (m('4c') - m('4f')))
        res[dom] = np.mean(v)
    return res


def umbral(s, dom):
    if d14_aj(s, 0, 0)[dom] <= 0:
        return 0.0
    lo, hi = 0.0, 0.5
    for _ in range(30):
        mid = (lo + hi) / 2
        lo, hi = (mid, hi) if d14_aj(s, mid, 0)[dom] > 0 else (lo, mid)
    return (lo + hi) / 2


def main():
    d = e.cargar(); C = s12.ci3().set_index('CNT')
    T = pd.read_csv(os.path.join(OUT, 'eer_paises.csv')).set_index('CNT'); filas = []
    for c in T.index:
        if c not in C.index:
            print('sin CI3', c); continue
        s = d[d.CNT == c].reset_index(drop=True); s = s[s.ESCS.notna()].reset_index(drop=True)
        U = 1 - C.loc[c, 'CI3']; r = {'CNT': c, 'U': U}
        base = d14_aj(s, 0, 0)
        for dom in e.DOM:
            r[f'{dom}_d14'] = base[dom]; r[f'{dom}_ee'] = T.loc[c, f'{dom}_d14_ee']
            r[f'{dom}_umbral'] = umbral(s, dom)
        for nm, (b, a) in ESC.items():
            aj = d14_aj(s, U * b * a, U * (1 - b) * a)
            for dom in e.DOM:
                r[f'{dom}_{nm}'] = aj[dom]
        filas.append(r); print(c, round(U, 3), {k: round(v, 3) for k, v in r.items() if 'umbral' in k}, flush=True)
    R = pd.DataFrame(filas); R.to_csv(os.path.join(OUT, 'eer_cota_todos_paises.csv'), index=False)
    lin = []
    for dom in e.DOM:
        se = np.sqrt((R[f'{dom}_ee'] ** 2).sum()) / len(R)
        for k in ['d14'] + list(ESC):
            m = R[f'{dom}_{k}'].mean(); lin.append({'dom': dom, 'escenario': k, 'media': m, 'z_aprox': m / se,
                                                   'positivos': int((R[f'{dom}_{k}'] > 0).sum())})
        lin.append({'dom': dom, 'escenario': 'paises_umbral_menor_que_U',
                    'media': int((R[f'{dom}_umbral'] < R.U).sum()), 'z_aprox': np.nan, 'positivos': len(R)})
        lin.append({'dom': dom, 'escenario': 'umbral_mediano_pct', 'media': 100 * R[f'{dom}_umbral'].median(),
                    'z_aprox': np.nan, 'positivos': np.nan})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_cota_todos_resumen.csv'), index=False)
    print(M.round(2).to_string(index=False))
    print('U mediana %', round(100 * R.U.median(), 1), 'rango', round(100 * R.U.min(), 1), round(100 * R.U.max(), 1))
    print(R.loc[R.CNT == 'ESP', [c for c in R.columns if 'realista' in c or c == 'U']].round(3).to_string(index=False))


if __name__ == '__main__':
    main()
