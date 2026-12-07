#!/usr/bin/env python3
"""Diferencias entre chicos y chicas en PISA 2025 (y 2022 para la variación).

Por país y dominio (MATH, READ, SCIE): media por sexo, brecha (chicos − chicas),
% bajo el nivel 2, % en niveles 5-6, desviación típica por sexo y cociente de
varianzas. Método PISA: 10 valores plausibles (Rubin, 1,1·B) y 80 pesos
BRR-Fay (k = 0,5) sobre el primer VP.
Sexo: en 2025, catorce sistemas (ESP, AUS, CAN, DEU, NLD…) ofrecieron una tercera
opción y la OCDE dejó ST004D01T vacío; MALE (1 chico, 0 chica u otra) existe en
todos y coincide con ST004D01T donde ambas están. Se usa MALE en 2025 y
ST004D01T en 2022. En esos catorce, «chicas» incluye «otra».
Cortes fijos de nivel (OCDE): MATH 420,07 / 606,99; READ 407,47 / 625,61;
SCIE 409,54 / 633,33.
"""
import os, numpy as np, pandas as pd, pyreadstat, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(BASE)
F = {'2025': os.path.join(RAIZ, 'PISA2025', 'CY09_MS_STU_PUF.sav'),
     '2022': os.path.join(RAIZ, 'PISA2022', 'CY08MSP_STU_QQQ.SAV')}
DOM = ['MATH', 'READ', 'SCIE']
CORTE = {'MATH': (420.07, 606.99), 'READ': (407.47, 625.61), 'SCIE': (409.54, 633.33)}
RW = [f'W_FSTURWT{i}' for i in range(1, 81)]
PV = {d: [f'PV{i}{d}' for i in range(1, 11)] for d in DOM}
COLS = ['CNT', 'REGION', 'W_FSTUWT', 'ST004D01T', 'MALE', 'ST255Q01JA', 'ESCS'] + RW + sum(PV.values(), [])


def cargar(ola):
    p = os.path.join(BASE, 'salidas', f'sexo_{ola}.pkl')
    if os.path.exists(p):
        d = pd.read_pickle(p)
        if 'CHICO' not in d:
            d['CHICO'] = d.ST004D01T.map({1: 0, 2: 1})
        return d
    d, _ = pyreadstat.read_sav(F[ola], usecols=[c for c in COLS if ola == '2025' or c != 'MALE'])
    d['CHICO'] = d.MALE if ola == '2025' else d.ST004D01T.map({1: 0, 2: 1})
    d = d[d.CHICO.isin([0, 1])]
    d.loc[d.ST255Q01JA > 7, 'ST255Q01JA'] = np.nan
    d.loc[d.ESCS >= 95, 'ESCS'] = np.nan
    for c in RW + ['W_FSTUWT']:
        d[c] = d[c].astype('float32')
    d.to_pickle(p)
    return d


def est(s, f, g):
    """Estadístico f(valores, pesos) por grupo g con VP + BRR. f devuelve escalar."""
    P = s[PV_D].values; w = s.W_FSTUWT.values; R = s[RW].values
    pts = np.array([f(P[:, i], w, g) for i in range(10)])
    reps = np.array([f(P[:, 0], R[:, j], g) for j in range(80)])
    return pts.mean(), np.sqrt(0.05 * np.sum((reps - pts[0]) ** 2) + 1.1 * pts.var(ddof=1))


def media(x, w, g): return np.average(x[g], weights=w[g])
def sd(x, w, g):
    m = np.average(x[g], weights=w[g]); return np.sqrt(np.average((x[g] - m) ** 2, weights=w[g]))
def pct(cond):
    return lambda x, w, g: 100 * np.average(cond(x[g]), weights=w[g])


def brechas(s, dom):
    global PV_D; PV_D = PV[dom]
    ch, cs = (s.CHICO.values == 1), (s.CHICO.values == 0)
    lo, hi = CORTE[dom]
    r = {}
    stats = {'m': media, 'sd': sd, 'low': pct(lambda x: x < lo), 'top': pct(lambda x: x >= hi)}
    for k, f in stats.items():
        # brecha chico − chica, con su EE (por diferencia dentro de cada VP y réplica)
        dif = lambda x, w, g, f=f: f(x, w, ch) - f(x, w, cs)
        r[f'{k}_chico'], r[f'{k}_chico_ee'] = est(s, f, ch)
        r[f'{k}_chica'], r[f'{k}_chica_ee'] = est(s, f, cs)
        r[f'{k}_dif'], r[f'{k}_dif_ee'] = est(s, dif, None)
    r['pct_chicas'] = 100 * np.average(cs, weights=s.W_FSTUWT)
    r['n'] = len(s)
    return r


def main():
    for ola in ('2025', '2022'):
        d = cargar(ola); filas = []
        for c, s in d.groupby('CNT'):
            if len(s) < 1000: continue
            for dom in DOM:
                filas.append({'CNT': c, 'ola': ola, 'dom': dom, **brechas(s, dom)})
            print(ola, c, flush=True)
        pd.DataFrame(filas).to_csv(os.path.join(BASE, 'salidas', f'brecha_sexo_{ola}.csv'), index=False)


if __name__ == '__main__':
    main()
