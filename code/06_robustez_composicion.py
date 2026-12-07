#!/usr/bin/env python3
"""¿Explica la composición el desplazamiento Q1−Q4 de la brecha chico − chica? PISA 2025.
Para España y, como referencia, la media de los otros países OCDE.
Variantes: A todos · B nativos (IMMIG=1) · C nunca repitió (REPEAT=0) · D curso modal (GRADE=0)
· E B∩C∩D · F regresión ponderada dentro de cada cuartil: puntuación ~ chico + inmigración
(2 dummies) + repetición + curso (dummies) + ESCS. Cuartiles de ESCS fijados sobre la muestra
completa (no se recalculan al restringir). VP + BRR-Fay como en 01.
⚠️ Repetición y curso son resultados escolares (posteriores al origen): controlar por ellos
puede absorber parte del propio efecto. Se presentan como acotación, no como ajuste causal."""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__))
sp1 = importlib.util.spec_from_file_location('b', os.path.join(BASE, '01_brecha_sexo.py'))
b = importlib.util.module_from_spec(sp1); sp1.loader.exec_module(b)
OCDE = ('AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA '
        'JPN KOR LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA').split()
p = os.path.join(BASE, 'salidas', 'composicion_2025.pkl')
if not os.path.exists(p):
    cols = [c for c in b.COLS if c != 'ST004D01T'] + ['IMMIG', 'REPEAT', 'GRADE']
    d, _ = pyreadstat.read_sav(b.F['2025'], usecols=cols)
    d = d[d.CNT.isin(OCDE) & d.MALE.isin([0, 1])].copy()
    d['CHICO'] = d.MALE
    d.loc[d.ESCS >= 95, 'ESCS'] = np.nan
    d.loc[d.IMMIG > 3, 'IMMIG'] = np.nan; d.loc[d.REPEAT > 1, 'REPEAT'] = np.nan; d.loc[d.GRADE > 10, 'GRADE'] = np.nan
    d.to_pickle(p)
d = pd.read_pickle(p)


def cuart(v, w):
    q = np.full(len(v), np.nan); ok = ~np.isnan(v)
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]
    r = np.empty(ok.sum()); r[o] = np.minimum(np.ceil(cw * 4), 4); q[ok] = r
    return q


def gapf(ch, g):
    return lambda v, w, _: b.media(v, w, g & ch) - b.media(v, w, g & ~ch)


def coef_chico(X, y, w):
    sw = np.sqrt(w); beta = np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]
    return beta[1]


def diseño(s, g):
    t = s[g]
    cols = [np.ones(len(t)), (t.CHICO.values == 1).astype(float),
            (t.IMMIG == 2).astype(float).values, (t.IMMIG == 3).astype(float).values,
            t.REPEAT.values.astype(float), t.ESCS.values.astype(float)]
    for gr in sorted(t.GRADE.dropna().unique()):
        if gr != 0: cols.append((t.GRADE == gr).astype(float).values)
    return np.column_stack(cols)


def d14_reg(s, dom):
    ok = s[['IMMIG', 'REPEAT', 'GRADE', 'ESCS']].notna().all(1).values
    q = s._q.values; P = s[b.PV[dom]].values; w = s.W_FSTUWT.values; R = s[b.RW].values
    g1, g4 = ok & (q == 1), ok & (q == 4); X1, X4 = diseño(s, g1), diseño(s, g4)
    f = lambda y, ww: coef_chico(X1, y[g1], ww[g1]) - coef_chico(X4, y[g4], ww[g4])
    pts = np.array([f(P[:, i], w) for i in range(10)])
    reps = np.array([f(P[:, 0], R[:, j]) for j in range(80)])
    return pts.mean(), np.sqrt(0.05 * np.sum((reps - pts[0]) ** 2) + 1.1 * pts.var(ddof=1))


filas = []
for c in OCDE:
    s = d[d.CNT == c].reset_index(drop=True)
    if s.ESCS.notna().sum() < 1000: continue
    s['_q'] = cuart(s.ESCS.values.astype(float), s.W_FSTUWT.values)
    ch = s.CHICO.values == 1; q = s._q.values
    variantes = {'A todos': np.ones(len(s), bool), 'B nativos': (s.IMMIG == 1).values,
                 'C no repetidores': (s.REPEAT == 0).values, 'D curso modal': (s.GRADE == 0).values}
    variantes['E B∩C∩D'] = variantes['B nativos'] & variantes['C no repetidores'] & variantes['D curso modal']
    for dom in b.DOM:
        b.PV_D = b.PV[dom]
        for k, m in variantes.items():
            if (m & (q == 1)).sum() < 200: continue
            f1, f4 = gapf(ch, m & (q == 1)), gapf(ch, m & (q == 4))
            v, e = b.est(s, lambda v, w, _: f1(v, w, _) - f4(v, w, _), None)
            filas.append({'CNT': c, 'dom': dom, 'var': k, 'd14': v, 'ee': e})
        try:
            v, e = d14_reg(s, dom); filas.append({'CNT': c, 'dom': dom, 'var': 'F regresión', 'd14': v, 'ee': e})
        except Exception as ex:
            print(c, dom, 'reg', ex)
    # descriptivos de composición dentro de Q1, por sexo
    for sx in (0, 1):
        g = (q == 1) & (s.CHICO.values == sx); w = s.W_FSTUWT.values[g]; t = s[g]
        filas.append({'CNT': c, 'dom': 'DESC', 'var': f'Q1 {"chico" if sx else "chica"}',
                      'inmig': 100 * np.average(t.IMMIG.fillna(1) > 1, weights=w),
                      'repite': 100 * np.average(t.REPEAT.fillna(0) == 1, weights=w),
                      'escs': np.average(t.ESCS, weights=w)})
    print(c, flush=True)
pd.DataFrame(filas).to_csv(os.path.join(BASE, 'salidas', 'robustez_composicion.csv'), index=False)
print('ok')
