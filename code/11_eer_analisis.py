#!/usr/bin/env python3
"""Análisis para EER (17-oct-2026): ¿la desventaja daña más a los chicos? PISA 2025, 37 OCDE.

Convención de signo en todo el script: «desplazamiento» > 0 significa que la brecha
chico − chica es más favorable a los chicos en los hogares desfavorecidos (lo contrario
de Autor et al., 2019). Para las pendientes continuas se informa −β(chico × origen_z):
puntos por desviación típica de desventaja.

1. Pendiente continua: y ~ chico + z + chico·z (z = origen estandarizado en el país).
   Cuantiles: desplazamiento Q1−Q4 de la brecha en P10, P50 y P90 de cada sexo.
2. Efectos fijos de centro (CNTSCHID), transformación intra-centro con cada peso.
3. Otras medidas de origen: PAREDINT (años de educación de los padres), HISEI, HOMEPOS;
   y diferencia media por sexo de cada medida (si el origen es exógeno al sexo, ≈ 0).
4. Selección: falta de ESCS por sexo; cota para España añadiendo una masa no cubierta
   de chicos del Q1 con la puntuación del P10 de los chicos del Q1.
5. Inferencia: Holm y Benjamini-Hochberg sobre 37 × 3; prueba conjunta de las tres
   materias por país (Wald con covarianza BRR + imputación); media OCDE y Q de Cochran.
Método PISA: 10 VP (Rubin, 1,1·B) y 80 réplicas BRR-Fay (factor 0,05) sobre el VP1.
"""
import os, numpy as np, pandas as pd, pyreadstat, warnings
from scipy import stats
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(BASE)
SAV = os.path.join(RAIZ, 'PISA2025', 'CY09_MS_STU_PUF.sav')
OUT = os.path.join(BASE, 'salidas')
OCDE = ('AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA '
        'JPN KOR LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA').split()
DOM = ['MATH', 'READ', 'SCIE']
RW = [f'W_FSTURWT{i}' for i in range(1, 81)]
PV = {d: [f'PV{i}{d}' for i in range(1, 11)] for d in DOM}
ORIG = ['ESCS', 'PAREDINT', 'HISEI', 'HOMEPOS']


def cargar():
    p = os.path.join(OUT, 'eer_2025.pkl')
    if os.path.exists(p):
        return pd.read_pickle(p)
    cols = ['CNT', 'CNTSCHID', 'MALE', 'W_FSTUWT'] + ORIG + RW + sum(PV.values(), [])
    d, _ = pyreadstat.read_sav(SAV, usecols=cols)
    d = d[d.CNT.isin(OCDE) & d.MALE.isin([0, 1])].copy()
    for c in ORIG:
        d.loc[d[c] >= 95, c] = np.nan
    for c in RW + ['W_FSTUWT'] + sum(PV.values(), []) + ORIG:
        d[c] = d[c].astype('float32')
    d.to_pickle(p)
    return d


def zstd(v, w):
    ok = ~np.isnan(v)
    if ok.sum() < 500:
        return np.full(len(v), np.nan)
    m = np.average(v[ok], weights=w[ok])
    s = np.sqrt(np.average((v[ok] - m) ** 2, weights=w[ok]))
    return (v - m) / s


def cuart(v, w):
    q = np.full(len(v), np.nan); ok = ~np.isnan(v)
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]
    r = np.empty(ok.sum()); r[o] = np.minimum(np.ceil(cw * 4), 4); q[ok] = r
    return q


def wq(x, w, p):
    o = np.argsort(x); cw = np.cumsum(w[o]); cw /= cw[-1]
    return np.interp(p, cw, x[o])


def wls(X, y, w):
    sw = np.sqrt(w)
    return np.linalg.lstsq(X * sw[:, None], y * sw, rcond=None)[0]


def demean(M, g, w):
    """Resta la media ponderada de cada centro a cada columna de M."""
    sw = np.bincount(g, weights=w)
    out = np.empty_like(M)
    for j in range(M.shape[1]):
        out[:, j] = M[:, j] - (np.bincount(g, weights=w * M[:, j]) / sw)[g]
    return out


def rubin(pts, reps):
    """pts: (10, k); reps: (80, k) sobre el VP1. Devuelve estimación, EE y covarianza.
    Las medidas sin datos en un país quedan en NaN en la estimación."""
    est = pts.mean(0)
    pts = np.nan_to_num(pts); reps = np.nan_to_num(reps); dv = reps - pts[0]; Vs = 0.05 * dv.T @ dv
    B = np.cov(pts.T, ddof=1) if pts.shape[1] > 1 else np.atleast_2d(pts.var(ddof=1))
    V = Vs + 1.1 * B
    return est, np.sqrt(np.diag(V)), V


def estad_pais(s):
    """Para un país: vector de estadísticos por dominio, calculado para cada VP y réplica."""
    w0 = s.W_FSTUWT.values.astype(float); R = s[RW].values.astype(float)
    ch = (s.MALE.values == 1).astype(float)
    sch = pd.factorize(s.CNTSCHID)[0]  # ISL y LUX 2025: sin CNTSCHID (efectos fijos corregidos a NaN en eer_paises.csv)
    z = {c: zstd(s[c].values.astype(float), w0) for c in ORIG}
    q = cuart(s.ESCS.values.astype(float), w0)
    okE = ~np.isnan(z['ESCS'])
    nombres = []
    for dom in DOM:
        nombres += [f'{dom}_{k}' for k in ['d14', 'cont', 'fe', 'p10', 'p50', 'p90',
                                            'cont_PAREDINT', 'cont_HISEI', 'cont_HOMEPOS']]

    def f(Y, w):
        out = []
        for di in range(3):
            y = Y[:, di]
            g1c, g1f = (q == 1) & (ch == 1), (q == 1) & (ch == 0)
            g4c, g4f = (q == 4) & (ch == 1), (q == 4) & (ch == 0)
            m = lambda g: np.average(y[g], weights=w[g])
            out.append((m(g1c) - m(g1f)) - (m(g4c) - m(g4f)))
            X = np.column_stack([np.ones(okE.sum()), ch[okE], z['ESCS'][okE], ch[okE] * z['ESCS'][okE]])
            out.append(-wls(X, y[okE], w[okE])[3])
            Xd = demean(np.column_stack([y[okE], X[:, 1:]]), pd.factorize(sch[okE])[0], w[okE])
            out.append(-wls(Xd[:, 1:], Xd[:, 0], w[okE])[2])
            for p in (0.1, 0.5, 0.9):
                gq = lambda g: wq(y[g], w[g], p)
                out.append((gq(g1c) - gq(g1f)) - (gq(g4c) - gq(g4f)))
            for c in ['PAREDINT', 'HISEI', 'HOMEPOS']:
                ok = ~np.isnan(z[c])
                if ok.sum() < 500:
                    out.append(np.nan); continue
                X = np.column_stack([np.ones(ok.sum()), ch[ok], z[c][ok], ch[ok] * z[c][ok]])
                out.append(-wls(X, y[ok], w[ok])[3])
        return np.array(out)

    P = [s[[PV[d][i] for d in DOM]].values.astype(float) for i in range(10)]
    pts = np.array([f(P[i], w0) for i in range(10)])
    reps = np.array([f(P[0], R[:, j]) for j in range(80)])
    est, ee, V = rubin(pts, reps)
    return nombres, est, ee, V


def origen_por_sexo(s):
    """Diferencia chica − chico en cada medida de origen, en DT del país, y % sin ESCS."""
    w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1; r = {}
    for c in ORIG:
        v = zstd(s[c].values.astype(float), w); ok = ~np.isnan(v)
        if ok.sum() < 500:
            r[f'{c}_chica_menos_chico'] = r[f'{c}_ee'] = np.nan; continue
        dif = lambda ww: np.average(v[ok & ~ch], weights=ww[ok & ~ch]) - np.average(v[ok & ch], weights=ww[ok & ch])
        e = dif(w); reps = np.array([dif(s[RW[j]].values.astype(float)) for j in range(80)])
        r[f'{c}_chica_menos_chico'] = e; r[f'{c}_ee'] = np.sqrt(0.05 * np.sum((reps - e) ** 2))
    miss = s.ESCS.isna().values
    r['sinESCS_chicos'] = 100 * np.average(miss[ch], weights=w[ch])
    r['sinESCS_chicas'] = 100 * np.average(miss[~ch], weights=w[~ch])
    return r


def cota_espana(s, u):
    """Añade una masa u (fracción de la población) de chicos del Q1 no cubiertos, con la
    puntuación del P10 de los chicos del Q1 en cada VP, y recalcula d14 (solo VP, sin BRR)."""
    w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
    q = cuart(s.ESCS.values.astype(float), w); res = {}
    for dom in DOM:
        vals = []
        for pv in PV[dom]:
            y = s[pv].values.astype(float)
            g1c, g1f, g4c, g4f = (q == 1) & ch, (q == 1) & ~ch, (q == 4) & ch, (q == 4) & ~ch
            masa = u * w.sum(); p10 = wq(y[g1c], w[g1c], 0.10)
            m1c = (np.sum(w[g1c] * y[g1c]) + masa * p10) / (w[g1c].sum() + masa)
            m = lambda g: np.average(y[g], weights=w[g])
            vals.append((m1c - m(g1f)) - (m(g4c) - m(g4f)))
        res[dom] = np.mean(vals)
    return res


def main():
    d = cargar(); filas, covs, orig = [], {}, []
    for c in OCDE:
        s = d[d.CNT == c].reset_index(drop=True)
        if s.ESCS.notna().sum() < 1000:
            print('sin datos', c); continue
        nom, est, ee, V = estad_pais(s)
        r = {'CNT': c, 'n': len(s)}
        for k, e, se in zip(nom, est, ee):
            r[k], r[k + '_ee'] = e, se
        filas.append(r)
        idx = [nom.index(f'{dm}_d14') for dm in DOM]
        covs[c] = (est[idx], V[np.ix_(idx, idx)])
        o = origen_por_sexo(s); o['CNT'] = c; orig.append(o)
        print(c, ' '.join(f"{dm}:{r[dm+'_d14']:.1f}/{r[dm+'_cont']:.1f}/{r[dm+'_fe']:.1f}" for dm in DOM), flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_paises.csv'), index=False)
    O = pd.DataFrame(orig); O.to_csv(os.path.join(OUT, 'eer_origen_sexo.csv'), index=False)

    # 5. Inferencia
    lin = []
    for k in ['d14', 'cont', 'fe', 'p10', 'p50', 'p90', 'cont_PAREDINT', 'cont_HISEI', 'cont_HOMEPOS']:
        for dm in DOM:
            okc = T[f'{dm}_{k}'].notna().values
            e, se = T[f'{dm}_{k}'].values[okc], T[f'{dm}_{k}_ee'].values[okc]
            n = len(e); m = e.mean(); sem = np.sqrt(np.sum(se ** 2)) / n
            wi = 1 / se ** 2; mf = np.sum(wi * e) / wi.sum(); Q = np.sum(wi * (e - mf) ** 2)
            I2 = max(0, (Q - (n - 1)) / Q) * 100
            esp = T.loc[T.CNT == 'ESP']
            lin.append({'medida': k, 'dom': dm, 'media_ocde': m, 'ee': sem, 'z': m / sem,
                        'positivos': int((e > 0).sum()), 'sig_pos': int((e / se > 1.96).sum()),
                        'sig_neg': int((e / se < -1.96).sum()), 'Q': Q, 'p_Q': 1 - stats.chi2.cdf(Q, n - 1),
                        'I2': I2, 'ESP': float(esp[f'{dm}_{k}'].iloc[0]), 'ESP_ee': float(esp[f'{dm}_{k}_ee'].iloc[0]),
                        'rango_ESP': int((e > float(esp[f'{dm}_{k}'].iloc[0])).sum()) + 1})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_resumen.csv'), index=False)

    # Holm y BH sobre las 111 pruebas del desplazamiento por cuartiles
    pr = []
    for _, r in T.iterrows():
        for dm in DOM:
            zz = r[f'{dm}_d14'] / r[f'{dm}_d14_ee']
            pr.append((r.CNT, dm, zz, 2 * (1 - stats.norm.cdf(abs(zz)))))
    P = pd.DataFrame(pr, columns=['CNT', 'dom', 'z', 'p']).sort_values('p').reset_index(drop=True)
    m = len(P)
    P['holm'] = np.maximum.accumulate(np.minimum(1, (m - P.index) * P.p))
    bh = (P.p * m / (P.index + 1)).values; P['bh'] = np.minimum.accumulate(bh[::-1])[::-1].clip(max=1)
    P.to_csv(os.path.join(OUT, 'eer_multiples.csv'), index=False)

    # Prueba conjunta de las tres materias por país
    J = []
    for c, (e, V) in covs.items():
        W = float(e @ np.linalg.solve(V, e)); J.append({'CNT': c, 'wald': W, 'p': 1 - stats.chi2.cdf(W, 3),
                                                       'media3': e.mean()})
    J = pd.DataFrame(J).sort_values('p'); m = len(J)
    J['holm'] = np.maximum.accumulate(np.minimum(1, (m - np.arange(m)) * J.p.values))
    J.to_csv(os.path.join(OUT, 'eer_conjunta.csv'), index=False)

    # 4. Cota de selección para España
    s = d[d.CNT == 'ESP'].reset_index(drop=True)
    C = pd.DataFrame([{'u': u, **cota_espana(s, u)} for u in (0, 0.04, 0.08, 0.12)])
    C.to_csv(os.path.join(OUT, 'eer_cota_espana.csv'), index=False)

    pd.set_option('display.width', 200); pd.set_option('display.max_columns', 30)
    print('\n== Resumen OCDE (desplazamiento > 0: la desventaja pesa más sobre las chicas)')
    print(M.round(2).to_string(index=False))
    print('\n== Múltiples (d14), las 10 primeras'); print(P.head(10).round(4).to_string(index=False))
    print('\n== Conjunta tres materias, las 8 primeras'); print(J.head(8).round(4).to_string(index=False))
    print('\n== Origen por sexo (chica − chico, DT), España y media')
    print(O[O.CNT == 'ESP'].round(3).to_string(index=False))
    print(O.drop(columns='CNT').mean().round(3).to_string())
    print('\n== Cota de selección, España (d14)'); print(C.round(2).to_string(index=False))


if __name__ == '__main__':
    main()
