#!/usr/bin/env python3
"""Respuesta a la sexta revisión externa (versión de envío v6, 20-oct-2026).
 (A) Incertidumbre de s: error por país con la DT de la diferencia Eurostat − ONU (0,25 pp en 2025), independiente
     entre países; EE añadido a la media de b y a la brecha corregida de 2025 y a su cambio 2015-2025.
 (B) Valores críticos exactos de Imbens-Manski en las Tablas 4 y 5 (c resuelve Φ(c + Δ/σ_max) − Φ(−c) = 0,95);
     fila «misma cola recortada» para media, P10 y P90; países que recortan chicos en las dos olas.
 (C) Cuña de imputación en el P10 frente a la distancia media − P10 entre evaluados, por país y ola.
 (D) Tabla 7 con el peso de los no cubiertos escalado por sexo con los evaluados con ESCS válido
     (u_g,k = a_g,k · U_g · W_g,ev,ESCS / W_g) frente a la fórmula del v6.
 (E) a_c implícito con los alumnos sin ESCS de ambos sexos en el Q1.
Uso: 33_revision_v6.py <letras>
"""
import os, sys, numpy as np, pandas as pd, importlib.util, warnings
from scipy.optimize import brentq
from scipy.stats import norm
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
OLAS = ['2015', '2018', '2022', '2025']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)


def parte_a():
    S = pd.read_csv(os.path.join(OUT, 'eer_v4_eurostat_s.csv')); sig = ((S.s_eu - S.s_onu)[S.ola == 2025]).std()
    print('σ_s (DT de Eurostat − ONU, 2025):', round(sig * 100, 3), 'pp')
    P = s21.poblacion(); filas = []
    for ola in ['2015', '2025']:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c]
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
            Y = [s[f'PV{i}MATH'].values.astype(float) for i in range(1, 11)]
            f = lambda x: np.mean([s21.corr(y, w, ch, N, x) for y in Y], 0)       # obs, p25, p10, p10s, b, cuota
            a, b = f(sh + sig), f(sh - sig); der = (a - b) / 2                    # efecto de un error de σ en s
            r = {'ola': ola, 'CNT': c, 'U': 1 - w.sum() / N}
            for k, v in zip(['obs', 'p25', 'p10', 'p10s', 'b'], der[:5]): r['d_' + k] = v
            filas.append(r)
    A = pd.DataFrame(filas); A.to_csv(os.path.join(OUT, 'eer_v6_incert_s.csv'), index=False)
    for ola in ['2015', '2025']:
        x = A[A.ola == ola]; xb = x[x.U >= .03]
        print(ola, 'EE añadido a la media de b:', round(np.sqrt((xb.d_b ** 2).sum()) / len(xb) * 100, 2), 'pp',
              '| a la brecha corregida (P25, P10, P10 sexo):', [round(np.sqrt((x['d_' + k] ** 2).sum()) / len(x), 2) for k in ['p25', 'p10', 'p10s']])
    panel = set(A[A.ola == '2015'].CNT) & set(A[A.ola == '2025'].CNT); x = A[A.CNT.isin(panel)]
    for k in ['p25', 'p10', 'p10s']:
        v = x.pivot(index='CNT', columns='ola', values='d_' + k)
        ind = np.sqrt((v['2015'] ** 2 + v['2025'] ** 2).sum()) / len(v); cor = np.sqrt(((v['2025'] - v['2015']) ** 2).sum()) / len(v)
        print('cambio 2015-2025', k, ': EE añadido con errores independientes entre olas', round(ind, 2), '| con el mismo error en las dos olas', round(cor, 2))


def c_im(delta, smax):
    r = max(delta, 0) / smax
    return brentq(lambda c: norm.cdf(c + r) - norm.cdf(-c) - 0.95, 1.0, 2.5)


def parte_b():
    F = pd.read_csv(os.path.join(OUT, 'eer_v5_lee_tendencia_ic.csv')); out = []
    for _, r in F.iterrows():
        c = c_im(r.hi - r.lo, max(r.se_lo, r.se_hi))
        out.append(dict(r, c=c, ic_lo_ex=r.lo - c * r.se_lo, ic_hi_ex=r.hi + c * r.se_hi))
    # misma cola recortada (2015 y 2022 → 2025), desde eer_v4_lee_tendencia.csv
    G = pd.read_csv(os.path.join(OUT, 'eer_v4_lee_tendencia.csv'))
    for _, g in G[G.grupo == 'todos'].iterrows():
        a, b = g.misma_cola_a, g.misma_cola_b; sa, sb = abs(a / g.misma_cola_za), abs(b / g.misma_cola_zb)
        lo, hi, slo, shi = (a, b, sa, sb) if a <= b else (b, a, sb, sa); c = c_im(hi - lo, max(slo, shi))
        out.append({'medida': g.medida, 'base': str(g.base), 'sel': 'misma_cola', 'n': g.n, 'lo': lo, 'hi': hi, 'se_lo': slo, 'se_hi': shi,
                    'z_lo': lo / slo, 'ic_lo': lo - 1.645 * slo, 'ic_hi': hi + 1.645 * shi, 'c': c, 'ic_lo_ex': lo - c * slo, 'ic_hi_ex': hi + c * shi})
    O = pd.DataFrame(out); O.to_csv(os.path.join(OUT, 'eer_v6_lee_tendencia_ic_exacto.csv'), index=False)
    print(O[['medida', 'base', 'sel', 'n', 'lo', 'hi', 'se_lo', 'se_hi', 'c', 'ic_lo', 'ic_hi', 'ic_lo_ex', 'ic_hi_ex']].round(2).to_string(index=False))
    # Tabla 4: c exacto
    M = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_resumen.csv'))
    m = M[(M.ola.astype(str) == '2025') & (M.grupo == 'todos') & M.medida.isna()]
    for _, r in m.iterrows():
        c = c_im(r.lee_hi - r.lee_lo, max(r.lee_lo_ee, r.lee_hi_ee))
        print('Tabla 4', r.dom, 'c =', round(c, 3), 'IC', round(r.lee_lo - c * r.lee_lo_ee, 1), round(r.lee_hi + c * r.lee_hi_ee, 1))
    # países que recortan chicos en las dos olas
    A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str); A = A[A.dom == 'MATH']
    t = A.pivot(index='CNT', columns='ola', values='t_lee')
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in OLAS]); t = t.loc[sorted(panel)]
    for base in ['2015', '2022']:
        igual = np.sign(t[base]) == np.sign(t['2025'])
        print(base, '→ 2025: sin cambio', int(igual.sum()), '| chicas recortadas en las dos', int((igual & (t['2025'] > 0)).sum()),
              '| chicos recortados en las dos', int((igual & (t['2025'] < 0)).sum()), list(t[igual & (t['2025'] < 0)].index))


def parte_c():
    A = pd.read_csv(os.path.join(OUT, 'eer_v5_uh_descomp_paises.csv')); A['ola'] = A.ola.astype(str)
    W = A.pivot_table(index=['ola', 'CNT'], columns='muestra', values=['media', 'p10']).dropna()
    cu = W[('p10', 'dos_horas')] - W[('p10', 'evaluados')]; dist = W[('media', 'evaluados')] - W[('p10', 'evaluados')]
    D = pd.DataFrame({'cuna': cu, 'dist': dist}).reset_index()
    for ola, x in D.groupby('ola'):
        b = np.polyfit(x.dist, x.cuna, 1)[0]
        print(ola, 'cuña media', round(x.cuna.mean(), 2), '| distancia media', round(x.dist.mean(), 2), '| r', round(np.corrcoef(x.dist, x.cuna)[0, 1], 2), '| pendiente', round(b, 3))
    b = np.polyfit(D.dist, D.cuna, 1); print('conjunto: pendiente', round(b[0], 3), 'constante', round(b[1], 2), 'r', round(np.corrcoef(D.dist, D.cuna)[0, 1], 2))
    for ola, x in D.groupby('ola'): print(ola, 'cuña predicha por la distancia', round(np.polyval(b, x.dist.mean()), 2), 'observada', round(x.cuna.mean(), 2))


PARES = [(0.25, 0.25), (0.40, 0.40), (0.35, 0.25), (0.45, 0.35), (0.55, 0.45)]


def parte_d():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; sa = d[d.CNT == c]
        if len(pp) == 0 or sa.PV1CMPS.isna().all() or sa.ESCS.isna().all(): continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); cha = sa.MALE.values == 1
        Wa = np.column_stack([sa.W_FSTUWT.values] + [sa[k].values for k in e.RW]).astype(float)
        Um = np.maximum(N * sh - Wa[cha].sum(0), 0); Uf = np.maximum(N * (1 - sh) - Wa[~cha].sum(0), 0)
        Wmt, Wft = Wa[cha].sum(0), Wa[~cha].sum(0)
        s = sa[sa.ESCS.notna()].reset_index(drop=True)
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
        q = e.cuart(s.ESCS.values.astype(float), w0); r = {'CNT': c}
        for dm in ['MATH', 'READ', 'SCIE', 'CMPS']:
            ev = s.BOOKID.isin(s21.FORMAS[dm]).values; Y = s[[f'PV{i}{dm}' for i in range(1, 11)]].values.astype(float)[ev]
            ww, RR, cc, qq = w0[ev], R[ev], ch[ev], q[ev]
            def h(y, w, j):
                out = []
                for ac, af in PARES:
                    def m(k, sexo, a):
                        gg = (qq == k) & (cc if sexo else ~cc); sel = cc if sexo else ~cc
                        U, Wt = (Um[j], Wmt[j]) if sexo else (Uf[j], Wft[j])
                        u = U * w[sel].sum() / Wt * (a if k == 1 else (1 - a) / 3)
                        return (np.sum(w[gg] * y[gg]) + u * e.wq(y[gg], w[gg], .1)) / (w[gg].sum() + u)
                    out.append((m(1, 1, ac) - m(1, 0, af)) - (m(4, 1, ac) - m(4, 0, af)))
                return np.array(out)
            est, ee, _ = e.rubin(np.array([h(Y[:, i], ww, 0) for i in range(10)]), np.array([h(Y[:, 0], RR[:, j], j + 1) for j in range(80)]))
            for (ac, af), a_, b_ in zip(PARES, est, ee): r[f'{dm}_{ac}_{af}'], r[f'{dm}_{ac}_{af}_ee'] = a_, b_
        filas.append(r); print(c, end=' ', flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v6_tabla7_sexo_paises.csv'), index=False)
    V = pd.read_csv(os.path.join(OUT, 'eer_v5_tabla7_resumen.csv')); lin = []
    for dm in ['MATH', 'READ', 'SCIE', 'CMPS']:
        for ac, af in PARES:
            k = f'{dm}_{ac}_{af}'; v = T[[k, k + '_ee']].dropna(); m = v[k].mean(); se = np.sqrt((v[k + '_ee'] ** 2).sum()) / len(v)
            x = V[(V.dom == dm) & (V.par == f'{ac}/{af}')]
            lin.append({'dom': dm, 'par': f'{ac}/{af}', 'v6': float(x.replica.iloc[0]), 'z_v6': float(x.z_replica.iloc[0]), 'sexo': m, 'z_sexo': m / se})
    L = pd.DataFrame(lin); L.to_csv(os.path.join(OUT, 'eer_v6_tabla7_sexo_resumen.csv'), index=False); print(); print(L.round(2).to_string(index=False))


def parte_e():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; sa = d[d.CNT == c].reset_index(drop=True)
        if len(pp) == 0 or sa.ESCS.notna().sum() == 0: continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = sa.MALE.values == 1; na = sa.ESCS.isna().values
        Wa = np.column_stack([sa.W_FSTUWT.values] + [sa[k].values for k in e.RW]).astype(float)
        q = np.zeros(len(sa)); q[~na] = e.cuart(sa.ESCS.values[~na].astype(float), Wa[~na, 0])
        def f(w):
            pf = min(w[~ch].sum() / (N * (1 - sh)), 1)
            Wk = lambda sexo: np.array([w[(q == k) & (ch if sexo else ~ch)].sum() for k in (1, 2, 3, 4)])
            Wc, Wf = Wk(True), Wk(False); mc, mf = w[na & ch].sum(), w[na & ~ch].sum(); uno = np.array([1, 0, 0, 0])
            def ac(Wc, Wf):
                Uc = Wf * sh / ((1 - sh) * pf) - Wc; return Uc[0] / Uc.sum()
            return np.array([ac(Wc + mc * uno, Wf + mf * uno),                                     # ambos sexos sin ESCS al Q1
                             ac(Wc + (mc - mf * Wc.sum() / Wf.sum()) * uno + mf * Wc.sum() / Wf.sum() * Wc / Wc.sum(),
                                Wf * (1 + mf / Wf.sum()))])                                         # solo el exceso de chicos al Q1
        est = f(Wa[:, 0]); reps = np.array([f(Wa[:, j + 1]) for j in range(80)]); ee = np.sqrt(0.05 * np.nansum((reps - est) ** 2, 0))
        filas.append({'CNT': c, 'ambos_q1': est[0], 'ambos_q1_ee': ee[0], 'exceso_q1': est[1], 'exceso_q1_ee': ee[1]})
    E = pd.DataFrame(filas); E.to_csv(os.path.join(OUT, 'eer_v6_reparto_escs.csv'), index=False)
    for k in ['ambos_q1', 'exceso_q1']:
        v = E[(E[k] > -1) & (E[k] < 2)]
        print(k, 'media', round(v[k].mean(), 3), 'ee', round(np.sqrt((v[k + '_ee'] ** 2).sum()) / len(v), 3), 'mediana', round(E[k].median(), 3), 'n', len(v), 'de', len(E))


if __name__ == '__main__':
    for p in (sys.argv[1] if len(sys.argv) > 1 else 'abcde'):
        print(f'===== parte {p}', flush=True); globals()['parte_' + p]()
