#!/usr/bin/env python3
"""Respuesta a la segunda revisión externa (borrador v2, 18-oct-2026).
 (A) Desplazamiento Q1 − Q4 corregido por cobertura con reparto ASIMÉTRICO por sexo: fracción a_c de
     los chicos no cubiertos y a_f de las chicas en el Q1, (1 − a)/3 en cada uno de Q2-Q4; puntúan en
     el P10 de su sexo en el cuartil (como 22). MATH, READ, SCIE en la muestra completa; los cuatro
     dominios (con CMPS) entre quienes hicieron cada dominio. 10 VP + 80 BRR-Fay, U y b fijos (19).
 (B) Descomposición de la corrección de la brecha media 2025 (P10 del país) en incompletitud común
     (1 − π_f)(Ȳ_c − Ȳ_f) y cobertura diferencial (π_f − π_c)(Ȳ_c − q), media de 10 VP.
 (C) Tendencias corregidas y cuota de chicos entre participantes en el panel de sistemas binarios.
 (D) Lee: países donde el sexo recortado cambia entre 2015 (o 2022) y 2025; países con U < 3 %.
"""
import os, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
PARES = [(0.25, 0.25), (0.35, 0.25), (0.45, 0.25), (0.55, 0.25), (0.40, 0.40), (0.55, 0.40), (0.55, 0.55)]


def d14(Y, w, ch, q, Uc, Uf):
    W = w.sum(); out = []
    for di in range(Y.shape[1]):
        y = Y[:, di]
        def m(k, sexo, a):
            g = (q == k) & (ch if sexo == 'c' else ~ch)
            u = (Uc if sexo == 'c' else Uf) * W * (a if k == 1 else (1 - a) / 3)
            return (np.sum(w[g] * y[g]) + u * e.wq(y[g], w[g], .1)) / (w[g].sum() + u)
        for ac, af in [(0, 0)] + PARES:
            out.append((m(1, 'c', ac) - m(1, 'f', af)) - (m(4, 'c', ac) - m(4, 'f', af)))
    return np.array(out)


def parte_a():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl'))
    N = pd.read_csv(os.path.join(OUT, 'eer_no_cubiertos_sexo.csv')).set_index('CNT'); filas = []
    for c in N.index:
        s0 = d[(d.CNT == c) & d.ESCS.notna()].reset_index(drop=True)
        U, b = N.loc[c, 'U'], float(np.clip(N.loc[c, 'b_real'], 0, 1))
        Uc, Uf = U * b / (1 - U), U * (1 - b) / (1 - U)
        r = {'CNT': c}
        for mu, doms in [('todos', ['MATH', 'READ', 'SCIE']), ('evaluados', ['MATH', 'READ', 'SCIE', 'CMPS'])]:
            for dm in doms:
                s = s0 if mu == 'todos' else s0[s0.BOOKID.isin(s21.FORMAS[dm])].reset_index(drop=True)
                if s[f'PV1{dm}'].isna().all(): continue
                w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
                q = e.cuart(s.ESCS.values.astype(float), w0)
                Y = s[[f'PV{i}{dm}' for i in range(1, 11)]].values.astype(float)
                est, ee, _ = e.rubin(np.array([d14(Y[:, [i]], w0, ch, q, Uc, Uf) for i in range(10)]),
                                     np.array([d14(Y[:, [0]], R[:, j], ch, q, Uc, Uf) for j in range(80)]))
                for k, (ac, af) in enumerate([(0, 0)] + PARES):
                    r[f'{mu}_{dm}_{ac}_{af}'], r[f'{mu}_{dm}_{ac}_{af}_ee'] = est[k], ee[k]
        filas.append(r); print(c, end=' ', flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_ses_asimetrico_paises.csv'), index=False)
    lin = []
    for k in [x for x in T.columns if x != 'CNT' and not x.endswith('_ee')]:
        v = T[[k, k + '_ee']].dropna(); m = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
        mu, dm, ac, af = k.split('_'); lin.append({'muestra': mu, 'dom': dm, 'a_chicos': ac, 'a_chicas': af,
                                                    'n': len(v), 'd14': m, 'z': m / se})
    L = pd.DataFrame(lin); L.to_csv(os.path.join(OUT, 'eer_ses_asimetrico_resumen.csv'), index=False)
    print(); print(L.pivot_table(index=['a_chicos', 'a_chicas'], columns=['muestra', 'dom'], values=['d14', 'z']).round(1).to_string())


def parte_b():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    for c in P.CNT:
        s = d[d.CNT == c]; w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
        N, sh = float(P[P.CNT == c].N.iloc[0]), float(P[P.CNT == c].s.iloc[0])
        Wc, Wf = w[ch].sum(), w[~ch].sum(); pc, pf = min(Wc / (N * sh), 1), min(Wf / (N * (1 - sh)), 1)
        for dm in ['MATH', 'READ', 'SCIE', 'CMPS']:
            co, di = [], []
            for i in range(1, 11):
                y = s[f'PV{i}{dm}'].values.astype(float); q = e.wq(y, w, .1)
                Yc, Yf = np.average(y[ch], weights=w[ch]), np.average(y[~ch], weights=w[~ch])
                co.append((1 - pf) * (Yc - Yf)); di.append((pf - pc) * (Yc - q))
            filas.append({'CNT': c, 'dom': dm, 'comun': np.mean(co), 'diferencial': np.mean(di)})
    B = pd.DataFrame(filas); print(B.groupby('dom')[['comun', 'diferencial']].mean().round(2))
    return B


def parte_c():
    A = pd.read_csv(os.path.join(OUT, 'eer_cobertura_olas_paises.csv')); A['ola'] = A.ola.astype(str)
    Bn = pd.read_csv(os.path.join(OUT, 'binarios_2025.csv')); binar = set(Bn[Bn.pct_binario > .5].CNT)
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']])
    out = []
    for grupo, cs in [('panel', panel), ('panel_binario', panel & binar), ('panel_tercera', panel - binar)]:
        S = A[A.CNT.isin(cs)]
        for dom in ['MATH', 'READ', 'SCIE']:
            for k in s21.REGLAS + ['cuota_part']:
                x = S[S.dom == dom].pivot(index='CNT', columns='ola', values=k)
                se = S[S.dom == dom].pivot(index='CNT', columns='ola', values=k + '_ee')
                fila = {'grupo': grupo, 'n': len(x), 'dom': dom, 'medida': k}
                for o in ['2015', '2022', '2025']: fila[o] = x[o].mean()
                for a in ['2015', '2022']:
                    dd = (x['2025'] - x[a]).dropna(); s_ = np.sqrt((se['2025'] ** 2 + se[a] ** 2).loc[dd.index].sum()) / len(dd)
                    fila[f'd{a}'], fila[f'z{a}'] = dd.mean(), dd.mean() / s_
                out.append(fila)
    C = pd.DataFrame(out); C.to_csv(os.path.join(OUT, 'eer_tendencia_binarios.csv'), index=False)
    print(C[C.dom == 'MATH'].round(2).to_string(index=False))
    print('menos de 3 % no cubiertos:', A[(A.U < .03) & (A.dom == 'MATH')].groupby('ola').CNT.apply(list).to_dict())


def parte_d():
    A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str)
    x = A[A.dom == 'MATH'].pivot(index='CNT', columns='ola', values='t_lee')
    for a in ['2015', '2022']:
        cambia = x[(np.sign(x[a]) != np.sign(x['2025'])) & x[a].notna()].index.tolist()
        print(f'Lee: sexo recortado distinto {a} vs 2025:', len(cambia), cambia)


if __name__ == '__main__':
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 60)
    parte_c(); parte_d(); parte_b(); parte_a()
