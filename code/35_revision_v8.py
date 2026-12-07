#!/usr/bin/env python3
"""Respuesta a la octava revisión externa (versión de envío v8, 21-oct-2026).
 (A) Tabla 6: efectos fijos de centro (como en el v8) frente a efectos fijos de centro × sexo, muestra completa y
     evaluados, 2025; 10 VP + 80 BRR-Fay.
 (B) Tabla 7 con los evaluados sin ESCS asignados al Q1 (los dos sexos), con V_g incluyéndolos.
 (C) a_m con U_f,1 = 0,25·U_f fijo (en lugar de cobertura femenina igual en cada banda), en los tres repartos de los
     alumnos sin ESCS; y a_f implícita (W_f,1/W_f) en la fórmula del v8.
 (D) Sesgo de Jensen de la fila «estable, propia de cada país» de la Tabla 5: cota superior con ΔLB y ΔUB independientes.
Uso: 35_revision_v8.py <letras>
"""
import os, sys, numpy as np, pandas as pd, importlib.util, warnings
from scipy.stats import norm
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
DOMS = ['MATH', 'READ', 'SCIE', 'CMPS']
PARES = [(0.25, 0.25), (0.40, 0.40), (0.35, 0.25), (0.45, 0.35), (0.55, 0.45)]
if os.environ.get('PARES_CONSISTENTES'): PARES = [(0.12, 0.25), (0.16, 0.25), (0.16, 0.30), (0.12, 0.30)]
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)


def media_oc(T, cols):
    lin = []
    for k in cols:
        v = T[[k, k + '_ee']].dropna(); m = v[k].mean(); se = np.sqrt((v[k + '_ee'] ** 2).sum()) / len(v)
        lin.append({'medida': k, 'n': len(v), 'media': round(m, 2), 'z': round(m / se, 2)})
    return pd.DataFrame(lin)


def datos25():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl'))
    d['CNTSCHID'] = pd.read_pickle(os.path.join(OUT, 'eer_2025.pkl')).CNTSCHID.reindex(d.index)
    return d


def parte_a():
    d = datos25(); filas = []
    for c in e.OCDE:
        s = d[(d.CNT == c) & d.ESCS.notna()].reset_index(drop=True)
        if len(s) == 0 or s.CNTSCHID.isna().any(): continue
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = (s.MALE.values == 1).astype(float)
        z = e.zstd(s.ESCS.values.astype(float), w0); sch = pd.factorize(s.CNTSCHID)[0]
        schx = pd.factorize(s.CNTSCHID.astype(str) + '_' + s.MALE.astype(str))[0]
        r = {'CNT': c}
        for dm in DOMS:
            Y = s[[f'PV{i}{dm}' for i in range(1, 11)]].values.astype(float)
            ev = s.BOOKID.isin(s21.FORMAS[dm]).values
            for mu, sel in [('todos', np.ones(len(s), bool)), ('evaluados', ev)]:
                ww, RR, cc, zz = w0[sel], R[sel], ch[sel], z[sel]; g1 = pd.factorize(sch[sel])[0]; g2 = pd.factorize(schx[sel])[0]
                def f(y, w):
                    Xd = e.demean(np.column_stack([y, cc, zz, cc * zz]), g1, w); a = -e.wls(Xd[:, 1:], Xd[:, 0], w)[2]
                    Xd = e.demean(np.column_stack([y, zz, cc * zz]), g2, w); b = -e.wls(Xd[:, 1:], Xd[:, 0], w)[1]
                    return np.array([a, b])
                est, ee, _ = e.rubin(np.array([f(Y[sel, i], ww) for i in range(10)]), np.array([f(Y[sel, 0], RR[:, j]) for j in range(80)]))
                for k, a_, b_ in zip(['fe', 'fe_sexo'], est, ee): r[f'{mu}_{dm}_{k}'], r[f'{mu}_{dm}_{k}_ee'] = a_, b_
        filas.append(r); print(c, end=' ', flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v8_fe_sexo_paises.csv'), index=False); print()
    print(media_oc(T, [k for k in T.columns if k != 'CNT' and not k.endswith('_ee')]).to_string(index=False))


def parte_b():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; sa = d[d.CNT == c].reset_index(drop=True)
        if len(pp) == 0 or sa.PV1CMPS.isna().all() or sa.ESCS.isna().all(): continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); cha = sa.MALE.values == 1
        Wa = np.column_stack([sa.W_FSTUWT.values] + [sa[k].values for k in e.RW]).astype(float)
        Um = np.maximum(N * sh - Wa[cha].sum(0), 0); Uf = np.maximum(N * (1 - sh) - Wa[~cha].sum(0), 0)
        Wmt, Wft = Wa[cha].sum(0), Wa[~cha].sum(0)
        na = sa.ESCS.isna().values; q = np.ones(len(sa)); q[~na] = e.cuart(sa.ESCS.values[~na].astype(float), Wa[~na, 0])
        w0 = Wa[:, 0]; R = Wa[:, 1:]; ch = cha; r = {'CNT': c}
        for dm in DOMS:
            ev = sa.BOOKID.isin(s21.FORMAS[dm]).values; Y = sa[[f'PV{i}{dm}' for i in range(1, 11)]].values.astype(float)[ev]
            ww, RR, cc, qq = w0[ev], R[ev], ch[ev], q[ev]
            def h(y, w, j):
                mm = lambda k, x: np.average(y[(qq == k) & (cc == x)], weights=w[(qq == k) & (cc == x)])
                out = [(mm(1, 1) - mm(1, 0)) - (mm(4, 1) - mm(4, 0))]
                for ac, af in PARES:
                    def m(k, sexo, a):
                        gg = (qq == k) & (cc if sexo else ~cc); sel = cc if sexo else ~cc
                        U, Wt = (Um[j], Wmt[j]) if sexo else (Uf[j], Wft[j])
                        u = U * w[sel].sum() / Wt * (a if k == 1 else (1 - a) / 3)
                        return (np.sum(w[gg] * y[gg]) + u * e.wq(y[gg], w[gg], .1)) / (w[gg].sum() + u)
                    out.append((m(1, 1, ac) - m(1, 0, af)) - (m(4, 1, ac) - m(4, 0, af)))
                return np.array(out)
            est, ee, _ = e.rubin(np.array([h(Y[:, i], ww, 0) for i in range(10)]), np.array([h(Y[:, 0], RR[:, j], j + 1) for j in range(80)]))
            for k, a_, b_ in zip(['sin'] + [f'{a}_{b}' for a, b in PARES], est, ee): r[f'{dm}_{k}'], r[f'{dm}_{k}_ee'] = a_, b_
        filas.append(r); print(c, end=' ', flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v8_tabla7_sinescs_q1' + ('_cons' if os.environ.get('PARES_CONSISTENTES') else '') + '.csv'), index=False); print()
    L = media_oc(T, [k for k in T.columns if k != 'CNT' and not k.endswith('_ee')])
    L['dom'] = L.medida.str[:4]; L['par'] = L.medida.str[5:]
    print(L.pivot(index='par', columns='dom', values=['media', 'z']).to_string())


def parte_c():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; sa = d[d.CNT == c].reset_index(drop=True)
        if len(pp) == 0 or sa.ESCS.notna().sum() == 0: continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = sa.MALE.values == 1; na = sa.ESCS.isna().values
        Wa = np.column_stack([sa.W_FSTUWT.values] + [sa[k].values for k in e.RW]).astype(float)
        q = np.zeros(len(sa)); q[~na] = e.cuart(sa.ESCS.values[~na].astype(float), Wa[~na, 0])
        def f(w):
            Wf_tot = w[~ch].sum(); Uf = max(N * (1 - sh) - Wf_tot, 0); pf = min(Wf_tot / (N * (1 - sh)), 1)
            Vm = np.array([w[(q == k) & ch].sum() for k in (1, 2, 3, 4)]); Vf = np.array([w[(q == k) & ~ch].sum() for k in (1, 2, 3, 4)])
            mc, mf = w[na & ch].sum(), w[na & ~ch].sum(); uno = np.array([1, 0, 0, 0]); k_ = mf / Vf.sum()
            esc = {'reparto': (Vm * (1 + mc / Vm.sum()), Vf * (1 + mf / Vf.sum())),
                   'ambos_q1': (Vm + mc * uno, Vf + mf * uno),
                   'exceso_q1': (Vm + (mc - k_ * Vm.sum()) * uno + k_ * Vm, Vf * (1 + k_))}
            out = []
            for Wm, Wf in esc.values():
                Um1 = Wf * sh / ((1 - sh) * pf) - Wm                                      # v8: π_f,k = π_f
                af = np.array([.25, .25, .25, .25]); Um2 = (Wf + af * Uf) * sh / (1 - sh) - Wm   # U_f,1 = 0,25·U_f
                out += [Um1[0] / Um1.sum(), Um2[0] / Um2.sum(), Wf[0] / Wf.sum()]
            return np.array(out)
        est = f(Wa[:, 0]); reps = np.array([f(Wa[:, j + 1]) for j in range(80)]); ee = np.sqrt(0.05 * np.nansum((reps - est) ** 2, 0))
        r = {'CNT': c}
        for i, k in enumerate([f'{a}_{b}' for a in ['reparto', 'ambos_q1', 'exceso_q1'] for b in ['pif', 'af25', 'af_impl']]):
            r[k], r[k + '_ee'] = est[i], ee[i]
        filas.append(r)
    C = pd.DataFrame(filas); C.to_csv(os.path.join(OUT, 'eer_v8_am_af.csv'), index=False)
    for k in [x for x in C.columns if x != 'CNT' and not x.endswith('_ee')]:
        v = C[(C[k] > -1) & (C[k] < 2)]
        print(k, 'media', round(v[k].mean(), 3), 'ee', round(np.sqrt((v[k + '_ee'] ** 2).sum()) / len(v), 3), 'n', len(v), 'de', len(C))


def emin(m1, m2, th):
    a = (m2 - m1) / th
    return m1 * norm.cdf(a) + m2 * norm.cdf(-a) - th * norm.pdf(a)


def parte_d():
    A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str); A = A[A.dom == 'MATH']
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']]); A = A[A.CNT.isin(panel)]
    for par in ['lee', 'lee_p10', 'lee_p90']:
        W = A.pivot(index='CNT', columns='ola')
        for base in ['2015', '2022']:
            dl = W[(par + '_lo', '2025')] - W[(par + '_lo', base)]; du = W[(par + '_hi', '2025')] - W[(par + '_hi', base)]
            sl = np.hypot(W[(par + '_lo_ee', '2025')], W[(par + '_lo_ee', base)]); su = np.hypot(W[(par + '_hi_ee', '2025')], W[(par + '_hi_ee', base)])
            th = np.hypot(sl, su)                                   # independencia: la mayor dispersión posible de ΔLB − ΔUB
            lo, hi = np.minimum(dl, du), np.maximum(dl, du)
            # sesgo esperado si los verdaderos ΔLB, ΔUB fueran los estimados
            bl = (emin(dl, du, th) - lo).mean(); bh = (-emin(-dl, -du, th) - hi).mean()
            print(par, base, 'propia de cada país', round(lo.mean(), 2), round(hi.mean(), 2), '| sesgo esperado con independencia', round(bl, 2), round(bh, 2),
                  '| EE usado (máx. de los lineales)', round(max(np.sqrt((sl ** 2).sum()), np.sqrt((su ** 2).sum())) / len(W), 2))


def parte_e():
    """Como (D), pero con la DT real de ΔLB − ΔUB: EE de la anchura de la cota (UB − LB) en cada ola, por VP y réplicas."""
    s23 = mod('s23', '23_cotas_peor_caso.py'); P = s21.poblacion(); filas = []
    for ola in ['2015', '2022', '2025']:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c].reset_index(drop=True)
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
            w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
            Y = s[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)
            g = lambda y, w: (lambda o: np.array([o[5] - o[4], o[7] - o[6], o[9] - o[8]]))(s23.f(y, w, ch, N, sh))
            est, ee, _ = e.rubin(np.array([g(Y[:, i], w0) for i in range(10)]), np.array([g(Y[:, 0], R[:, j]) for j in range(80)]))
            filas.append({'ola': ola, 'CNT': c, 'w_lee': est[0], 'w_lee_ee': ee[0], 'w_lee_p10': est[1], 'w_lee_p10_ee': ee[1],
                          'w_lee_p90': est[2], 'w_lee_p90_ee': ee[2]})
        print(ola, flush=True); del d
    Wd = pd.DataFrame(filas); Wd.to_csv(os.path.join(OUT, 'eer_v8_anchura_lee.csv'), index=False)
    A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str); A = A[A.dom == 'MATH']
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']]); A = A[A.CNT.isin(panel)]
    W = A.pivot(index='CNT', columns='ola'); V = Wd[Wd.CNT.isin(panel)].pivot(index='CNT', columns='ola')
    for par in ['lee', 'lee_p10', 'lee_p90']:
        for base in ['2015', '2022']:
            dl = W[(par + '_lo', '2025')] - W[(par + '_lo', base)]; du = W[(par + '_hi', '2025')] - W[(par + '_hi', base)]
            th = np.hypot(V[('w_' + par + '_ee', '2025')], V[('w_' + par + '_ee', base)]).reindex(dl.index)
            lo, hi = np.minimum(dl, du), np.maximum(dl, du)
            bl = (emin(dl, du, th) - lo).mean(); bh = (-emin(-dl, -du, th) - hi).mean()
            print(par, base, 'propia', round(lo.mean(), 2), round(hi.mean(), 2), '| sesgo esperado', round(bl, 2), round(bh, 2),
                  '| DT mediana de ΔLB − ΔUB', round(th.median(), 2))


if __name__ == '__main__':
    for p in (sys.argv[1] if len(sys.argv) > 1 else 'abcd'):
        print(f'===== parte {p}', flush=True); globals()['parte_' + p]()
