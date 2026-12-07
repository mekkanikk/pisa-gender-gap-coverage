#!/usr/bin/env python3
"""Lo pendiente de la evaluación de la v11 (21-oct-2026).
 (A) S12: estimaciones por valor plausible (10) y por réplica (80, sobre el VP1) de las brechas de matemáticas en P10 y
     P90, muestra completa y evaluados, por país y ola: permiten rehacer fuera del código los contrastes con covarianza
     (P90 − P10 entre evaluados, cuña muestra completa − evaluados).
 (B) S13: lo mismo para las cotas de recorte a igual cobertura de matemáticas (media, P10, P90) y t, por país y ola:
     permiten rehacer la Tabla 5 y sus intervalos.
 (C) Sensibilidad de a_m a que la proporción de chicos de la cohorte no sea igual en cada banda socioeconómica:
     proporción en el Q1 = s + d (d = ±0,5 y ±1 pp), las otras tres bandas ajustadas para que el total sea Ns; en los tres
     repartos de los alumnos sin ESCS y con π_f,k = π_f.
Uso: 38_revision_v11.py <letras>
"""
import os, sys, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas'); DST = os.path.join(BASE, 'EER-supplementary-data')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py'); s36 = mod('s36', '36_revision_v9.py')
OLAS = ['2015', '2018', '2022', '2025']


def tiradas(f, Y, w0, R):
    """Filas: VP1..VP10 con el peso final y réplicas 1..80 sobre el VP1."""
    filas = [('pv', i + 1, *f(Y[:, i], w0)) for i in range(10)]
    filas += [('replicate', j + 1, *f(Y[:, 0], R[:, j])) for j in range(80)]
    return filas


def parte_a():
    out = []
    for ola in OLAS:
        d, ev = s36.datos(ola)
        for c in e.OCDE:
            m0 = (d.CNT == c).values
            if not m0.any() or c == 'LUX': continue
            s = d[m0]; w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1; sel = ev[m0]
            Y = s[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float); todos = np.ones(len(s), bool)
            def g(y, w):
                q = lambda m, p: e.wq(y[m & ch], w[m & ch], p) - e.wq(y[m & ~ch], w[m & ~ch], p)
                return [q(todos, .1), q(todos, .9), q(sel, .1), q(sel, .9)]
            out += [(ola, c, *r) for r in tiradas(g, Y, w0, R)]
        print(ola, flush=True); del d
    D = pd.DataFrame(out, columns=['cycle', 'country', 'draw_type', 'draw', 'all_p10', 'all_p90', 'takers_p10', 'takers_p90'])
    D.to_csv(os.path.join(DST, 'S12_draws_mathematics_tail_gaps.csv'), index=False, float_format='%.4f')
    # comprobación: reproduce S11 (P90 − P10 entre evaluados) con la fórmula de Rubin + Fay
    D['x'] = D.takers_p90 - D.takers_p10; r = []
    for (o, c), x in D.groupby(['cycle', 'country']):
        pv = x[x.draw_type == 'pv'].x.values; rep = x[x.draw_type == 'replicate'].x.values
        r.append((o, c, pv.mean(), np.sqrt(0.05 * ((rep - pv[0]) ** 2).sum() + 1.1 * pv.var(ddof=1))))
    r = pd.DataFrame(r, columns=['cycle', 'country', 'est', 'se']); r['cycle'] = r.cycle.astype(int); S = pd.read_csv(os.path.join(DST, 'S11_tail_and_wedge_contrasts_by_country.csv'))
    m = r.merge(S, on=['cycle', 'country']); print('máx. diferencia con S11:', round((m.est - m.takers_p90_minus_p10).abs().max(), 6), round((m.se - m.takers_p90_minus_p10_se).abs().max(), 6))


def parte_b():
    s23 = mod('s23', '23_cotas_peor_caso.py'); P = s21.poblacion(); out = []
    for ola in OLAS:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c].reset_index(drop=True)
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
            w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
            Y = s[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)
            g = lambda y, w: list(s23.f(y, w, ch, N, sh)[[4, 5, 6, 7, 8, 9, 13]])
            out += [(ola, c, *r) for r in tiradas(g, Y, w0, R)]
        print(ola, flush=True); del d
    D = pd.DataFrame(out, columns=['cycle', 'country', 'draw_type', 'draw', 'mean_lo', 'mean_hi', 'p10_lo', 'p10_hi', 'p90_lo', 'p90_hi', 't_signed'])
    D.to_csv(os.path.join(DST, 'S13_draws_mathematics_trimming_bounds.csv'), index=False, float_format='%.4f')
    S = pd.read_csv(os.path.join(DST, 'S6_bounds_by_country_cycle_domain.csv')); S = S[S.domain == 'MATH']
    x = D[D.draw_type == 'pv'].groupby(['cycle', 'country'])[['mean_lo', 'mean_hi']].mean().reset_index()
    x['cycle'] = x.cycle.astype(int); m = x.merge(S, on=['cycle', 'country'])
    print('máx. diferencia con S6 (cotas de la media):', round((m.mean_lo - m.trim_lo).abs().max(), 6), round((m.mean_hi - m.trim_hi).abs().max(), 6))


def parte_c():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    D = [-0.01, -0.005, 0.0, 0.005, 0.01]
    for c in e.OCDE:
        pp = P[P.CNT == c]; sa = d[d.CNT == c].reset_index(drop=True)
        if len(pp) == 0 or sa.ESCS.notna().sum() == 0: continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = sa.MALE.values == 1; na = sa.ESCS.isna().values
        Wa = np.column_stack([sa.W_FSTUWT.values] + [sa[k].values for k in e.RW]).astype(float)
        q = np.zeros(len(sa)); q[~na] = e.cuart(sa.ESCS.values[~na].astype(float), Wa[~na, 0])
        def f(w):
            Wf_tot = w[~ch].sum(); pf = min(Wf_tot / (N * (1 - sh)), 1)
            Vm = np.array([w[(q == k) & ch].sum() for k in (1, 2, 3, 4)]); Vf = np.array([w[(q == k) & ~ch].sum() for k in (1, 2, 3, 4)])
            mc, mf = w[na & ch].sum(), w[na & ~ch].sum(); uno = np.array([1, 0, 0, 0]); k_ = mf / Vf.sum()
            esc = [(Vm * (1 + mc / Vm.sum()), Vf * (1 + mf / Vf.sum())), (Vm + mc * uno, Vf + mf * uno),
                   (Vm + (mc - k_ * Vm.sum()) * uno + k_ * Vm, Vf * (1 + k_))]
            out = []
            for Wm, Wf in esc:
                Nf = Wf / pf; Nm_tot = Nf.sum() * sh / (1 - sh)
                for dd in D:
                    s1 = sh + dd; Nm1 = Nf[0] * s1 / (1 - s1)
                    Nm = np.r_[Nm1, Nf[1:] / Nf[1:].sum() * (Nm_tot - Nm1)]   # el resto, en proporción a las chicas
                    Um = Nm - Wm; out.append(Um[0] / Um.sum())
            return np.array(out)
        est = f(Wa[:, 0]); reps = np.array([f(Wa[:, j + 1]) for j in range(80)]); ee = np.sqrt(0.05 * ((reps - est) ** 2).sum(0))
        r = {'CNT': c}; i = 0
        for nom in ['reparto', 'ambos_q1', 'exceso_q1']:
            for dd in D: r[f'{nom}_{dd:+.3f}'], r[f'{nom}_{dd:+.3f}_ee'] = est[i], ee[i]; i += 1
        filas.append(r)
    C = pd.DataFrame(filas); C.to_csv(os.path.join(OUT, 'eer_v11_am_sensibilidad_s.csv'), index=False)
    for nom in ['reparto', 'ambos_q1', 'exceso_q1']:
        print(nom, ' | '.join(f"d={dd*100:+.1f} pp: {C[f'{nom}_{dd:+.3f}'].mean()*100:.1f}% (ee {np.sqrt((C[f'{nom}_{dd:+.3f}_ee']**2).sum())/len(C)*100:.1f})" for dd in D))


if __name__ == '__main__':
    for p in (sys.argv[1] if len(sys.argv) > 1 else 'abc'):
        print(f'===== parte {p}', flush=True); globals()['parte_' + p]()
