"""Revisión de la v18: inferencia de las cotas de tendencia de la Tabla 5, a partir de S13 (VP y réplicas por país y ola).

(A) Covarianza de (ΔLB_c, ΔUB_c) por país: Rubin con 10 VP y 80 réplicas BRR-Fay sobre la VP1, ciclos independientes.
(B) Posición fija común: probabilidad de que ΔLB y ΔUB medios se inviertan; IC de Imbens-Manski (como en la tabla),
    IC de Stoye (2009) con la correlación de las dos cotas y anchura Δ̂, y versión conservadora con Δ = 0.
(C) Posición propia de cada país: sesgo de los extremos por fórmula cerrada (Clark, 1961: E[min(X, Y)] para normales)
    y por bootstrap paramétrico; extremos corregidos de sesgo; EE con la incertidumbre sobre qué cambio es el mínimo.
(D) «Misma cola recortada»: reconstrucción desde S13 (B = LB si se recortan chicas, UB si chicos).
"""
import os
import numpy as np, pandas as pd
from scipy.stats import norm
from scipy.optimize import brentq
from scipy.integrate import quad

# Solo necesita S13 y S7 (no los microdatos): en el paquete están en ../supplementary
DATA = next(d for d in ['../supplementary', 'supplementary', 'EER-supplementary-data'] if os.path.isdir(d))
D = pd.read_csv(os.path.join(DATA, 'S13_draws_mathematics_trimming_bounds.csv'))
S7 = pd.read_csv(os.path.join(DATA, 'S7_trend_bounds_mathematics_by_country.csv'))
OUT = 'salidas'
os.makedirs(OUT, exist_ok=True)
rng = np.random.default_rng(20261031)
STATS = ['mean', 'p10', 'p90']


def rubin_cov(g, cols):
    """Estimación y covarianza de Rubin para las columnas cols en un país y ola."""
    pv = g[g.draw_type == 'pv'].sort_values('draw')[cols].values
    rp = g[g.draw_type == 'replicate'].sort_values('draw')[cols].values
    est = pv.mean(0)
    dv = rp - pv[0]
    samp = 0.05 * dv.T @ dv
    imp = np.cov(pv.T, ddof=1)
    return est, samp + 1.1 * imp


def por_pais(stat, base):
    cols = [f'{stat}_lo', f'{stat}_hi']
    filas = []
    for c in sorted(S7[S7.base_cycle == base].country):
        e1, v1 = rubin_cov(D[(D.cycle == 2025) & (D.country == c)], cols)
        e0, v0 = rubin_cov(D[(D.cycle == base) & (D.country == c)], cols)
        t0 = S7[(S7.country == c) & (S7.base_cycle == base)]
        filas.append(dict(country=c, dLB=e1[0] - e0[0], dUB=e1[1] - e0[1], V=v1 + v0,
                          girls_base=t0.trimmed_sex_base.iloc[0] == 'girls', girls_2025=t0.trimmed_sex_2025.iloc[0] == 'girls',
                          LB0=e0[0], UB0=e0[1], LB1=e1[0], UB1=e1[1], V0=v0, V1=v1))
    return filas


def c_im(delta, smax):
    return brentq(lambda c: norm.cdf(c + delta / smax) - norm.cdf(-c) - 0.95, 1.0, 2.5)


def p_conj(a, b, rho):
    """P(Z1 ≤ a, Z2 ≥ b) para normales tipificadas con correlación rho (integral en una dimensión)."""
    r = np.sqrt(1 - rho ** 2)
    return quad(lambda z: norm.pdf(z) * norm.sf((b - rho * z) / r), -np.inf, a, epsabs=1e-10)[0]


def c_stoye(delta, sl, su, rho):
    """Stoye (2009): (cL, cU) que minimizan cL·σL + cU·σU con cobertura 0,95 en θL y en θU.
    En θL: P(ZL ≤ cL, ZU ≥ −cU − Δ/σU); en θU: P(ZL ≤ cL + Δ/σL, ZU ≥ −cU)."""
    mejor = None
    for cl in np.arange(1.0, 3.2, 0.005):
        fL = lambda cu: p_conj(cl, -cu - delta / su, rho) - 0.95
        fU = lambda cu: p_conj(cl + delta / sl, -cu, rho) - 0.95
        try:
            cu = max(brentq(fL, -3, 6) if fL(-3) < 0 else -3, brentq(fU, -3, 6) if fU(-3) < 0 else -3)
        except ValueError:
            continue
        lon = cl * sl + cu * su
        if mejor is None or lon < mejor[0]:
            mejor = (lon, cl, cu)
    return mejor[1], mejor[2]


def emin(m1, m2, th):
    a = (m2 - m1) / th
    return m1 * norm.cdf(a) + m2 * norm.cdf(-a) - th * norm.pdf(a)


def comun(F, etiqueta, stat, base, filas_out, sel=None, cola=False):
    if sel is not None:
        F = [f for f in F if sel(f)]
    C = len(F)
    if cola:
        # B: recorte por abajo del sexo recortado (LB si chicas, UB si chicos); T: el otro extremo, en cada ola
        X = []
        for f in F:
            B1, T1 = (f['LB1'], f['UB1']) if f['girls_2025'] else (f['UB1'], f['LB1'])
            B0, T0 = (f['LB0'], f['UB0']) if f['girls_base'] else (f['UB0'], f['LB0'])
            P1 = np.eye(2) if f['girls_2025'] else np.array([[0, 1], [1, 0]])
            P0 = np.eye(2) if f['girls_base'] else np.array([[0, 1], [1, 0]])
            X.append((B1 - B0, T1 - T0, P1 @ f['V1'] @ P1.T + P0 @ f['V0'] @ P0.T))
        m = np.array([[x[0], x[1]] for x in X]); V = sum(x[2] for x in X) / C ** 2
    else:
        m = np.array([[f['dLB'], f['dUB']] for f in F]); V = sum(f['V'] for f in F) / C ** 2
    a, b = m.mean(0)
    lo, hi = min(a, b), max(a, b)
    # si el orden se invierte, se intercambian las varianzas
    sl, su = (np.sqrt(V[0, 0]), np.sqrt(V[1, 1])) if a <= b else (np.sqrt(V[1, 1]), np.sqrt(V[0, 0]))
    rho = V[0, 1] / np.sqrt(V[0, 0] * V[1, 1])
    delta = hi - lo
    sd_dif = np.sqrt(V[0, 0] + V[1, 1] - 2 * V[0, 1])
    p_inv = norm.cdf(-delta / sd_dif)
    smax = max(sl, su)
    c = c_im(delta, smax)
    cl, cu = c_stoye(delta, sl, su, rho)
    cl0, cu0 = c_stoye(0.0, sl, su, rho)
    filas_out.append(dict(fila=etiqueta, stat=stat, base=base, n=C, lo=lo, hi=hi, z_lo=lo / sl, se_lo=sl, se_hi=su, rho=rho,
                          ancho=delta, sd_ancho=sd_dif, p_inversion=p_inv,
                          im_lo=lo - c * sl, im_hi=hi + c * su, c_im=c,
                          stoye_lo=lo - cl * sl, stoye_hi=hi + cu * su, cL=cl, cU=cu,
                          stoye0_lo=lo - cl0 * sl, stoye0_hi=hi + cu0 * su))


def propio(F, stat, base, filas_out, B=20000):
    C = len(F)
    m = np.array([[f['dLB'], f['dUB']] for f in F])
    lo_c, hi_c = m.min(1), m.max(1)
    Lp, Up = lo_c.mean(), hi_c.mean()
    # sesgo por fórmula cerrada, con la DT de ΔUB − ΔLB de cada país
    th = np.array([np.sqrt(f['V'][0, 0] + f['V'][1, 1] - 2 * f['V'][0, 1]) for f in F])
    b_lo = (emin(m[:, 0], m[:, 1], th) - lo_c).mean()
    b_hi = (-emin(-m[:, 0], -m[:, 1], th) - hi_c).mean()
    # bootstrap paramétrico: normales bivariantes por país, independientes entre países
    draws = np.stack([rng.multivariate_normal(m[i], F[i]['V'], size=B) for i in range(C)], axis=1)  # B × C × 2
    Lb, Ub = draws.min(2).mean(1), draws.max(2).mean(1)
    bL, bU = Lb.mean() - Lp, Ub.mean() - Up
    Lc, Uc = Lp - bL, Up - bU
    sL, sU = Lb.std(ddof=1), Ub.std(ddof=1)
    # EE de la tabla actual: el mayor de los EE de ΔLB medio y ΔUB medio
    se_tabla = max(np.sqrt(sum(f['V'][0, 0] for f in F)), np.sqrt(sum(f['V'][1, 1] for f in F))) / C
    lo_, hi_ = min(Lc, Uc), max(Lc, Uc)
    d = max(hi_ - lo_, 0)
    c = c_im(d, max(sL, sU))
    nsw = int(((m[:, 1] - m[:, 0]) / th < 1.96).sum())
    filas_out.append(dict(fila='country-specific', stat=stat, base=base, n=C, lo=Lp, hi=Up, sesgo_formula_lo=b_lo, sesgo_formula_hi=b_hi,
                          sesgo_boot_lo=bL, sesgo_boot_hi=bU, lo_corr=Lc, hi_corr=Uc, se_lo_boot=sL, se_hi_boot=sU, se_tabla=se_tabla,
                          ic_corr_lo=lo_ - c * sL, ic_corr_hi=hi_ + c * sU, c_im=c, paises_orden_no_claro=nsw))


def cobertura(F, verdad, R=400, B=400):
    """Monte Carlo: con (ΔLB_c, ΔUB_c) verdaderos dados, frecuencia con que el intervalo del sesgo corregido
    y el de la tabla (sin corregir, EE máximo) cubren θL y θU."""
    C = len(F); Vs = [f['V'] for f in F]
    tL, tU = verdad.min(1).mean(), verdad.max(1).mean()
    se_tabla = max(np.sqrt(sum(v[0, 0] for v in Vs)), np.sqrt(sum(v[1, 1] for v in Vs))) / C
    th = np.array([np.sqrt(v[0, 0] + v[1, 1] - 2 * v[0, 1]) for v in Vs])
    ok = np.zeros((4, 2))
    for _ in range(R):
        m = np.stack([rng.multivariate_normal(verdad[i], Vs[i]) for i in range(C)])
        Lp, Up = m.min(1).mean(), m.max(1).mean()
        dr = np.stack([rng.multivariate_normal(m[i], Vs[i], size=B) for i in range(C)], axis=1)
        Lb, Ub = dr.min(2).mean(1), dr.max(2).mean(1)
        Lc, Uc = 2 * Lp - Lb.mean(), 2 * Up - Ub.mean(); sL, sU = Lb.std(ddof=1), Ub.std(ddof=1)
        c1 = c_im(max(Up - Lp, 0), se_tabla); c2 = c_im(max(Uc - Lc, 0), max(sL, sU))
        ints = [(Lp - c1 * se_tabla, Up + c1 * se_tabla), (Lc - c2 * sL, Uc + c2 * sU),
                (Lc - 1.96 * sL, Uc + 1.96 * sU), (Lp - c1 * sL, Up + c1 * sU)]
        for k, (a, b) in enumerate(ints):
            ok[k] += [a <= tL <= b, a <= tU <= b]
    return tL, tU, ok / R


if __name__ == '__main__':
    com, pro = [], []
    for stat in STATS:
        for base in [2015, 2022]:
            F = por_pais(stat, base)
            # comprobación: los EE de Rubin reproducen los de S7
            s7 = S7[S7.base_cycle == base].set_index('country')
            err = max(abs(np.sqrt(f['V'][0, 0]) - s7.loc[f['country'], f'{stat}_dLB_se']) for f in F)
            print(stat, base, 'máx. diferencia con el EE de S7:', round(err, 4))
            comun(F, 'common', stat, base, com)
            comun(F, 'same trimmed tail', stat, base, com, cola=True)
            comun(F, 'trimmed sex unchanged', stat, base, com, sel=lambda f: f['girls_base'] == f['girls_2025'])
            propio(F, stat, base, pro)
    A = pd.DataFrame(com); P = pd.DataFrame(pro)
    A.to_csv(os.path.join(OUT, 'eer_v18_inferencia_comun.csv'), index=False)
    P.to_csv(os.path.join(OUT, 'eer_v18_inferencia_propia.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40)
    print(A[['fila', 'stat', 'base', 'n', 'lo', 'hi', 'ancho', 'sd_ancho', 'rho', 'p_inversion', 'im_lo', 'im_hi', 'c_im',
             'stoye_lo', 'stoye_hi', 'stoye0_lo', 'stoye0_hi']].round(2).to_string())
    print(P.round(2).to_string())
    # cobertura (media, 2015-2025): verdad = estimaciones; y verdad = las dos cotas iguales en cada país (anchura nula)
    F = por_pais('mean', 2015); m = np.array([[f['dLB'], f['dUB']] for f in F])
    for nombre, v in [('verdad = estimada', m), ('verdad = cambios iguales', np.repeat(m.mean(1, keepdims=True), 2, 1)),
                      ('verdad = mitad de la separación', m.mean(1, keepdims=True) + (m - m.mean(1, keepdims=True)) / 2)]:
        tL, tU, ok = cobertura(F, v)
        print(nombre, 'θL, θU =', round(tL, 2), round(tU, 2))
        for k, et in enumerate(['tabla (sin corregir, EE máx.)', 'corregido, IM', 'corregido, 1,96', 'sin corregir, EE bootstrap']):
            print('   ', et, 'cobertura θL, θU:', ok[k].round(3))
