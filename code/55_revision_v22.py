#!/usr/bin/env python3
"""Revisión de la v22: inferencia de la fila «country-specific, bias-corrected» de la Tabla 5, a partir de S13.

(A) Errores estándar de los extremos CORREGIDOS: bootstrap paramétrico (normales bivariantes por país, independientes
    entre países) en el que cada extracción vuelve a estimar la corrección de Clark con sus propios cambios, de modo
    que el EE incluye la variabilidad de la propia corrección (en 53, el EE era el del mínimo medio sin corregir).
(B) Cobertura del intervalo resultante por simulación, para la media, el P10 y el P90 y las dos bases, con tres
    configuraciones verdaderas (las estimaciones; ΔLB = ΔUB en cada país; mitad de la separación).
Salidas: salidas/eer_v22_corregido_ee.csv y salidas/eer_v22_corregido_cobertura.csv.
"""
import os, importlib.util, numpy as np, pandas as pd
from scipy.stats import norm
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('m53', os.path.join(BASE, '53_revision_v18.py')); m53 = importlib.util.module_from_spec(sp)
sp.loader.exec_module(m53)
rng = np.random.default_rng(20261101)


def corregidos(x, th):
    """x: (..., C, 2) cambios (ΔLB, ΔUB); th: (C,) DT de su diferencia. Devuelve las medias entre países del mínimo y
    del máximo corregidos, 2·min − E[min] y 2·max − E[max], con E[·] de Clark evaluada en x."""
    a, b = x[..., 0], x[..., 1]
    emin = m53.emin(a, b, th); emax = -m53.emin(-a, -b, th)
    return (2 * np.minimum(a, b) - emin).mean(-1), (2 * np.maximum(a, b) - emax).mean(-1)


def sorteo(m, L, n):
    """n extracciones de N(m_c, V_c) por país; L: (C, 2, 2) factores de Cholesky."""
    z = rng.standard_normal((n, len(m), 2))
    return m + np.einsum('cij,ncj->nci', L, z)


def intervalo(lo, hi, sL, sU):
    lo_, hi_ = min(lo, hi), max(lo, hi)
    c = m53.c_im(max(hi_ - lo_, 0), max(sL, sU))
    return lo_ - c * sL, hi_ + c * sU


if __name__ == '__main__':
    filas, cob = [], []
    for stat in ['mean', 'p10', 'p90']:
        for base in [2015, 2022]:
            F = m53.por_pais(stat, base)
            m = np.array([[f['dLB'], f['dUB']] for f in F]); V = np.array([f['V'] for f in F]); L = np.linalg.cholesky(V)
            th = np.sqrt(V[:, 0, 0] + V[:, 1, 1] - 2 * V[:, 0, 1])
            Lc, Uc = corregidos(m, th)
            d = sorteo(m, L, 20000)
            Ls, Us = corregidos(d, th)                      # corrección recalculada en cada extracción
            sL, sU = Ls.std(ddof=1), Us.std(ddof=1)
            Lp, Up = np.minimum(d[..., 0], d[..., 1]).mean(-1), np.maximum(d[..., 0], d[..., 1]).mean(-1)
            s53L, s53U = Lp.std(ddof=1), Up.std(ddof=1)      # el EE de 53 (sin recalcular la corrección)
            i53 = intervalo(Lc, Uc, s53L, s53U); inv = intervalo(Lc, Uc, sL, sU)
            filas.append(dict(stat=stat, base=base, lo_corr=Lc, hi_corr=Uc, se53_lo=s53L, se53_hi=s53U, se_lo=sL, se_hi=sU,
                              ic53_lo=i53[0], ic53_hi=i53[1], ic_lo=inv[0], ic_hi=inv[1]))
            # (B) cobertura
            mid = m.mean(1, keepdims=True)
            for nombre, v in [('estimates', m), ('equal changes', np.repeat(mid, 2, 1)), ('half separation', mid + (m - mid) / 2)]:
                tL, tU = np.minimum(v[:, 0], v[:, 1]).mean(), np.maximum(v[:, 0], v[:, 1]).mean()
                R, B = 1000, 400; ok = np.zeros(2); okp = 0
                for _ in range(R):
                    x = sorteo(v, L, 1)[0]
                    lo, hi = corregidos(x, th)
                    bs = sorteo(x, L, B); bl, bh = corregidos(bs, th)
                    a, b = intervalo(lo, hi, bl.std(ddof=1), bh.std(ddof=1))
                    ok += [a <= tL <= b, a <= tU <= b]; okp += (a <= tL) and (tU <= b)
                cob.append(dict(stat=stat, base=base, truth=nombre, theta_L=tL, theta_U=tU, cover_L=ok[0] / R, cover_U=ok[1] / R, cover_both=okp / R))
            print(stat, base, 'hecho', flush=True)
    A = pd.DataFrame(filas); C = pd.DataFrame(cob)
    A.to_csv(os.path.join(OUT, 'eer_v22_corregido_ee.csv'), index=False); C.to_csv(os.path.join(OUT, 'eer_v22_corregido_cobertura.csv'), index=False)
    pd.set_option('display.width', 220)
    print(A.round(2).to_string(index=False)); print(C.round(3).to_string(index=False))
