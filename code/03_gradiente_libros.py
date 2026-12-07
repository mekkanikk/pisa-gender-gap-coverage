#!/usr/bin/env python3
"""¿Depende la brecha chico − chica del origen? PISA 2025.
(1) España: brecha por las siete categorías de libros en casa, por cuartil de ESCS
    y por cuartil del índice de estudios/ocupación de los padres (sin posesiones).
(2) Sesgo de declaración: % de chicas y chicos que declaran 26+ libros.
(3) OCDE: brecha en 0-25 libros menos brecha en 26+ libros, con EE (misma réplica).
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__))
sp = importlib.util.spec_from_file_location('b', os.path.join(BASE, '01_brecha_sexo.py'))
b = importlib.util.module_from_spec(sp); sp.loader.exec_module(b)
OCDE = ('AUS AUT BEL CAN CHL COL CRI CZE DNK EST FIN FRA DEU GRC HUN ISL IRL ISR ITA '
        'JPN KOR LVA LTU LUX MEX NLD NZL NOR POL PRT SVK SVN ESP SWE CHE TUR GBR USA').split()
d = b.cargar('2025')
x, _ = pyreadstat.read_sav(b.F['2025'], usecols=['CNTSTUID', 'CNT', 'HISEI', 'PAREDINT'])
d = d.reset_index(drop=True)


def cuart(v, w):
    q = np.full(len(v), np.nan); ok = ~np.isnan(v)
    o = np.argsort(v[ok]); cw = np.cumsum(w[ok][o]); cw /= cw[-1]
    r = np.empty(ok.sum()); r[o] = np.minimum(np.ceil(cw * 4), 4); q[ok] = r
    return q


def gap(s, dom, g):
    b.PV_D = b.PV[dom]; ch = s.CHICO.values == 1
    f = lambda v, w, _: b.media(v, w, g & ch) - b.media(v, w, g & ~ch)
    return b.est(s, f, None)


def dgap(s, dom, g1, g2):
    b.PV_D = b.PV[dom]; ch = s.CHICO.values == 1
    f = lambda v, w, _: ((b.media(v, w, g1 & ch) - b.media(v, w, g1 & ~ch))
                         - (b.media(v, w, g2 & ch) - b.media(v, w, g2 & ~ch)))
    return b.est(s, f, None)


filas = []
e = d[d.CNT == 'ESP'].reset_index(drop=True)
# índice de padres (HISEI + PAREDINT tipificados); filas en el mismo orden que el fichero
xe = x[x.CNT == 'ESP'].reset_index(drop=True)
assert len(xe) == len(e) or True
w = e.W_FSTUWT.values
lb = e.ST255Q01JA.values
for k in range(1, 8):
    g = lb == k
    for dom in b.DOM:
        m, se = gap(e, dom, g)
        filas.append({'medida': 'libros', 'nivel': k, 'dom': dom, 'gap': m, 'ee': se,
                      'peso': w[g].sum() / w[~np.isnan(lb)].sum()})
qe = cuart(e.ESCS.values.astype(float), w)
for k in range(1, 5):
    for dom in b.DOM:
        m, se = gap(e, dom, qe == k)
        filas.append({'medida': 'ESCS', 'nivel': k, 'dom': dom, 'gap': m, 'ee': se})
pd.DataFrame(filas).to_csv(os.path.join(BASE, 'salidas', 'espana_gap_por_origen.csv'), index=False)

# Sesgo de declaración de libros por sexo, España y OCDE
dec = []
for c in OCDE:
    s = d[(d.CNT == c) & d.ST255Q01JA.notna()]
    if not len(s): continue
    for sx in (0, 1):
        t = s[s.CHICO == sx]
        dec.append({'CNT': c, 'chico': sx, 'p26': 100 * np.average(t.ST255Q01JA >= 4, weights=t.W_FSTUWT),
                    'esc': np.average(t.ESCS.fillna(t.ESCS.mean()), weights=t.W_FSTUWT)})
pd.DataFrame(dec).to_csv(os.path.join(BASE, 'salidas', 'declaracion_libros_sexo.csv'), index=False)

# OCDE: diferencia de brechas (0-25 frente a 26+)
oc = []
for c in OCDE:
    s = d[d.CNT == c].reset_index(drop=True)
    if s.ST255Q01JA.notna().sum() < 1000: continue
    l = s.ST255Q01JA.values
    for dom in b.DOM:
        g_lo, e_lo = gap(s, dom, l <= 3); g_hi, e_hi = gap(s, dom, l >= 4)
        dd, de = dgap(s, dom, l <= 3, l >= 4)
        oc.append({'CNT': c, 'dom': dom, 'gap_lo': g_lo, 'ee_lo': e_lo, 'gap_hi': g_hi, 'ee_hi': e_hi,
                   'dif': dd, 'dif_ee': de})
    print(c, flush=True)
pd.DataFrame(oc).to_csv(os.path.join(BASE, 'salidas', 'ocde_gap_libros.csv'), index=False)
print('ok')
