#!/usr/bin/env python3
"""Respuesta a la séptima revisión externa (versión de envío v7, 21-oct-2026).
 (A) Tabla 5: países que cambian de sexo recortado, en qué sentido, y qué diferencias de cotas promedia la fila
     «misma cola recortada» en cada uno; filas de la Tabla 5 en los 25 países del panel con codificación binaria.
 (B) Error de s: componente propio frente a EE combinado en cuadratura (b, brechas corregidas y sus cambios).
 (C) Tabla 4, 2025: cota «por debajo de la mediana» con la mediana de cada sexo y con suelo en el mínimo observado.
 (D) Desplazamiento continuo 2015-2022 con un índice sin libros en casa (PAREDINT y HISEI, media de los dos
     tipificados en el país), y el mismo índice en 2025; muestra completa, 10 VP + 80 BRR-Fay.
 (E) Países europeos con datos de Eurostat en cada ola.
Uso: 34_revision_v7.py <letras>
"""
import os, sys, numpy as np, pandas as pd, importlib.util, warnings, pyreadstat
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(BASE); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
s23 = mod('s23', '23_cotas_peor_caso.py'); s33 = mod('s33', '33_revision_v6.py')
OLAS = ['2015', '2018', '2022', '2025']
BINARIOS_NO = ['AUS', 'BEL', 'CAN', 'CHL', 'COL', 'DNK', 'DEU', 'ISL', 'IRL', 'NLD', 'NZL', 'ESP']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)


def parte_a():
    A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str); A = A[A.dom == 'MATH']
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in OLAS]); A = A[A.CNT.isin(panel)]
    filas = []
    for par in ['lee', 'lee_p10', 'lee_p90']:
        x = A.copy(); chicas = x.t_lee >= 0
        x['abajo'] = np.where(chicas, x[par + '_lo'], x[par + '_hi']); x['arriba'] = np.where(chicas, x[par + '_hi'], x[par + '_lo'])
        x['abajo_ee'] = np.where(chicas, x[par + '_lo_ee'], x[par + '_hi_ee']); x['arriba_ee'] = np.where(chicas, x[par + '_hi_ee'], x[par + '_lo_ee'])
        x['lo'], x['hi'], x['lo_ee'], x['hi_ee'] = x[par + '_lo'], x[par + '_hi'], x[par + '_lo_ee'], x[par + '_hi_ee']
        W = x.pivot(index='CNT', columns='ola')
        for base in ['2015', '2022']:
            g0, g1 = W[('t_lee', base)] >= 0, W[('t_lee', '2025')] >= 0
            cf, fc = g0 & ~g1, ~g0 & g1            # chicas→chicos, chicos→chicas
            if par == 'lee':
                print(base, '→ 2025: chicas recortadas → chicos', int(cf.sum()), list(W.index[cf]), '| chicos → chicas', int(fc.sum()), list(W.index[fc]))
                for nom, sel in [('chicas→chicos', cf), ('chicos→chicas', fc)]:
                    V = W[sel]
                    if len(V) == 0: continue
                    ab = V[('abajo', '2025')] - V[('abajo', base)]; ar = V[('arriba', '2025')] - V[('arriba', base)]
                    lo = V[('lo', '2025')] - V[('lo', base)]; hi = V[('hi', '2025')] - V[('hi', base)]
                    print('   ', nom, 'media cambio cola de abajo', round(ab.mean(), 1), 'cola de arriba', round(ar.mean(), 1),
                          '| ΔLB', round(lo.mean(), 1), 'ΔUB', round(hi.mean(), 1))
            for grupo, sel in [('binarios', ~W.index.isin(BINARIOS_NO)), ('binarios_sin_cambio', ~W.index.isin(BINARIOS_NO) & (g0 == g1))]:
                V = W[sel]; n = len(V)
                def tramo(a, b):
                    da = V[(a, '2025')] - V[(a, base)]; db = V[(b, '2025')] - V[(b, base)]
                    sa = np.sqrt((V[(a + '_ee', '2025')] ** 2 + V[(a + '_ee', base)] ** 2).sum()) / n
                    sb = np.sqrt((V[(b + '_ee', '2025')] ** 2 + V[(b + '_ee', base)] ** 2).sum()) / n
                    return da, db, sa, sb
                for sel_nom, (a, b) in [('comun', ('lo', 'hi')), ('misma_cola', ('abajo', 'arriba'))]:
                    da, db, sa, sb = tramo(a, b)
                    lo, hi, slo, shi = (da.mean(), db.mean(), sa, sb) if da.mean() <= db.mean() else (db.mean(), da.mean(), sb, sa)
                    c = s33.c_im(hi - lo, max(slo, shi))
                    filas.append({'medida': par, 'base': base, 'grupo': grupo, 'sel': sel_nom, 'n': n, 'lo': lo, 'hi': hi,
                                  'z_lo': lo / slo, 'z_hi': hi / shi, 'ic_lo': lo - c * slo, 'ic_hi': hi + c * shi})
                da, db, sa, sb = tramo('lo', 'hi'); lo, hi = np.minimum(da, db).mean(), np.maximum(da, db).mean(); sm = max(sa, sb)
                c = s33.c_im(hi - lo, sm)
                filas.append({'medida': par, 'base': base, 'grupo': grupo, 'sel': 'pais', 'n': n, 'lo': lo, 'hi': hi,
                              'z_lo': lo / sm, 'z_hi': hi / sm, 'ic_lo': lo - c * sm, 'ic_hi': hi + c * sm})
                lo = (V[('lo', '2025')] - V[('hi', base)]); hi = (V[('hi', '2025')] - V[('lo', base)])
                slo = np.sqrt((V[('lo_ee', '2025')] ** 2 + V[('hi_ee', base)] ** 2).sum()) / n
                shi = np.sqrt((V[('hi_ee', '2025')] ** 2 + V[('lo_ee', base)] ** 2).sum()) / n
                c = s33.c_im(hi.mean() - lo.mean(), max(slo, shi))
                filas.append({'medida': par, 'base': base, 'grupo': grupo, 'sel': 'libre', 'n': n, 'lo': lo.mean(), 'hi': hi.mean(),
                              'z_lo': lo.mean() / slo, 'z_hi': hi.mean() / shi, 'ic_lo': lo.mean() - c * slo, 'ic_hi': hi.mean() + c * shi})
    F = pd.DataFrame(filas); F.to_csv(os.path.join(OUT, 'eer_v7_lee_binarios.csv'), index=False)
    print(F.round(2).to_string(index=False))


def parte_b():
    A = pd.read_csv(os.path.join(OUT, 'eer_v6_incert_s.csv')); A['ola'] = A.ola.astype(str)
    x = A[(A.ola == '2025') & (A.U >= .03)]; sb = np.sqrt((x.d_b ** 2).sum()) / len(x) * 100
    print('b 2025: componente de s', round(sb, 2), 'pp; EE combinado', round(np.hypot(1.58, sb), 2), 'desde 1,58')
    x = A[A.ola == '2025']
    base = {'p25': 9.1 / 15.6, 'p10': 7.2 / 9.0, 'p10s': 7.8 / 9.2}           # EE de la Tabla 3
    for k, se in base.items():
        a = np.sqrt((x['d_' + k] ** 2).sum()) / len(x); print('brecha corregida 2025', k, 'componente', round(a, 2), 'EE', round(se, 2), '→', round(np.hypot(se, a), 2))
    panel = set(A[A.ola == '2015'].CNT) & set(A[A.ola == '2025'].CNT); y = A[A.CNT.isin(panel)]
    base = {'p25': 3.9 / 4.7, 'p10': 3.6 / 3.2, 'p10s': 3.9 / 3.3}           # EE de los cambios (Tabla 2)
    for k, se in base.items():
        v = y.pivot(index='CNT', columns='ola', values='d_' + k); a = np.sqrt((v['2015'] ** 2 + v['2025'] ** 2).sum()) / len(v)
        print('cambio 2015-2025', k, 'componente', round(a, 2), 'EE', round(se, 2), '→', round(np.hypot(se, a), 2))


def fmono(y, w, ch, N, s):
    Wc, Wf = w[ch].sum(), w[~ch].sum(); Uc, Uf = max(N * s - Wc, 0), max(N * (1 - s) - Wf, 0)
    Mc, Mf = np.average(y[ch], weights=w[ch]), np.average(y[~ch], weights=w[~ch])
    pob = lambda sc, sf: (Mc * Wc + sc * Uc) / (Wc + Uc) - (Mf * Wf + sf * Uf) / (Wf + Uf)
    p1, p50, mn = e.wq(y, w, .01), e.wq(y, w, .5), y.min()
    m50, f50 = e.wq(y[ch], w[ch], .5), e.wq(y[~ch], w[~ch], .5)
    return np.array([pob(p1, p50), pob(p50, p1), pob(p1, f50), pob(m50, p1), pob(mn, p50), pob(p50, mn)])


def parte_c():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    nom = ['comun_lo', 'comun_hi', 'propia_lo', 'propia_hi', 'min_lo', 'min_hi']
    for c in e.OCDE:
        pp = P[P.CNT == c]; s = d[d.CNT == c].reset_index(drop=True)
        if len(pp) == 0 or len(s) == 0: continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
        for dom in ['MATH', 'READ', 'SCIE', 'CMPS']:
            Y = s[[f'PV{i}{dom}' for i in range(1, 11)]].values.astype(float)
            est, ee, _ = e.rubin(np.array([fmono(Y[:, i], w0, ch, N, sh) for i in range(10)]),
                                 np.array([fmono(Y[:, 0], R[:, j], ch, N, sh) for j in range(80)]))
            r = {'CNT': c, 'dom': dom}
            for k, a, b in zip(nom, est, ee): r[k], r[k + '_ee'] = a, b
            filas.append(r)
    C = pd.DataFrame(filas); C.to_csv(os.path.join(OUT, 'eer_v7_mediana_sexo.csv'), index=False)
    for dom, x in C.groupby('dom'):
        print(dom, ' '.join(f"{k} {x[k].mean():.1f}" for k in nom), '| z hi propia', round(x.propia_hi.mean() / (np.sqrt((x.propia_hi_ee ** 2).sum()) / len(x)), 1))


SAV = {'2015': os.path.join(RAIZ, 'PISA_SERIE', 'bruto', 'CY6_MS_CMB_STU_QQQ.sav'),
       '2018': os.path.join(RAIZ, 'PISA2018', 'STU', 'CY07_MSU_STU_QQQ.sav'),
       '2022': os.path.join(RAIZ, 'PISA2022', 'CY08MSP_STU_QQQ.SAV')}


def indice(s, w):
    """Media de PAREDINT y HISEI tipificados en el país (la que haya si falta una), tipificada otra vez."""
    z = np.column_stack([e.zstd(s[k].values.astype(float), w) for k in ['PAREDINT', 'HISEI']])
    v = np.nanmean(z, 1); return e.zstd(v, w)


def parte_d():
    filas = []
    for ola in OLAS:
        if ola == '2025':
            d = pd.read_pickle(os.path.join(OUT, 'eer_2025.pkl'))
            if 'PAREDINT' not in d.columns: print('2025: sin PAREDINT en eer_2025.pkl', list(d.columns)[:20]); continue
        else:
            d = pd.read_pickle(os.path.join(OUT, f'eer_{ola}.pkl'))
            nm = {'PARED': 'PAREDINT', 'hisei': 'HISEI'} if ola == '2015' else {}
            x, _ = pyreadstat.read_sav(SAV[ola], usecols=['CNT', 'CNTSTUID', 'ST004D01T', 'W_FSTUWT'] + (list(nm) or ['PAREDINT', 'HISEI']))
            x = x.rename(columns=nm)
            x = x[x.CNT.isin(e.OCDE) & x.ST004D01T.isin([1, 2])].reset_index(drop=True)
            if len(x) != len(d) or not np.allclose(x.W_FSTUWT.values, d.W_FSTUWT.values, rtol=1e-5):
                print(ola, 'no casan las filas', len(x), len(d)); continue
            for k in ['PAREDINT', 'HISEI']:
                v = x[k].values.astype(float); v[v >= 95] = np.nan
                d[k] = v
        for c in e.OCDE:
            s = d[d.CNT == c].reset_index(drop=True)
            if len(s) == 0 or s.ESCS.notna().sum() < 1000 or s.PAREDINT.notna().sum() < 1000: continue
            w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = (s.MALE.values == 1).astype(float)
            zi = indice(s, w0); ze = e.zstd(s.ESCS.values.astype(float), w0)
            okb = ~np.isnan(zi) & ~np.isnan(ze)
            def f(Y, w):
                out = []
                for di in range(3):
                    y = Y[:, di]
                    for z in (ze, zi):
                        X = np.column_stack([np.ones(okb.sum()), ch[okb], z[okb], ch[okb] * z[okb]])
                        out.append(-e.wls(X, y[okb], w[okb])[3])
                return np.array(out)
            P = [s[[e.PV[dd][i] for dd in e.DOM]].values.astype(float) for i in range(10)]
            est, ee, _ = e.rubin(np.array([f(P[i], w0) for i in range(10)]), np.array([f(P[0], R[:, j]) for j in range(80)]))
            r = {'ola': ola, 'CNT': c}; i = 0
            for dom in e.DOM:
                for k in ['escs', 'sinlibros']:
                    r[f'{dom}_{k}'], r[f'{dom}_{k}_ee'] = est[i], ee[i]; i += 1
            if ola == '2018' and c == 'ESP': r['READ_escs'] = r['READ_sinlibros'] = np.nan
            filas.append(r)
        print(ola, flush=True); del d
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v7_sin_libros.csv'), index=False)
    for ola, x in T.groupby('ola'):
        lin = [ola, len(x)]
        for dom in e.DOM:
            for k in ['escs', 'sinlibros']:
                v = x[[f'{dom}_{k}', f'{dom}_{k}_ee']].dropna(); m = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
                lin.append(f'{dom} {k} {m:.2f} (z {m / se:.1f})')
        print(' | '.join(map(str, lin)))


def parte_e():
    S = pd.read_csv(os.path.join(OUT, 'eer_v4_eurostat_s.csv'))
    print(S.dropna(subset=['s_eu']).groupby('ola').CNT.nunique())


if __name__ == '__main__':
    for p in (sys.argv[1] if len(sys.argv) > 1 else 'abcde'):
        print(f'===== parte {p}', flush=True); globals()['parte_' + p]()
