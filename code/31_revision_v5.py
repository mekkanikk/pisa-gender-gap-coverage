#!/usr/bin/env python3
"""Respuesta a la quinta revisión externa (versión de envío v5, 20-oct-2026).
 (A) Formas de una hora (UH) en cada ola y descomposición muestra completa → formas de dos horas → evaluados
     (matemáticas: media, P10, P90 y P90 en DT); P10 del propio sexo entre evaluados; corrección por cobertura
     y Lee entre evaluados con los pesos reescalados a los totales de las formas de dos horas (las UH pasan a
     no cubiertas) frente a los totales de la muestra completa (v5).
 (C) Tabla 7 con U_c y U_f recalculados en cada réplica.
 (D) ESCS sin dato por sexo, cuota de chicos en Q1-Q4 y entre los que no tienen ESCS; a_c implícito con
     los que no tienen ESCS repartidos dentro de su sexo o todos los chicos sin ESCS en el Q1.
 (E) b en las réplicas de los país-ola retenidos; EE de la media de b con réplicas recortadas a [0, 1];
     efecto del sexo sin dato (absorbido en U) sobre b.
 (F) Tabla 5 con errores típicos e intervalos de Imbens-Manski para cada fila.
 (G) Efectos fijos de centro en la muestra completa para CMPS (hueco de la Tabla 6).
 (H) Cuña de imputación en el P10: brecha entre los que NO hicieron matemáticas según los dominios que sí hicieron.
 (J) Descomposición de la corrección con el P10 del país: (1 − π_f)·brecha y (π_f − π_c)(ȳ_c − q).
 (K) Mediana (P50) de la brecha entre evaluados en 2025, cuatro dominios, 38 países.
Uso: 31_revision_v5.py <letras>, p. ej. 31_revision_v5.py acd
"""
import os, sys, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py'); s23 = mod('s23', '23_cotas_peor_caso.py')
OLAS = ['2015', '2018', '2022', '2025']
pd.set_option('display.width', 250); pd.set_option('display.max_columns', 40); pd.set_option('display.max_rows', 200)


def datos(ola):
    """Alumnos de la ola con BOOKID y n.º de ítems de matemáticas (2015-2022) o formas (2025)."""
    if ola == '2025':
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); d['ev'] = d.BOOKID.isin(s21.FORMAS['MATH'])
    else:
        d = pd.read_pickle(os.path.join(OUT, f'eer_{ola}.pkl')); C = pd.read_pickle(os.path.join(OUT, f'cog_{ola}.pkl'))
        d['BOOKID'] = C.BOOKID; d['ev'] = (C.MATH > 0) & (C.BOOKID < 99)
        for k in ['READ', 'SCIE']: d['cog_' + k] = C[k]
    d['dos'] = d.BOOKID < 99
    return d


def agrega(A, claves, medidas, panel=None):
    lin = []
    for k_, S in A.groupby(claves):
        if panel is not None: S = S[S.CNT.isin(panel)]
        r = dict(zip(claves, k_ if isinstance(k_, tuple) else (k_,))); r['n'] = len(S)
        for m in medidas:
            v = S[[m, m + '_ee']].dropna(); r[m] = v[m].mean(); r['z_' + m] = r[m] / (np.sqrt((v[m + '_ee'] ** 2).sum()) / len(v))
        lin.append(r)
    return pd.DataFrame(lin)


def cambio(A, medidas, panel, base='2015', fin='2025', claves=('muestra',)):
    lin = []
    for k_, S in A[A.CNT.isin(panel)].groupby(list(claves)):
        r = dict(zip(claves, k_ if isinstance(k_, tuple) else (k_,)))
        for m in medidas:
            x = S.pivot(index='CNT', columns='ola', values=m); se = S.pivot(index='CNT', columns='ola', values=m + '_ee')
            dd = (x[fin] - x[base]).dropna(); s_ = np.sqrt((se[fin] ** 2 + se[base] ** 2)[dd.index].sum()) / len(dd)
            r[m] = dd.mean(); r['z_' + m] = dd.mean() / s_
        lin.append(r)
    return pd.DataFrame(lin)


# ---------------------------------------------------------------- (A)
def est4(y, w, ch):
    sd = lambda m: np.sqrt(np.average((y[m] - np.average(y[m], weights=w[m])) ** 2, weights=w[m]))
    p90 = e.wq(y[ch], w[ch], .9) - e.wq(y[~ch], w[~ch], .9)
    return [np.average(y[ch], weights=w[ch]) - np.average(y[~ch], weights=w[~ch]),
            e.wq(y[ch], w[ch], .1) - e.wq(y[~ch], w[~ch], .1), p90, p90 / np.sqrt((sd(ch) ** 2 + sd(~ch) ** 2) / 2)]


def reesc(w, ch, Tm, Tf):
    wr = w.copy(); wr[ch] *= Tm / w[ch].sum(); wr[~ch] *= Tf / w[~ch].sum(); return wr


def fev(y, w, ch, Tfull, Tdos, N, s, lee):
    """Evaluados: 4 medidas + corrección (P25, P10, P10 sexo) y Lee con reescalado a totales completos y de dos horas."""
    out = est4(y, w, ch)
    for T in (Tfull, Tdos):
        wr = reesc(w, ch, *T); out += list(s21.corr(y, wr, ch, N, s)[1:4])
        if lee: out += list(s23.f(y, wr, ch, N, s)[4:6])
    return np.array(out)


def parte_a():
    P = s21.poblacion(); filas = []; uh = []
    for ola in OLAS:
        d = datos(ola)
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s0 = d[d.CNT == c]
            if len(pp) == 0 or len(s0) == 0 or c == 'LUX': continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
            W0 = s0.W_FSTUWT.values.astype(float); R0 = s0[e.RW].values.astype(float); ch0 = s0.MALE.values == 1
            Y0 = s0[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)
            dos, ev = s0.dos.values, s0.ev.values; u = ~dos
            uh.append({'ola': ola, 'CNT': c, 'peso_uh': W0[u].sum() / W0.sum(),
                       'chicos_uh': np.average(ch0[u], weights=W0[u]) if u.any() else np.nan,
                       'dif_math_uh': (np.average(Y0[u].mean(1), weights=W0[u]) - np.average(Y0[dos].mean(1), weights=W0[dos])) if u.any() else np.nan})
            tot = lambda w, sel: (w[sel & ch0].sum(), w[sel & ~ch0].sum())
            todo = np.ones(len(s0), bool); lee = ola == '2025'
            for mu, sel in [('todos', todo), ('dos_horas', dos), ('evaluados', ev)]:
                w, R, ch, Y = W0[sel], R0[sel], ch0[sel], Y0[sel]
                if mu == 'evaluados':
                    g = lambda y, w_, Wfull: fev(y, w_, ch, tot(Wfull, todo), tot(Wfull, dos), N, sh, lee)
                    pts = np.array([g(Y[:, i], w, W0) for i in range(10)])
                    reps = np.array([g(Y[:, 0], R[:, j], R0[:, j]) for j in range(80)])
                else:
                    pts = np.array([est4(Y[:, i], w, ch) for i in range(10)]); reps = np.array([est4(Y[:, 0], R[:, j], ch) for j in range(80)])
                est, ee, _ = e.rubin(pts, reps)
                nom = ['media', 'p10', 'p90', 'p90_dt']
                if mu == 'evaluados':
                    for t_ in ('full', 'dos'):
                        nom += [f'c25_{t_}', f'c10_{t_}', f'c10s_{t_}'] + ([f'lee_lo_{t_}', f'lee_hi_{t_}'] if lee else [])
                r = {'ola': ola, 'CNT': c, 'muestra': mu}
                for k, a, b in zip(nom, est, ee): r[k], r[k + '_ee'] = a, b
                filas.append(r)
        print(ola, flush=True)
    A = pd.DataFrame(filas); A.to_csv(os.path.join(OUT, 'eer_v5_uh_descomp_paises.csv'), index=False)
    U = pd.DataFrame(uh); U.to_csv(os.path.join(OUT, 'eer_v5_uh_olas.csv'), index=False)
    print(U.groupby('ola').agg(peso_uh=('peso_uh', 'mean'), paises=('peso_uh', lambda x: int((x > 0).sum())),
                               chicos_uh=('chicos_uh', 'mean'), dif_math_uh=('dif_math_uh', 'mean')).round(3))
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in OLAS])
    med = [m for m in A.columns if m not in ('ola', 'CNT', 'muestra') and not m.endswith('_ee')]
    L = agrega(A, ['muestra', 'ola'], med, panel); L.to_csv(os.path.join(OUT, 'eer_v5_uh_descomp_resumen.csv'), index=False)
    print(L[['muestra', 'ola', 'n', 'media', 'p10', 'p90', 'p90_dt']].round(3).to_string(index=False))
    ev = L[L.muestra == 'evaluados']
    print(ev[['ola', 'c25_full', 'c10_full', 'c10s_full', 'c25_dos', 'c10_dos', 'c10s_dos']].round(2).to_string(index=False))
    print(ev[ev.ola == '2025'][['lee_lo_full', 'lee_hi_full', 'lee_lo_dos', 'lee_hi_dos']].round(2).to_string(index=False))
    for base in ['2015', '2022']:
        Cm = cambio(A, ['media', 'p10', 'p90', 'p90_dt'], panel, base); print('cambio', base, '→ 2025'); print(Cm.round(3).to_string(index=False))
    Ce = cambio(A[A.muestra == 'evaluados'], ['c25_full', 'c10_full', 'c10s_full', 'c25_dos', 'c10_dos', 'c10s_dos'], panel)
    print('evaluados, corregidas 2015-2025'); print(Ce.round(2).to_string(index=False))
    Ce = cambio(A[A.muestra == 'evaluados'], ['c25_full', 'c10_full', 'c10s_full', 'c25_dos', 'c10_dos', 'c10s_dos'], panel, '2022')
    print('evaluados, corregidas 2022-2025'); print(Ce.round(2).to_string(index=False))
    # 2025, 38 países (Lee y corrección transversal entre evaluados)
    print('2025, todos los países:'); print(agrega(A[(A.ola == '2025') & (A.muestra == 'evaluados')], ['ola'],
          ['media', 'c25_full', 'c10_full', 'c10s_full', 'c25_dos', 'c10_dos', 'c10s_dos', 'lee_lo_full', 'lee_hi_full', 'lee_lo_dos', 'lee_hi_dos']).round(2).T.to_string())


# ---------------------------------------------------------------- (C)
PARES = [(0.25, 0.25), (0.40, 0.40), (0.35, 0.25), (0.45, 0.35), (0.55, 0.45)]


def parte_c():
    P = s21.poblacion(); P = P[P.ola == '2025']
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); filas = []
    Nc = pd.read_csv(os.path.join(OUT, 'eer_no_cubiertos_sexo.csv')).set_index('CNT')
    for c in Nc.index:
        pp = P[P.CNT == c]; sa = d[d.CNT == c]
        if len(pp) == 0 or sa.PV1CMPS.isna().all(): continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
        Wa = np.column_stack([sa.W_FSTUWT.values] + [sa[k].values for k in e.RW]).astype(float); cha = sa.MALE.values == 1
        Wm, Wf = Wa[cha].sum(0), Wa[~cha].sum(0); Wt = Wm + Wf
        Ucr, Ufr = np.maximum(N * sh - Wm, 0) / Wt, np.maximum(N * (1 - sh) - Wf, 0) / Wt     # por unidad de peso cubierto
        U, b = Nc.loc[c, 'U'], float(np.clip(Nc.loc[c, 'b_real'], 0, 1))
        s = sa[sa.ESCS.notna()].reset_index(drop=True)
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
        q = e.cuart(s.ESCS.values.astype(float), w0); r = {'CNT': c, 'Uc_v5': U * b / (1 - U), 'Uc_aqui': Ucr[0]}
        for dm in ['MATH', 'READ', 'SCIE', 'CMPS']:
            ev = s.BOOKID.isin(s21.FORMAS[dm]).values; Y = s[[f'PV{i}{dm}' for i in range(1, 11)]].values.astype(float)[ev]
            ww, RR, cc, qq = w0[ev], R[ev], ch[ev], q[ev]
            def h(y, w, Uc, Uf):
                W = w.sum(); out = []
                for ac, af in PARES:
                    def m(k, sexo, a):
                        gg = (qq == k) & (cc if sexo else ~cc); u = (Uc if sexo else Uf) * W * (a if k == 1 else (1 - a) / 3)
                        return (np.sum(w[gg] * y[gg]) + u * e.wq(y[gg], w[gg], .1)) / (w[gg].sum() + u)
                    out.append((m(1, 1, ac) - m(1, 0, af)) - (m(4, 1, ac) - m(4, 0, af)))
                return np.array(out)
            for tipo, fu in {'fijo': (lambda j: (Ucr[0], Ufr[0])), 'replica': (lambda j: (Ucr[j + 1], Ufr[j + 1]))}.items():
                est, ee, _ = e.rubin(np.array([h(Y[:, i], ww, Ucr[0], Ufr[0]) for i in range(10)]),
                                     np.array([h(Y[:, 0], RR[:, j], *fu(j)) for j in range(80)]))
                for (ac, af), a_, b_ in zip(PARES, est, ee): r[f'{tipo}_{dm}_{ac}_{af}'], r[f'{tipo}_{dm}_{ac}_{af}_ee'] = a_, b_
        filas.append(r); print(c, end=' ', flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v5_tabla7_paises.csv'), index=False)
    print('\nU_c por unidad cubierta: v5 frente a recalculado, máx. dif.', round((T.Uc_v5 - T.Uc_aqui).abs().max(), 4))
    lin = []
    for dm in ['MATH', 'READ', 'SCIE', 'CMPS']:
        for ac, af in PARES:
            r = {'dom': dm, 'par': f'{ac}/{af}'}
            for tipo in ['fijo', 'replica']:
                k = f'{tipo}_{dm}_{ac}_{af}'; v = T[[k, k + '_ee']].dropna(); m = v[k].mean(); se = np.sqrt((v[k + '_ee'] ** 2).sum()) / len(v)
                r[tipo], r['z_' + tipo] = m, m / se
            lin.append(r)
    L = pd.DataFrame(lin); L.to_csv(os.path.join(OUT, 'eer_v5_tabla7_resumen.csv'), index=False); print(L.round(2).to_string(index=False))


# ---------------------------------------------------------------- (D)
def parte_d():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; sa = d[d.CNT == c].reset_index(drop=True)
        if len(pp) == 0 or sa.ESCS.notna().sum() == 0: continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = sa.MALE.values == 1; na = sa.ESCS.isna().values
        Wa = np.column_stack([sa.W_FSTUWT.values] + [sa[k].values for k in e.RW]).astype(float)
        esc = sa.ESCS.values.astype(float); q = np.full(len(sa), 0.0); q[~na] = e.cuart(esc[~na], Wa[~na, 0])
        def f(w):
            out = [np.average(ch[q == k], weights=w[q == k]) for k in (1, 2, 3, 4)]
            out += [np.average(ch[na], weights=w[na]) if na.any() else np.nan, np.average(ch, weights=w),
                    w[na & ch].sum() / w[ch].sum(), w[na & ~ch].sum() / w[~ch].sum()]
            pf = min(w[~ch].sum() / (N * (1 - sh)), 1)
            Wk = lambda sexo: np.array([w[(q == k) & (ch if sexo else ~ch)].sum() for k in (1, 2, 3, 4)])
            Wc, Wf = Wk(True), Wk(False); mc, mf = w[na & ch].sum(), w[na & ~ch].sum()
            def ac(Wc, Wf):
                Uc = Wf * sh / ((1 - sh) * pf) - Wc; return Uc[0] / Uc.sum() if Uc.sum() > 0 else np.nan
            out += [ac(Wc, Wf),                                                           # v5
                    ac(Wc * (1 + mc / Wc.sum()), Wf * (1 + mf / Wf.sum())),               # sin ESCS repartidos en su sexo
                    ac(Wc + np.array([mc, 0, 0, 0]), Wf * (1 + mf / Wf.sum()))]           # chicos sin ESCS, todos al Q1
            return np.array(out)
        est = f(Wa[:, 0]); reps = np.array([f(Wa[:, j + 1]) for j in range(80)])
        ee = np.sqrt(0.05 * np.nansum((reps - est) ** 2, 0))
        nom = ['Q1', 'Q2', 'Q3', 'Q4', 'sin_escs', 'total', 'na_chicos', 'na_chicas', 'ac_v5', 'ac_reparto', 'ac_q1']
        r = {'CNT': c}
        for k, a, b in zip(nom, est, ee): r[k], r[k + '_ee'] = a, b
        dd = reps[:, 0] - reps[:, 3]; r['q1q4_ee'] = np.sqrt(0.05 * ((dd - (est[0] - est[3])) ** 2).sum())
        filas.append(r)
    D = pd.DataFrame(filas); D.to_csv(os.path.join(OUT, 'eer_v5_escs_sexo.csv'), index=False)
    print(D[['Q1', 'Q2', 'Q3', 'Q4', 'sin_escs', 'total', 'na_chicos', 'na_chicas']].mean().round(4).to_string())
    for k in ['ac_v5', 'ac_reparto', 'ac_q1']:
        v = D[(D[k] > -1) & (D[k] < 2)]
        print(k, 'media', round(v[k].mean(), 3), 'ee', round(np.sqrt((v[k + '_ee'] ** 2).sum()) / len(v), 3), 'mediana', round(D[k].median(), 3), 'n', len(v))


# ---------------------------------------------------------------- (E)
def parte_e():
    P = s21.poblacion(); filas = []
    nulo = pd.read_csv(os.path.join(OUT, 'eer_v4_sexo_nulo.csv')); nulo['ola'] = nulo.ola.astype(str)
    for ola in OLAS:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c]
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = s.MALE.values == 1
            W = np.column_stack([s.W_FSTUWT.values] + [s[k].values for k in e.RW]).astype(float)
            Um = N * sh - W[ch].sum(0); Uf = N * (1 - sh) - W[~ch].sum(0); b = Um / (Um + Uf)
            x = nulo[(nulo.ola == ola) & (nulo.CNT == c)]; fn = float(x.st004_nulo.iloc[0]) if len(x) else 0.0
            if ola == '2025' and len(x) and not np.isnan(x.male_nulo.iloc[0]): fn = float(x.male_nulo.iloc[0])
            w0 = fn * float(x.W.iloc[0]) if len(x) else 0.0          # peso con sexo sin dato, absorbido en U
            b_sin = (Um[0] - sh * w0) / (Um[0] + Uf[0] - w0)
            filas.append({'ola': ola, 'CNT': c, 'U': (Um[0] + Uf[0]) / N, 'b': b[0], 'b_min': b[1:].min(), 'b_max': b[1:].max(),
                          'fuera': int(((b[1:] < 0) | (b[1:] > 1)).sum()), 'b_ee': np.sqrt(0.05 * ((b[1:] - b[0]) ** 2).sum()),
                          'b_ee_rec': np.sqrt(0.05 * ((np.clip(b[1:], 0, 1) - b[0]) ** 2).sum()),
                          'W_ee_rel': np.sqrt(0.05 * ((W[:, 1:].sum(0) - W[:, 0].sum()) ** 2).sum()) / W[:, 0].sum(),
                          'db_nulo': b[0] - b_sin})
    B = pd.DataFrame(filas); B.to_csv(os.path.join(OUT, 'eer_v5_b_replicas.csv'), index=False)
    ok = B[B.U >= .03]
    print(ok.groupby('ola').agg(n=('b', 'size'), b=('b', 'mean'), con_fuera=('fuera', lambda x: int((x > 0).sum())),
                                reps_fuera=('fuera', 'sum'), b_min=('b_min', 'min'), b_max=('b_max', 'max')).round(3))
    for ola, S in ok.groupby('ola'):
        print(ola, 'EE de la media de b:', round(np.sqrt((S.b_ee ** 2).sum()) / len(S), 4), '| con réplicas recortadas:',
              round(np.sqrt((S.b_ee_rec ** 2).sum()) / len(S), 4), '| EE relativo de W (mediana):', round(S.W_ee_rel.median(), 4),
              '| efecto del sexo sin dato en b, máx.:', round(S.db_nulo.abs().max(), 4))
    print(ok[ok.fuera > 0][['ola', 'CNT', 'U', 'b', 'b_min', 'b_max', 'fuera']].round(3).to_string(index=False))


# ---------------------------------------------------------------- (F)
def parte_f():
    A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str); A = A[A.dom == 'MATH']
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in OLAS]); A = A[A.CNT.isin(panel)]; filas = []
    for par in ['lee', 'lee_p10', 'lee_p90']:
        W = A.pivot(index='CNT', columns='ola')
        for base in ['2015', '2022']:
            V0 = W[W[(par + '_lo', base)].notna() & W[(par + '_lo', '2025')].notna()]
            igual = np.sign(V0[('t_lee', base)]) == np.sign(V0[('t_lee', '2025')])
            g = lambda k, o: V0[(par + k, o)]
            dLB, dUB = g('_lo', '2025') - g('_lo', base), g('_hi', '2025') - g('_hi', base)
            sLB = np.sqrt(g('_lo_ee', '2025') ** 2 + g('_lo_ee', base) ** 2); sUB = np.sqrt(g('_hi_ee', '2025') ** 2 + g('_hi_ee', base) ** 2)
            libre_lo, libre_hi = g('_lo', '2025') - g('_hi', base), g('_hi', '2025') - g('_lo', base)
            s_llo = np.sqrt(g('_lo_ee', '2025') ** 2 + g('_hi_ee', base) ** 2); s_lhi = np.sqrt(g('_hi_ee', '2025') ** 2 + g('_lo_ee', base) ** 2)
            mn = np.minimum(dLB, dUB); mx = np.maximum(dLB, dUB); s_mn = np.where(dLB <= dUB, sLB, sUB); s_mx = np.where(dLB <= dUB, sUB, sLB)
            casos = {'libre': (libre_lo, libre_hi, s_llo, s_lhi, np.ones(len(V0), bool)),
                     'comun': (dLB, dUB, sLB, sUB, np.ones(len(V0), bool)),
                     'propia': (mn, mx, s_mn, s_mx, np.ones(len(V0), bool)),
                     'comun_sin_cambio': (dLB, dUB, sLB, sUB, igual.values)}
            for nom, (lo, hi, slo, shi, sel) in casos.items():
                lo, hi, slo, shi = [np.asarray(x)[sel] for x in (lo, hi, slo, shi)]; n = sel.sum()
                L_, H_ = lo.mean(), hi.mean(); a, b = min(L_, H_), max(L_, H_)
                se_a, se_b = (np.sqrt((slo ** 2).sum()) / n, np.sqrt((shi ** 2).sum()) / n)
                if L_ > H_: se_a, se_b = se_b, se_a
                filas.append({'medida': par, 'base': base, 'sel': nom, 'n': n, 'lo': a, 'hi': b, 'se_lo': se_a, 'se_hi': se_b,
                              'z_lo': a / se_a, 'ic_lo': a - 1.645 * se_a, 'ic_hi': b + 1.645 * se_b})
    F = pd.DataFrame(filas); F.to_csv(os.path.join(OUT, 'eer_v5_lee_tendencia_ic.csv'), index=False); print(F.round(2).to_string(index=False))


# ---------------------------------------------------------------- (G)
def parte_g():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); d['CNTSCHID'] = pd.read_pickle(os.path.join(OUT, 'eer_2025.pkl')).CNTSCHID.reindex(d.index)
    filas = []
    for c in e.OCDE:
        s = d[(d.CNT == c) & d.ESCS.notna()].reset_index(drop=True)
        if len(s) == 0 or s.PV1CMPS.isna().all() or s.CNTSCHID.isna().any(): continue
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = (s.MALE.values == 1).astype(float)
        z = e.zstd(s.ESCS.values.astype(float), w0); g = pd.factorize(s.CNTSCHID)[0]
        X = np.column_stack([ch, z, ch * z]); Y = s[[f'PV{i}CMPS' for i in range(1, 11)]].values.astype(float)
        def f(y, w):
            Xd = e.demean(np.column_stack([y, X]), g, w); return np.array([-e.wls(Xd[:, 1:], Xd[:, 0], w)[2]])
        est, ee, _ = e.rubin(np.array([f(Y[:, i], w0) for i in range(10)]), np.array([f(Y[:, 0], R[:, j]) for j in range(80)]))
        filas.append({'CNT': c, 'fe': est[0], 'fe_ee': ee[0]})
    G = pd.DataFrame(filas); m = G.fe.mean(); se = np.sqrt((G.fe_ee ** 2).sum()) / len(G)
    G.to_csv(os.path.join(OUT, 'eer_v5_fe_cmps_todos.csv'), index=False); print('CMPS, efectos fijos, muestra completa:', round(m, 2), 'z', round(m / se, 2), 'n', len(G))


# ---------------------------------------------------------------- (H)
def parte_h():
    filas = []
    for ola in OLAS:
        d = datos(ola)
        if ola == '2025':
            grupos = {'R+S': d.BOOKID.isin([3, 4]), 'S+CMPS': d.BOOKID.isin([5, 6]), 'R+CMPS': d.BOOKID.isin([9, 10])}
        else:
            ne = d.dos & ~d.ev; r_, s_ = d.cog_READ > 0, d.cog_SCIE > 0
            grupos = {'R+S': ne & r_ & s_, 'solo S': ne & ~r_ & s_, 'solo R': ne & r_ & ~s_, 'ni R ni S': ne & ~r_ & ~s_}
        grupos = dict({'evaluados': d.ev, 'todos': pd.Series(True, index=d.index)}, **grupos)
        for c in e.OCDE:
            m0 = (d.CNT == c).values
            if not m0.any() or c == 'LUX': continue
            s0 = d[m0]
            for gname, sel in grupos.items():
                sel = sel.values[m0]
                if sel.sum() < 100 or (s0.MALE.values[sel] == 1).sum() < 30 or (s0.MALE.values[sel] == 0).sum() < 30: continue
                w, R, ch = s0.W_FSTUWT.values.astype(float)[sel], s0[e.RW].values.astype(float)[sel], s0.MALE.values[sel] == 1
                Y = s0[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)[sel]
                est, ee, _ = e.rubin(np.array([est4(Y[:, i], w, ch)[:2] for i in range(10)]), np.array([est4(Y[:, 0], R[:, j], ch)[:2] for j in range(80)]))
                filas.append({'ola': ola, 'CNT': c, 'grupo': gname, 'peso': w.sum() / s0.W_FSTUWT.sum(),
                              'media': est[0], 'media_ee': ee[0], 'p10': est[1], 'p10_ee': ee[1]})
        print(ola, flush=True)
    H = pd.DataFrame(filas); H.to_csv(os.path.join(OUT, 'eer_v5_cuna_imputacion.csv'), index=False)
    print(agrega(H, ['ola', 'grupo'], ['peso', 'media', 'p10']).drop(columns=['z_peso']).round(2).to_string(index=False))


# ---------------------------------------------------------------- (J)
def parte_j():
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; s = d[d.CNT == c]
        if len(pp) == 0: continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
        Wm, Wf = w[ch].sum(), w[~ch].sum(); Um, Uf = max(N * sh - Wm, 0), max(N * (1 - sh) - Wf, 0)
        pm, pf = Wm / (Wm + Um), Wf / (Wf + Uf)
        for dm in ['MATH', 'SCIE']:
            v = []
            for i in range(1, 11):
                y = s[f'PV{i}{dm}'].values.astype(float); ym, yf = np.average(y[ch], weights=w[ch]), np.average(y[~ch], weights=w[~ch])
                q = e.wq(y, w, .1); gap = ym - yf; corr = pm * ym + (1 - pm) * q - (pf * yf + (1 - pf) * q)
                v.append([gap, corr, (1 - pf) * gap, (pf - pm) * (ym - q)])
            filas.append(dict(zip(['dom', 'CNT', 'obs', 'corr', 'ambos', 'chicos'], [dm, c] + list(np.mean(v, 0)))))
    J = pd.DataFrame(filas); J['reduccion'] = J.obs - J['corr']; J['comprob'] = J.reduccion - J.ambos - J.chicos
    print(J.groupby('dom')[['obs', 'corr', 'reduccion', 'ambos', 'chicos', 'comprob']].mean().round(2))


# ---------------------------------------------------------------- (K)
def parte_k():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); filas = []
    for c in e.OCDE:
        s = d[d.CNT == c]
        if len(s) == 0 or s.PV1CMPS.isna().all(): continue
        for dm in ['MATH', 'READ', 'SCIE', 'CMPS']:
            for mu, sel in [('todos', np.ones(len(s), bool)), ('evaluados', s.BOOKID.isin(s21.FORMAS[dm]).values)]:
                w, R, ch = s.W_FSTUWT.values.astype(float)[sel], s[e.RW].values.astype(float)[sel], s.MALE.values[sel] == 1
                Y = s[[f'PV{i}{dm}' for i in range(1, 11)]].values.astype(float)[sel]
                f = lambda y, w: np.array([e.wq(y[ch], w[ch], .5) - e.wq(y[~ch], w[~ch], .5)])
                est, ee, _ = e.rubin(np.array([f(Y[:, i], w) for i in range(10)]), np.array([f(Y[:, 0], R[:, j]) for j in range(80)]))
                filas.append({'CNT': c, 'dom': dm, 'muestra': mu, 'p50': est[0], 'p50_ee': ee[0]})
    K = pd.DataFrame(filas); K.to_csv(os.path.join(OUT, 'eer_v5_p50_2025.csv'), index=False)
    print(agrega(K, ['dom', 'muestra'], ['p50']).round(2).to_string(index=False))


if __name__ == '__main__':
    for p in (sys.argv[1] if len(sys.argv) > 1 else 'acdefghjk'):
        print(f'===== parte {p}', flush=True); globals()['parte_' + p]()
