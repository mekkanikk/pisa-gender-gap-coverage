#!/usr/bin/env python3
"""Respuesta a la cuarta revisión externa (versión de envío v4, 19-oct-2026).
 (A) Variables de sexo: sexo sin dato por ola (peso que queda fuera de W_c + W_f) y coincidencia de
     MALE y ST004D01T en 2025 en los 26 sistemas binarios.
 (B) Cobertura: U_c y U_f negativos, b fuera de [0, 1] antes de truncar, truncamiento en réplicas,
     b después de truncar, regla del 3 % en réplicas; π_f − π_c y π_f por grupo de codificación.
 (C) Formas de una hora en 2025: peso, cuota de chicos y puntuación media.
 (D) Cuota de chicos entre participantes por cuartil de ESCS (Q1 frente a Q4), 2025.
 (F) Reparto implícito de los chicos no cubiertos en el Q1, desde la composición por sexo de los cuartiles.
 (G) Cotas de Lee para la tendencia: cotas iguales, misma cola, agregación conservadora y países sin cambio.
 (E) Tabla 5 entre evaluados y no evaluados (con efectos fijos) y reparto asimétrico en torno a una concentración elevada.
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
s13 = mod('s13', '13_persistencia_olas.py')
BRUTO = dict(s13.F, **{'2025': e.SAV})


def parte_a():
    filas = []
    for ola, f in BRUTO.items():
        cols = ['CNT', 'W_FSTUWT', 'ST004D01T'] + (['MALE'] if ola == '2025' else [])
        d, _ = pyreadstat.read_sav(f, usecols=cols); d = d[d.CNT.isin(e.OCDE)]
        for c, s in d.groupby('CNT'):
            w = s.W_FSTUWT; r = {'ola': ola, 'CNT': c, 'W': w.sum()}
            r['st004_nulo'] = w[~s.ST004D01T.isin([1, 2])].sum() / w.sum()
            if ola == '2025':
                r['male_nulo'] = w[~s.MALE.isin([0, 1])].sum() / w.sum()
                b = s.ST004D01T.isin([1, 2]) & s.MALE.isin([0, 1])
                r['binario'] = s.ST004D01T.isin([1, 2]).mean() > .5
                r['discrepa'] = (w[b & ((s.ST004D01T == 2) != (s.MALE == 1))].sum() / w[b].sum()) if b.any() else np.nan
            filas.append(r)
        print(ola, flush=True)
    A = pd.DataFrame(filas); A.to_csv(os.path.join(OUT, 'eer_v4_sexo_nulo.csv'), index=False)
    print(A.groupby('ola')[['st004_nulo']].agg(['mean', 'max']).round(4))
    a = A[A.ola == '2025']
    print('2025 MALE nulo: media', round(a.male_nulo.mean(), 5), 'máx', round(a.male_nulo.max(), 5),
          '| binarios', int(a.binario.sum()), 'discrepancia máx', a[a.binario].discrepa.max())
    print(A[A.st004_nulo > .001][['ola', 'CNT', 'st004_nulo']].to_string(index=False))


def parte_b():
    P = s21.poblacion(); Bn = pd.read_csv(os.path.join(OUT, 'binarios_2025.csv')); binar = set(Bn[Bn.pct_binario > .5].CNT)
    filas = []
    for ola in ['2015', '2018', '2022', '2025']:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c]
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = s.MALE.values == 1
            W = np.column_stack([s.W_FSTUWT.values] + [s[k].values for k in e.RW]).astype(float)
            Uc = N * sh - W[ch].sum(0); Uf = N * (1 - sh) - W[~ch].sum(0); U = Uc + Uf
            b = Uc / U; bt = np.maximum(Uc, 0) / (np.maximum(Uc, 0) + np.maximum(Uf, 0))
            pc = np.minimum(W[ch].sum(0) / (N * sh), 1); pf = np.minimum(W[~ch].sum(0) / (N * (1 - sh)), 1)
            rat = (W[ch].sum(0) / W[~ch].sum(0)) * (1 - sh) / sh      # π_c/π_f sin truncar
            t_tr = 1 - np.minimum(pc, pf) / np.maximum(pc, pf); t_sin = 1 - np.minimum(rat, 1 / rat)
            filas.append({'ola': ola, 'CNT': c, 'binario': c in binar, 'U': U[0] / N, 'Uc_neg': Uc[0] < 0, 'Uf_neg': Uf[0] < 0,
                          'b': b[0], 'b_trunc': bt[0], 'b_fuera': not 0 <= b[0] <= 1,
                          'rep_Uc_neg': int((Uc[1:] < 0).sum()), 'rep_Uf_neg': int((Uf[1:] < 0).sum()),
                          'rep_U_3pct': int((U[1:] / N < .03).sum()), 'pi_c': pc[0], 'pi_f': pf[0],
                          't_trunc': t_tr[0], 't_sin': t_sin[0]})
    B = pd.DataFrame(filas); B.to_csv(os.path.join(OUT, 'eer_v4_truncamiento.csv'), index=False)
    pd.set_option('display.width', 250)
    print(B[B.Uc_neg | B.Uf_neg | B.b_fuera | (B.rep_Uc_neg > 0) | (B.rep_Uf_neg > 0)].round(3).to_string(index=False))
    ok = B[B.U >= .03]
    print('b fuera de [0,1] con U >= 3 %:', int(ok.b_fuera.sum()), '| réplicas con U < 3 % entre retenidos:', int((ok.rep_U_3pct > 0).sum()))
    print(ok.groupby('ola')[['b', 'b_trunc']].mean().round(4))
    print('t con y sin truncar (todas):', B.groupby('ola')[['t_trunc', 't_sin']].median().round(4).to_dict())
    print('país-olas con t distinto:', B[(B.t_trunc - B.t_sin).abs() > 1e-6][['ola', 'CNT', 't_trunc', 't_sin']].round(4).to_string(index=False))
    # π por grupo de codificación en el panel de 37
    panel = set.intersection(*[set(B[B.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']])
    Pn = B[B.CNT.isin(panel)].assign(dif=lambda x: x.pi_f - x.pi_c)
    print(Pn.groupby(['binario', 'ola'])[['pi_c', 'pi_f', 'dif']].mean().round(4))


def parte_c():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); d = d[d.CNT.isin(e.OCDE)]
    uh = d.BOOKID >= 99; w = d.W_FSTUWT
    filas = []
    for c, s in d.groupby('CNT'):
        u = s.BOOKID >= 99; ws = s.W_FSTUWT
        if not u.any(): filas.append({'CNT': c, 'peso_uh': 0}); continue
        filas.append({'CNT': c, 'peso_uh': ws[u].sum() / ws.sum(), 'chicos_uh': np.average(s.MALE[u] == 1, weights=ws[u]),
                      'chicos_resto': np.average(s.MALE[~u] == 1, weights=ws[~u]),
                      'math_uh': np.average(s.PV1MATH[u], weights=ws[u]), 'math_resto': np.average(s.PV1MATH[~u], weights=ws[~u])})
    C = pd.DataFrame(filas); print(C.describe().round(3).to_string())
    print('países con formas UH:', int((C.peso_uh > 0).sum()))


def parte_d():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    for c in e.OCDE:
        s = d[(d.CNT == c) & d.ESCS.notna()]
        if len(s) == 0: continue
        w = s.W_FSTUWT.values.astype(float); q = e.cuart(s.ESCS.values.astype(float), w); ch = s.MALE.values == 1
        R = s[e.RW].values.astype(float)
        f = lambda w: np.array([np.average(ch[q == k], weights=w[q == k]) for k in (1, 4)])
        est = f(w); reps = np.array([f(R[:, j]) for j in range(80)]); se = np.sqrt(0.05 * ((reps - est) ** 2).sum(0))
        dd = reps[:, 0] - reps[:, 1]; se_d = np.sqrt(0.05 * ((dd - (est[0] - est[1])) ** 2).sum())
        filas.append({'CNT': c, 'Q1': est[0], 'Q4': est[1], 'dif': est[0] - est[1], 'dif_ee': se_d})
    D = pd.DataFrame(filas); D.to_csv(os.path.join(OUT, 'eer_v4_chicos_cuartil.csv'), index=False)
    m = D.dif.mean(); se = np.sqrt((D.dif_ee ** 2).sum()) / len(D)
    print('cuota de chicos Q1', round(D.Q1.mean(), 4), 'Q4', round(D.Q4.mean(), 4), 'dif', round(m, 4), 'z', round(m / se, 2),
          '| países con Q1 < Q4:', int((D.dif < 0).sum()), 'de', len(D), '| significativos (|z|>1,96):',
          int((D.dif / D.dif_ee < -1.96).sum()), 'neg /', int((D.dif / D.dif_ee > 1.96).sum()), 'pos')


PARES_V4 = [(0.25, 0.25), (0.35, 0.25), (0.45, 0.35), (0.55, 0.45), (0.40, 0.40)]


def parte_e():
    """Tabla 5: Q1 − Q4, continuo y efectos fijos de centro entre evaluados y entre NO evaluados (formas de dos
    horas sin el dominio), con cuartiles y z del país sobre todos; corrección de cobertura entre evaluados con
    reparto asimétrico en torno a una concentración elevada (a_c, a_f) = (0,45, 0,35) y (0,55, 0,45)."""
    s24 = mod('s24', '24_revision_v2.py')
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl'))
    d['CNTSCHID'] = pd.read_pickle(os.path.join(OUT, 'eer_2025.pkl')).CNTSCHID.reindex(d.index)
    N = pd.read_csv(os.path.join(OUT, 'eer_no_cubiertos_sexo.csv')).set_index('CNT'); filas = []
    for c in N.index:
        s = d[(d.CNT == c) & d.ESCS.notna()].reset_index(drop=True)
        if s.PV1CMPS.isna().all(): continue
        w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = (s.MALE.values == 1).astype(float)
        esc = s.ESCS.values.astype(float); z = e.zstd(esc, w0); q = e.cuart(esc, w0)
        sch = pd.factorize(s.CNTSCHID)[0]; hay_fe = s.CNTSCHID.notna().all()
        U, b = N.loc[c, 'U'], float(np.clip(N.loc[c, 'b_real'], 0, 1)); Uc, Uf = U * b / (1 - U), U * (1 - b) / (1 - U)
        dos = s.BOOKID < 99; r = {'CNT': c}
        for dm in ['MATH', 'READ', 'SCIE', 'CMPS']:
            Y = s[[f'PV{i}{dm}' for i in range(1, 11)]].values.astype(float)
            ev = s.BOOKID.isin(s21.FORMAS[dm]).values
            for mu, sel in [('evaluados', ev), ('noevaluados', (dos & ~s.BOOKID.isin(s21.FORMAS[dm])).values)]:
                ww, RR, cc, zz, qq, ss = w0[sel], R[sel], ch[sel], z[sel], q[sel], sch[sel]
                X = np.column_stack([np.ones(sel.sum()), cc, zz, cc * zz]); g = pd.factorize(ss)[0]
                def f(y, w):
                    m = lambda k, x: np.average(y[(qq == k) & (cc == x)], weights=w[(qq == k) & (cc == x)])
                    out = [(m(1, 1) - m(1, 0)) - (m(4, 1) - m(4, 0)), -e.wls(X, y, w)[3]]
                    if hay_fe:
                        Xd = e.demean(np.column_stack([y, X[:, 1:]]), g, w); out.append(-e.wls(Xd[:, 1:], Xd[:, 0], w)[2])
                    else: out.append(np.nan)
                    return np.array(out)
                est, ee, _ = e.rubin(np.array([f(Y[sel, i], ww) for i in range(10)]),
                                     np.array([f(Y[sel, 0], RR[:, j]) for j in range(80)]))
                for k, a_, b_ in zip(['d14', 'cont', 'fe'], est, ee): r[f'{mu}_{dm}_{k}'], r[f'{mu}_{dm}_{k}_ee'] = a_, b_
            # cobertura entre evaluados, reparto asimétrico en torno a una concentración elevada
            ww, RR, cc, qq = w0[ev], R[ev], ch[ev] == 1, q[ev]
            def h(y, w):
                W = w.sum(); out = []
                for ac, af in PARES_V4:
                    def m(k, sexo, a):
                        gg = (qq == k) & (cc if sexo else ~cc); u = (Uc if sexo else Uf) * W * (a if k == 1 else (1 - a) / 3)
                        return (np.sum(w[gg] * y[gg]) + u * e.wq(y[gg], w[gg], .1)) / (w[gg].sum() + u)
                    out.append((m(1, 1, ac) - m(1, 0, af)) - (m(4, 1, ac) - m(4, 0, af)))
                return np.array(out)
            est, ee, _ = e.rubin(np.array([h(Y[ev, i], ww) for i in range(10)]), np.array([h(Y[ev, 0], RR[:, j]) for j in range(80)]))
            for (ac, af), a_, b_ in zip(PARES_V4, est, ee): r[f'cob_{dm}_{ac}_{af}'], r[f'cob_{dm}_{ac}_{af}_ee'] = a_, b_
        filas.append(r); print(c, end=' ', flush=True)
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v4_tabla5_paises.csv'), index=False)
    lin = []
    for k in [x for x in T.columns if x != 'CNT' and not x.endswith('_ee')]:
        v = T[[k, k + '_ee']].dropna(); m_ = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
        lin.append({'medida': k, 'n': len(v), 'media': m_, 'z': m_ / se})
    L = pd.DataFrame(lin); L.to_csv(os.path.join(OUT, 'eer_v4_tabla5_resumen.csv'), index=False)
    print(); print(L.round(2).to_string(index=False))


def parte_f():
    """Reparto implícito de los chicos no cubiertos por cuartil de ESCS. Si la cuota de chicos de la cohorte (s)
    no depende del origen y la cobertura de las chicas es la misma en todos los cuartiles (a_f = 0,25), la
    población de chicos del cuartil k es W_f,k·s/((1 − s)·π_f) y U_c,k = esa cifra − W_c,k; a_c = U_c,1/Σ U_c,k.
    Cuartiles de los participantes. Estimación puntual y EE por réplicas."""
    P = s21.poblacion(); P = P[P.ola == '2025']; d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl')); filas = []
    for c in e.OCDE:
        pp = P[P.CNT == c]; s = d[(d.CNT == c) & d.ESCS.notna()]
        if len(pp) == 0 or len(s) == 0: continue
        N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0]); ch = s.MALE.values == 1
        sa = d[d.CNT == c]; Wf_tot = sa.W_FSTUWT[sa.MALE == 0].sum(); Rf_tot = sa[sa.MALE == 0][e.RW].sum().values
        w0 = s.W_FSTUWT.values.astype(float); q = e.cuart(s.ESCS.values.astype(float), w0); R = s[e.RW].values.astype(float)
        def f(w, wf):
            pf = min(wf / (N * (1 - sh)), 1)
            Uc = np.array([w[(q == k) & ~ch].sum() * sh / ((1 - sh) * pf) - w[(q == k) & ch].sum() for k in (1, 2, 3, 4)])
            return Uc[0] / Uc.sum() if Uc.sum() > 0 else np.nan
        est = f(w0, Wf_tot); reps = np.array([f(R[:, j], Rf_tot[j]) for j in range(80)])
        filas.append({'CNT': c, 'a_c': est, 'ee': np.sqrt(0.05 * np.nansum((reps - est) ** 2))})
    F = pd.DataFrame(filas); F.to_csv(os.path.join(OUT, 'eer_v4_reparto_implicito.csv'), index=False)
    ok = F[(F.a_c > -1) & (F.a_c < 2)]
    print(F.a_c.describe().round(3)); print('mediana', round(F.a_c.median(), 3), '| media con |a|<2:', round(ok.a_c.mean(), 3),
          'n', len(ok), '| países con a_c > 0,25:', int((F.a_c > .25).sum()), 'de', len(F))


def parte_g():
    """Cotas de Lee para la tendencia: (1) diferencias de cotas iguales (LB − LB, UB − UB); (2) misma cola recortada
    en las dos olas (abajo − abajo, arriba − arriba), que coincide con (1) salvo donde cambia el sexo recortado;
    (3) agregación conservadora: media de min y max por país de los dos cambios; todo en el panel de 37 y en
    los países donde el sexo recortado no cambia."""
    A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str)
    A = A[A.dom == 'MATH']; filas = []
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']]); A = A[A.CNT.isin(panel)]
    for par in ['lee', 'lee_p10', 'lee_p90']:
        x = A.copy(); chicas = x.t_lee >= 0          # se recorta a las chicas
        x['abajo'] = np.where(chicas, x[par + '_lo'], x[par + '_hi']); x['arriba'] = np.where(chicas, x[par + '_hi'], x[par + '_lo'])
        x['abajo_ee'] = np.where(chicas, x[par + '_lo_ee'], x[par + '_hi_ee']); x['arriba_ee'] = np.where(chicas, x[par + '_hi_ee'], x[par + '_lo_ee'])
        x['lo'], x['hi'], x['lo_ee'], x['hi_ee'] = x[par + '_lo'], x[par + '_hi'], x[par + '_lo_ee'], x[par + '_hi_ee']
        W = x.pivot(index='CNT', columns='ola')
        for base in ['2015', '2022']:
            ok = W[('lo', base)].notna() & W[('lo', '2025')].notna()
            igual = np.sign(W[('t_lee', base)]) == np.sign(W[('t_lee', '2025')])
            for grupo, sel in [('todos', ok), ('sin_cambio', ok & igual)]:
                V = W[sel]; n = len(V); r = {'medida': par, 'base': base, 'grupo': grupo, 'n': n}
                for nom, (a, b) in {'iguales': ('lo', 'hi'), 'misma_cola': ('abajo', 'arriba')}.items():
                    da = V[(a, '2025')] - V[(a, base)]; db = V[(b, '2025')] - V[(b, base)]
                    sa = np.sqrt((V[(a + '_ee', '2025')] ** 2 + V[(a + '_ee', base)] ** 2).sum()) / n
                    sb = np.sqrt((V[(b + '_ee', '2025')] ** 2 + V[(b + '_ee', base)] ** 2).sum()) / n
                    r[nom + '_a'], r[nom + '_za'], r[nom + '_b'], r[nom + '_zb'] = da.mean(), da.mean() / sa, db.mean(), db.mean() / sb
                    lo, hi = np.minimum(da, db), np.maximum(da, db)
                    r[nom + '_cons_lo'], r[nom + '_cons_hi'] = lo.mean(), hi.mean()
                    r[nom + '_cons_zlo'] = lo.mean() / max(sa, sb)
                filas.append(r)
    G = pd.DataFrame(filas); G.to_csv(os.path.join(OUT, 'eer_v4_lee_tendencia.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_columns', 30); print(G.round(2).to_string(index=False))


if __name__ == '__main__':
    import sys
    for p in (sys.argv[1] if len(sys.argv) > 1 else 'abcd'):
        globals()['parte_' + p]()
