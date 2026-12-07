#!/usr/bin/env python3
"""Respuesta a la revisión externa del borrador v1 (17-oct-2026).
 (A) Cobertura por sexo y brecha corregida en cada ola (2015, 2018, 2022, 2025). No cubiertos de
     cada sexo: U_c = N·s − Σ pesos chicos, U_f = N·(1 − s) − Σ pesos chicas, con N la población
     de 15 años de la Tabla I.A2.1 de esa ola y s la cuota masculina de 15-16 años de la ONU
     (WPP 2024) en el año de la prueba; negativos truncados a 0. Puntuación asignada: P25 y P10
     del país, P10 del propio sexo, calculados dentro de cada VP y cada réplica. U se recalcula
     en cada réplica BRR, de modo que el EE incluye el muestreo de la partición por sexo
     (N y s se tratan como fijos). 10 VP + 80 BRR-Fay.
 (B) Sensibilidad 2025: sistemas con sexo binario (ST004D01T presente) frente a los que ofrecen
     una tercera opción (MALE = 0 agrupa «chica u otro»).
 (C) Brecha general en 2025 solo entre quienes hicieron cada dominio (media, P10, P90, cociente
     de DT): ¿atenúa la imputación las colas y la dispersión?
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s12 = mod('s12', '12_seleccion_paises.py')
COLPOB = {'2025': 1, '2022': 5, '2018': 9, '2015': 13}
FORMAS = {'MATH': {1, 2, 7, 8, 11, 12}, 'READ': {3, 4, 7, 8, 9, 10}, 'SCIE': {1, 2, 3, 4, 5, 6},
          'CMPS': {5, 6, 9, 10, 11, 12}}
REGLAS = ['obs', 'p25_pais', 'p10_pais', 'p10_sexo']


def poblacion():
    t = pd.read_excel(os.path.join(BASE, 'fuentes', 'OCDE_PISA2025_TablaI_A2_1_cobertura.xlsx'),
                      sheet_name='Table I.A2.1', header=None)
    f = []
    for _, r in t.iloc[9:].iterrows():
        nom = str(r[0]).strip().rstrip('*').strip()
        if nom in s12.ISO:
            for ola, j in COLPOB.items():
                try: f.append({'CNT': s12.ISO[nom], 'ola': ola, 'N': float(r[j])})
                except (TypeError, ValueError): pass
    P = pd.DataFrame(f)
    w = pd.read_csv(os.path.join(BASE, 'fuentes', 'wpp2024', 'wpp2024_edad15_16_olas_pisa.csv'))
    w = w.groupby(['ISO3_code', 'Time'])[['PopMale', 'PopTotal']].sum().reset_index()
    w['s'] = w.PopMale / w.PopTotal; w['ola'] = w.Time.astype(str)
    return P.merge(w[['ISO3_code', 'ola', 's']], left_on=['CNT', 'ola'], right_on=['ISO3_code', 'ola']).drop(columns='ISO3_code')


def corr(y, w, ch, N, s):
    """Brecha observada y corregida (3 reglas) + cuota de chicos entre los no cubiertos."""
    Wc, Wf = w[ch].sum(), w[~ch].sum()
    Uc, Uf = N * s - Wc, N * (1 - s) - Wf; b = Uc / (Uc + Uf); Uc, Uf = max(Uc, 0), max(Uf, 0)
    Mc, Mf = np.average(y[ch], weights=w[ch]), np.average(y[~ch], weights=w[~ch])
    aj = lambda sc, sf: (Mc * Wc + sc * Uc) / (Wc + Uc) - (Mf * Wf + sf * Uf) / (Wf + Uf)
    p25, p10 = e.wq(y, w, .25), e.wq(y, w, .1)
    return np.array([Mc - Mf, aj(p25, p25), aj(p10, p10), aj(e.wq(y[ch], w[ch], .1), e.wq(y[~ch], w[~ch], .1)), b,
                     Wc / (Wc + Wf)])


def parte_a(P):
    filas = []
    for ola in ['2015', '2018', '2022', '2025']:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        doms = e.DOM + (['CMPS'] if ola == '2025' else [])
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]
            s = d[d.CNT == c].reset_index(drop=True)
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
            w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
            for dom in doms:
                if s[f'PV1{dom}'].isna().all() or (ola == '2018' and c == 'ESP' and dom == 'READ'): continue
                Y = s[[f'PV{i}{dom}' for i in range(1, 11)]].values.astype(float)
                pts = np.array([corr(Y[:, i], w0, ch, N, sh) for i in range(10)])
                reps = np.array([corr(Y[:, 0], R[:, j], ch, N, sh) for j in range(80)])
                est, ee, _ = e.rubin(pts, reps)
                r = {'ola': ola, 'CNT': c, 'dom': dom, 'U': 1 - w0.sum() / N, 'cuota_onu': sh}
                for k, a, b_ in zip(REGLAS + ['b', 'cuota_part'], est, ee): r[k], r[k + '_ee'] = a, b_
                filas.append(r)
        print(ola, flush=True); del d
    return pd.DataFrame(filas)


def binarios():
    p = os.path.join(OUT, 'binarios_2025.csv')
    if not os.path.exists(p):
        d, _ = pyreadstat.read_sav(e.SAV, usecols=['CNT', 'ST004D01T'])
        d = d[d.CNT.isin(e.OCDE)]
        g = d.groupby('CNT').ST004D01T.apply(lambda x: x.isin([1, 2]).mean()).rename('pct_binario').reset_index()
        g.to_csv(p, index=False)
    return pd.read_csv(p)


def parte_c():
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025_bookid.pkl')); filas = []
    def g(y, w, ch):
        sd = lambda m: np.sqrt(np.average((y[m] - np.average(y[m], weights=w[m])) ** 2, weights=w[m]))
        return np.array([np.average(y[ch], weights=w[ch]) - np.average(y[~ch], weights=w[~ch]),
                         e.wq(y[ch], w[ch], .1) - e.wq(y[~ch], w[~ch], .1),
                         e.wq(y[ch], w[ch], .9) - e.wq(y[~ch], w[~ch], .9), sd(ch) / sd(~ch)])
    for c in e.OCDE:
        s = d[d.CNT == c].reset_index(drop=True)
        if len(s) == 0 or s.PV1CMPS.isna().all(): continue
        for dom in ['MATH', 'READ', 'SCIE', 'CMPS']:
            for mu, sel in [('todos', np.ones(len(s), bool)), ('evaluados', s.BOOKID.isin(FORMAS[dom]).values)]:
                t = s[sel]; w0 = t.W_FSTUWT.values.astype(float); R = t[e.RW].values.astype(float); ch = t.MALE.values == 1
                Y = t[[f'PV{i}{dom}' for i in range(1, 11)]].values.astype(float)
                est, ee, _ = e.rubin(np.array([g(Y[:, i], w0, ch) for i in range(10)]),
                                     np.array([g(Y[:, 0], R[:, j], ch) for j in range(80)]))
                r = {'CNT': c, 'dom': dom, 'muestra': mu}
                for k, a, b_ in zip(['media', 'p10', 'p90', 'ratio_sd'], est, ee): r[k], r[k + '_ee'] = a, b_
                filas.append(r)
    return pd.DataFrame(filas)


def media(S, k, ref=0):
    v = S[[k, k + '_ee']].dropna(); m = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
    return m, se, (m - ref) / se, len(v)


def main():
    pd.set_option('display.width', 220); pd.set_option('display.max_rows', 300)
    P = poblacion(); A = parte_a(P); A.to_csv(os.path.join(OUT, 'eer_cobertura_olas_paises.csv'), index=False)
    B = binarios(); A = A.merge(B, on='CNT', how='left')
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']])
    lin = []
    for (ola, dom), S in A.groupby(['ola', 'dom']):
        for grupo, SS in [('todos', S), ('panel', S[S.CNT.isin(panel)]),
                          ('binarios', S[S.pct_binario > 0.5]), ('tercera_opcion', S[~(S.pct_binario > 0.5)])]:
            if len(SS) == 0: continue
            for k in REGLAS + ['b', 'cuota_part']:
                m, se, z, n = media(SS, k, 0.5 if k == 'b' else 0)
                lin.append({'ola': ola, 'dom': dom, 'grupo': grupo, 'medida': k, 'n': n, 'media': m, 'ee': se, 'z': z})
            if dom == 'MATH':
                m, se, _, n = media(SS, 'b'); onu = SS.cuota_onu.mean()
                lin.append({'ola': ola, 'dom': dom, 'grupo': grupo, 'medida': 'z_b_frente_onu', 'n': n,
                            'media': onu, 'ee': se, 'z': (m - onu) / se})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_cobertura_olas_resumen.csv'), index=False)
    print('panel', len(panel), '| binarios 2025:', int((B.pct_binario > .5).sum()), sorted(B[B.pct_binario <= .5].CNT))
    print(M[M.grupo.isin(['panel'])].pivot_table(index=['dom', 'medida'], columns='ola', values='media').round(2).to_string())
    print(M[(M.ola == '2025') & (M.dom == 'MATH')].pivot_table(index='medida', columns='grupo', values=['media', 'z']).round(2).to_string())
    # cambios 2015→2025 corregidos, panel
    Pn = A[A.CNT.isin(panel)]
    for dom in e.DOM:
        for k in REGLAS:
            x = Pn[Pn.dom == dom].pivot(index='CNT', columns='ola', values=k); s_ = Pn[Pn.dom == dom].pivot(index='CNT', columns='ola', values=k + '_ee')
            for a in ['2015', '2022']:
                dd = (x['2025'] - x[a]).dropna(); se = np.sqrt((s_['2025'] ** 2 + s_[a] ** 2).loc[dd.index].sum()) / len(dd)
                print(dom, k, f'2025-{a}', round(dd.mean(), 2), 'z', round(dd.mean() / se, 2), 'n', len(dd), 'positivos', int((dd > 0).sum()))
    C = parte_c(); C.to_csv(os.path.join(OUT, 'eer_brecha_evaluados_paises.csv'), index=False)
    lc = []
    for (dom, mu), S in C.groupby(['dom', 'muestra']):
        for k in ['media', 'p10', 'p90', 'ratio_sd']:
            m, se, z, n = media(S, k, 1 if k == 'ratio_sd' else 0); lc.append({'dom': dom, 'muestra': mu, 'medida': k, 'media': m, 'z': z})
    L = pd.DataFrame(lc); L.to_csv(os.path.join(OUT, 'eer_brecha_evaluados_resumen.csv'), index=False)
    print(L.pivot_table(index=['dom', 'medida'], columns='muestra', values=['media', 'z']).round(2).to_string())


if __name__ == '__main__':
    main()
