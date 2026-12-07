#!/usr/bin/env python3
"""Contraste de la cuota de chicos de 15-16 años de la ONU (WPP 2024) con las cifras oficiales nacionales de los
países sin dato de Eurostat (11 no europeos en todas las olas y el Reino Unido en 2022 y 2025), como 28 hace con
Eurostat. Entrada: fuentes/nacionales/<ISO>.csv (iso, year, ref_date, age, sex, pop, type, source_url, table_id).
Cada fuente se interpola linealmente al 1 de julio del año de la ola (la fecha de la ONU) entre las dos
observaciones que la rodean; si solo hay una a nueve meses o menos, se usa esa.
Salidas: salidas/eer_v21_nacionales_s.csv y, con la parte B, salidas/eer_v21_nacionales_brecha.csv.
Uso: 54_registros_no_europeos.py [b | c]
"""
import os, sys, glob, numpy as np, pandas as pd, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas'); F = os.path.join(BASE, 'fuentes', 'nacionales')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
s21 = mod('s21', '21_cobertura_olas_y_revision.py')
OLAS = ['2015', '2018', '2022', '2025']


def fecha(x):
    if 'average' in str(x):   # Israel: población media del año, centrada en el 1 de julio
        return int(str(x)[:4]) + 0.5
    t = pd.Timestamp(x)
    return t.year + (t.dayofyear - 1) / (366 if t.is_leap_year else 365)


def cuota(iso):
    d = pd.read_csv(os.path.join(F, f'{iso}.csv'))
    d = d[d.age.isin([15, 16])]
    g = d.pivot_table(index=['ref_date', 'type'], columns='sex', values='pop', aggfunc='sum').reset_index()
    g = g.dropna(subset=['M', 'F']); g['s'] = g.M / (g.M + g.F); g['x'] = g.ref_date.map(fecha)
    filas = []
    for ola in OLAS:
        obj = int(ola) + 0.5; a = g[g.x <= obj].sort_values('x').tail(1); b = g[g.x >= obj].sort_values('x').head(1)
        if len(a) and len(b) and b.x.iloc[0] - a.x.iloc[0] <= 1.5:
            xa, xb = a.x.iloc[0], b.x.iloc[0]; w = 0 if xb == xa else (obj - xa) / (xb - xa)
            s = (1 - w) * a.s.iloc[0] + w * b.s.iloc[0]; tipo = '/'.join(sorted({a.type.iloc[0], b.type.iloc[0]}))
            fechas = f'{a.ref_date.iloc[0]}–{b.ref_date.iloc[0]}' if xb != xa else a.ref_date.iloc[0]
        else:
            c = pd.concat([a, b]); c = c[(c.x - obj).abs() <= 0.76]
            if not len(c): continue
            c = c.iloc[[(c.x - obj).abs().argmin()]]; s, tipo, fechas = c.s.iloc[0], c.type.iloc[0], c.ref_date.iloc[0]
        filas.append({'CNT': iso, 'ola': ola, 's_nac': s, 'tipo': tipo, 'fechas': fechas})
    return filas


def main():
    P = s21.poblacion()
    isos = sorted(os.path.basename(p)[:3] for p in glob.glob(os.path.join(F, '???.csv')))
    S = pd.DataFrame(sum([cuota(i) for i in isos], []))
    E = pd.read_csv(os.path.join(OUT, 'eer_v4_eurostat_s.csv')); E['ola'] = E.ola.astype(str)
    S = S[~S.set_index(['CNT', 'ola']).index.isin(E.set_index(['CNT', 'ola']).index)]   # Eurostat manda donde existe
    P = P.rename(columns={'s': 's_onu'}); P['ola'] = P.ola.astype(str)
    S = S.merge(P[['CNT', 'ola', 's_onu', 'N']], on=['CNT', 'ola'])
    S['dif_pp'] = 100 * (S.s_nac - S.s_onu)
    T = pd.read_csv(os.path.join(OUT, 'eer_v4_truncamiento.csv')); T['ola'] = T.ola.astype(str)
    S = S.merge(T[['CNT', 'ola', 'U', 'b']], on=['CNT', 'ola'])
    S['b_nac'] = S.b + (S.s_nac - S.s_onu) / S.U
    S.to_csv(os.path.join(OUT, 'eer_v21_nacionales_s.csv'), index=False)
    pd.set_option('display.width', 220)
    print(S[['CNT', 'ola', 'tipo', 'fechas', 's_onu', 's_nac', 'dif_pp', 'U', 'b', 'b_nac']].round(4).to_string(index=False))
    print(S.groupby('ola').agg(n=('CNT', 'size'), dif_media=('dif_pp', 'mean'), dif_abs=('dif_pp', lambda x: x.abs().mean()),
                               dif_max=('dif_pp', lambda x: x.abs().max()), mayor=('dif_pp', lambda x: int((x > 0).sum()))).round(3))
    ok = S[S.U >= .03]
    print('b (país con ≥ 3 % sin cubrir):'); print(ok.groupby('ola')[['b', 'b_nac']].mean().round(4))
    # todos los países con registro u oficial: Eurostat + nacionales
    A = pd.concat([E[['CNT', 'ola', 's_onu', 'U', 'b']].assign(s_reg=E.s_eu, fuente='Eurostat'),
                   S[['CNT', 'ola', 's_onu', 'U', 'b']].assign(s_reg=S.s_nac, fuente='nacional')])
    A['dif_pp'] = 100 * (A.s_reg - A.s_onu); A['b_reg'] = A.b + (A.s_reg - A.s_onu) / A.U
    A.to_csv(os.path.join(OUT, 'eer_v21_todos_registros_s.csv'), index=False)
    print('Eurostat + nacionales:'); print(A.groupby('ola').agg(n=('CNT', 'size'), dif_media=('dif_pp', 'mean'), mayor=('dif_pp', lambda x: int((x > 0).sum()))).round(3))
    print(A[A.U >= .03].groupby('ola')[['b', 'b_reg']].mean().round(4))


def brecha():
    """Brecha corregida en matemáticas con s de la ONU y con la cifra oficial (estimación puntual, 10 VP), como 28."""
    A = pd.read_csv(os.path.join(OUT, 'eer_v21_todos_registros_s.csv')); A['ola'] = A.ola.astype(str)
    P = s21.poblacion(); P['ola'] = P.ola.astype(str); A = A.merge(P[['CNT', 'ola', 'N']], on=['CNT', 'ola']); filas = []
    for ola in OLAS:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for _, r in A[A.ola == ola].iterrows():
            s = d[d.CNT == r.CNT]
            if not len(s): continue
            w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
            for nom, sh in [('onu', r.s_onu), ('reg', r.s_reg)]:
                x = np.mean([s21.corr(s[f'PV{i}MATH'].values.astype(float), w, ch, r.N, sh)[:4] for i in range(1, 11)], 0)
                filas.append({'ola': ola, 'CNT': r.CNT, 'fuente': r.fuente, 's': nom, 'obs': x[0], 'p25': x[1], 'p10': x[2], 'p10s': x[3]})
    B = pd.DataFrame(filas).pivot_table(index=['CNT', 'ola', 'fuente'], columns='s', values=['obs', 'p25', 'p10', 'p10s']).reset_index()
    B.to_csv(os.path.join(OUT, 'eer_v21_nacionales_brecha.csv'), index=False)
    for k in ['p25', 'p10', 'p10s']:
        B[(k, 'dif')] = B[(k, 'reg')] - B[(k, 'onu')]
    print(B.groupby('ola')[[('obs', 'onu'), ('p10', 'onu'), ('p10', 'reg'), ('p25', 'dif'), ('p10', 'dif'), ('p10s', 'dif')]].mean().round(2))
    panel = set.intersection(*[set(B[B.ola == o].CNT) for o in OLAS])
    Pn = B[B.CNT.isin(panel)]
    for k in ['obs', 'p25', 'p10', 'p10s']:
        for f in (['onu'] if k == 'obs' else ['onu', 'reg']):
            x = Pn.pivot(index='CNT', columns='ola', values=(k, f))
            print(k, f, 'n', len(x), 'cambio 2015-2025', round((x['2025'] - x['2015']).mean(), 2), '| 2022-2025', round((x['2025'] - x['2022']).mean(), 2))



def brecha_ee():
    """Parte C (revisión de la v22): brecha corregida en matemáticas con la s oficial y con la de la ONU, con 10 VP y 80
    réplicas BRR-Fay (como la Tabla 2), y su cambio 2015-2025 y 2022-2025 en los 37 países del panel, olas
    independientes. Salida: salidas/eer_v22_oficial_brecha_ee.csv."""
    e = s21.e; A = pd.read_csv(os.path.join(OUT, 'eer_v21_todos_registros_s.csv')); A['ola'] = A.ola.astype(str)
    P = s21.poblacion(); P['ola'] = P.ola.astype(str); A = A.merge(P[['CNT', 'ola', 'N']], on=['CNT', 'ola']); filas = []
    for ola in OLAS:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for _, r in A[A.ola == ola].iterrows():
            s = d[d.CNT == r.CNT].reset_index(drop=True)
            if not len(s): continue
            w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
            Y = s[[f'PV{i}MATH' for i in range(1, 11)]].values.astype(float)
            for nom, sh in [('onu', r.s_onu), ('reg', r.s_reg)]:
                pts = np.array([s21.corr(Y[:, i], w0, ch, r.N, sh)[:4] for i in range(10)])
                reps = np.array([s21.corr(Y[:, 0], R[:, j], ch, r.N, sh)[:4] for j in range(80)])
                est, ee, _ = e.rubin(pts, reps)
                fila = {'ola': ola, 'CNT': r.CNT, 's': nom}
                for k, a_, b_ in zip(['obs', 'p25', 'p10', 'p10s'], est, ee): fila[k], fila[k + '_ee'] = a_, b_
                filas.append(fila)
        print(ola, flush=True); del d
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_v22_oficial_brecha_ee.csv'), index=False)
    panel = set.intersection(*[set(T[T.ola == o].CNT) for o in OLAS])
    for nom in ['onu', 'reg']:
        X = T[(T.s == nom) & T.CNT.isin(panel)]
        for k in ['obs', 'p25', 'p10', 'p10s']:
            v = X.pivot(index='CNT', columns='ola', values=k); se = X.pivot(index='CNT', columns='ola', values=k + '_ee')
            n = len(v)
            for b0 in ['2015', '2022']:
                ch_ = (v['2025'] - v[b0]).mean(); sech = np.sqrt((se['2025'] ** 2 + se[b0] ** 2).sum()) / n
                print(nom, k, f'{b0}-2025', 'n', n, 'cambio', round(ch_, 2), 'ee', round(sech, 2), 'z', round(ch_ / sech, 2))
        X25 = T[(T.s == nom) & (T.ola == '2025')]
        for k in ['p25', 'p10', 'p10s']:
            print(nom, k, '2025 nivel', round(X25[k].mean(), 2), 'ee', round(np.sqrt((X25[k + '_ee'] ** 2).sum()) / len(X25), 2))


if __name__ == '__main__':
    brecha_ee() if 'c' in sys.argv[1:] else brecha() if 'b' in sys.argv[1:] else main()
