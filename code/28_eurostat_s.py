#!/usr/bin/env python3
"""Contraste de la cuota de chicos de 15-16 años de la ONU (WPP 2024) con los registros de Eurostat
(demo_pjan, población a 1 de enero) y matrícula a los 15 años por sexo (educ_uoe_enra02), cuarta revisión.
s de Eurostat para la ola t: media de 1-ene-t y 1-ene-(t+1) cuando existen (la ONU da 1-jul-t)."""
import os, json, numpy as np, pandas as pd, importlib.util
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas'); F = os.path.join(BASE, 'fuentes', 'eurostat')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
s21 = mod('s21', '21_cobertura_olas_y_revision.py')
ISO = dict(AT='AUT', BE='BEL', CZ='CZE', DK='DNK', EE='EST', FI='FIN', FR='FRA', DE='DEU', EL='GRC', HU='HUN', IS='ISL',
           IE='IRL', IT='ITA', LV='LVA', LT='LTU', LU='LUX', NL='NLD', NO='NOR', PL='POL', PT='PRT', SK='SVK', SI='SVN',
           ES='ESP', SE='SWE', CH='CHE', TR='TUR', UK='GBR')


def leer(f):
    j = json.load(open(os.path.join(F, f))); dims = j['id']; tam = j['size']
    cats = [sorted(j['dimension'][d]['category']['index'].items(), key=lambda x: x[1]) for d in dims]
    filas = []
    for k, v in j['value'].items():
        k = int(k); idx = []
        for t in reversed(tam): idx.append(k % t); k //= t
        idx = idx[::-1]; filas.append({d: cats[i][idx[i]][0] for i, d in enumerate(dims)} | {'v': v})
    return pd.DataFrame(filas)


def main():
    p = leer('demo_pjan_15_16.json'); p = p[p.geo.isin(ISO)]
    p = p.pivot_table(index=['geo', 'time'], columns='sex', values='v', aggfunc='sum')   # suma 15 + 16
    p['s_eu'] = p.M / (p.M + p.F); p = p.reset_index(); p['time'] = p.time.astype(int)
    P = s21.poblacion(); filas = []
    for _, r in P.iterrows():
        g = [k for k, v in ISO.items() if v == r.CNT]
        if not g: continue
        x = p[(p.geo == g[0]) & p.time.isin([int(r.ola), int(r.ola) + 1])]
        if len(x): filas.append({'CNT': r.CNT, 'ola': r.ola, 's_onu': r.s, 's_eu': x.s_eu.mean(), 'N': r.N})
    S = pd.DataFrame(filas); S['dif_pp'] = 100 * (S.s_eu - S.s_onu)
    # efecto en b: b = U_c/U con U_c = N·s − W_c; cambiar s mueve U_c en N·Δs
    T = pd.read_csv(os.path.join(OUT, 'eer_v4_truncamiento.csv')); T['ola'] = T.ola.astype(str)
    S = S.merge(T[['CNT', 'ola', 'U', 'b']], on=['CNT', 'ola'])
    S['b_eu'] = S.b + (S.s_eu - S.s_onu) / S.U
    S.to_csv(os.path.join(OUT, 'eer_v4_eurostat_s.csv'), index=False)
    pd.set_option('display.width', 200)
    print(S.groupby('ola').agg(n=('CNT', 'size'), dif_media=('dif_pp', 'mean'), dif_abs=('dif_pp', lambda x: x.abs().mean()),
                               dif_max=('dif_pp', lambda x: x.abs().max())).round(3))
    ok = S[S.U >= .03]
    print(ok.groupby('ola')[['b', 'b_eu']].mean().round(4))
    print('2025 detalle:'); print(S[S.ola == '2025'][['CNT', 's_onu', 's_eu', 'dif_pp', 'U', 'b', 'b_eu']].round(4).to_string(index=False))
    # matrícula a los 15 años por sexo
    m = leer('enra02_15_16.json'); m = m[m.geo.isin(ISO) & (m.isced11 == 'ED0-8') & (m.age == 'Y15')]
    m = m.pivot_table(index=['geo', 'time'], columns='sex', values='v').reset_index()
    q = leer('demo_pjan_15_16.json'); q = q[q.age == 'Y15'].pivot_table(index=['geo', 'time'], columns='sex', values='v').reset_index()
    M = m.merge(q, on=['geo', 'time'], suffixes=('_mat', '_pob'))
    M['fuera_M'] = 1 - M.M_mat / M.M_pob; M['fuera_F'] = 1 - M.F_mat / M.F_pob
    M['cuota_chicos_fuera'] = (M.M_pob - M.M_mat) / ((M.M_pob - M.M_mat) + (M.F_pob - M.F_mat))
    M.to_csv(os.path.join(OUT, 'eer_v4_eurostat_matricula.csv'), index=False)
    print(M.groupby('time')[['fuera_M', 'fuera_F']].mean().round(4))
    print(M[(M.fuera_M > .01) | (M.fuera_F > .01)].groupby('time').cuota_chicos_fuera.agg(['size', 'mean', 'median']).round(3))


if __name__ == '__main__':
    main()


def brecha():
    """Brecha corregida en matemáticas con s de la ONU y de Eurostat (estimación puntual, 10 VP)."""
    e = s21.e; S = pd.read_csv(os.path.join(OUT, 'eer_v4_eurostat_s.csv')); S['ola'] = S.ola.astype(str); filas = []
    for ola in ['2015', '2018', '2022', '2025']:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        for _, r in S[S.ola == ola].iterrows():
            s = d[d.CNT == r.CNT]; w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
            for nom, sh in [('onu', r.s_onu), ('eu', r.s_eu)]:
                x = np.mean([s21.corr(s[f'PV{i}MATH'].values.astype(float), w, ch, r.N, sh)[:4] for i in range(1, 11)], 0)
                filas.append({'ola': ola, 'CNT': r.CNT, 's': nom, 'obs': x[0], 'p25': x[1], 'p10': x[2], 'p10s': x[3]})
    B = pd.DataFrame(filas).pivot_table(index=['CNT', 'ola'], columns='s', values=['obs', 'p25', 'p10', 'p10s']).reset_index()
    B.to_csv(os.path.join(OUT, 'eer_v4_eurostat_brecha.csv'), index=False)
    for k in ['p25', 'p10', 'p10s']:
        B[(k, 'dif')] = B[(k, 'eu')] - B[(k, 'onu')]
    print(B.groupby('ola')[[('obs', 'onu'), ('p10', 'onu'), ('p10', 'eu'), ('p25', 'dif'), ('p10', 'dif'), ('p10s', 'dif')]].mean().round(2))
    panel = set.intersection(*[set(B[B.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']])
    Pn = B[B.CNT.isin(panel)]
    for k in ['obs', 'p25', 'p10', 'p10s']:
        for f in (['onu'] if k == 'obs' else ['onu', 'eu']):
            x = Pn.pivot(index='CNT', columns='ola', values=(k, f))
            print(k, f, 'n', len(x), 'cambio 2015-2025', round((x['2025'] - x['2015']).mean(), 2), '| 2022-2025', round((x['2025'] - x['2022']).mean(), 2))


if __name__ == '__main__':
    brecha()
