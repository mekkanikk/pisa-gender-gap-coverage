#!/usr/bin/env python3
"""Material suplementario del v11: exporta los resultados por país que hay detrás de las medias OCDE de las
Tablas 1-7 (y de la 5 por país, con ΔLB y ΔUB) a CSV con nombres de columna en inglés, en EER-supplementary-data/."""
import os, re, numpy as np, pandas as pd
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas'); DST = os.path.join(BASE, 'EER-supplementary-data')
os.makedirs(DST, exist_ok=True)
TOK = [('ola', 'cycle'), ('CNT', 'country'), ('dom', 'domain'), ('muestra', 'sample'), ('peso', 'weight_share'),
       ('noevaluados', 'non_takers'), ('evaluados', 'domain_takers'), ('todos', 'all'), ('dos_horas', 'two_hour_forms'),
       ('media_dt', 'mean_in_sd'), ('media', 'mean'), ('ratio_sd', 'sd_ratio'), ('ratio_dt', 'sd_ratio'),
       ('p25_pais', 'corr_p25_country'), ('p10_pais', 'corr_p10_country'), ('p10_sexo', 'corr_p10_own_sex'),
       ('cuota_onu', 's_un'), ('cuota_part', 'boy_share_participants'), ('obs', 'observed'),
       ('manski', 'restricted_support'), ('mono', 'below_median'), ('t_lee', 't_signed'), ('lee', 'trim'),
       ('fe_sexo', 'school_sex_fe'), ('fe', 'school_fe'), ('d14', 'q1_q4'), ('cont', 'continuous'),
       ('s_onu', 's_un'), ('s_eu', 's_eurostat'), ('dif_pp', 'diff_pp'), ('b_eu', 'b_eurostat'),
       ('ev_p90_p10', 'takers_p90_minus_p10'), ('cuna', 'wedge_full_minus_takers'), ('U', 'uncovered_share'), ('n', 'n_students')]
VAL = {'todos': 'all', 'evaluados': 'domain_takers', 'noevaluados': 'non_takers', 'dos_horas': 'two_hour_forms'}


def en(c):
    parts = c.split('_'); out = []; i = 0
    s = c
    for a, b in TOK:
        s = re.sub(rf'(?<![A-Za-z]){re.escape(a)}(?![A-Za-z])', b, s)
    return s.replace('_ee', '_se').replace('school_sex_school_fe', 'school_sex_fe').replace('cob_', 'coverage_symmetric_scaling_')


def exporta(src, dst, filtro=None):
    d = pd.read_csv(os.path.join(OUT, src))
    if filtro is not None: d = filtro(d)
    d.columns = [en(c) for c in d.columns]
    for c in d.columns:
        if d[c].dtype == object: d[c] = d[c].replace(VAL)
    d.to_csv(os.path.join(DST, dst), index=False, float_format='%.4f'); return d


F = [('eer_brecha_general_olas_paises.csv', 'S2_gaps_full_sample_by_country_cycle_domain.csv', None),
     ('eer_brecha_evaluados_paises.csv', 'S3_gaps_domain_takers_2025_by_country.csv', None),
     ('eer_v4_tendencia_evaluados_paises.csv', 'S4_mathematics_trend_full_and_takers_by_country.csv', None),
     ('eer_cobertura_olas_paises.csv', 'S5_coverage_scenarios_by_country_cycle_domain.csv', None),
     ('eer_cotas_peor_caso_paises.csv', 'S6_bounds_by_country_cycle_domain.csv', None),
     ('eer_cobertura_evaluados_paises.csv', 'S8_domain_takers_scenarios_and_bounds_2025.csv', None),
     ('eer_v4_eurostat_s.csv', 'S9_eurostat_sensitivity_by_country.csv', None),
     ('eer_v9_contrastes_paises.csv', 'S11_tail_and_wedge_contrasts_by_country.csv', None)]
for a, b, f in F: exporta(a, b, f)

# S7: Tabla 5 por país (matemáticas): cotas por ola, ΔLB, ΔUB, sexo recortado y t
A = pd.read_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv')); A['ola'] = A.ola.astype(str); A = A[A.dom == 'MATH']
panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']]); A = A[A.CNT.isin(panel)]
filas = []
for c, x in A.groupby('CNT'):
    x = x.set_index('ola')
    for base in ['2015', '2022']:
        r = {'country': c, 'base_cycle': base}
        for par, nom in [('lee', 'mean'), ('lee_p10', 'p10'), ('lee_p90', 'p90')]:
            for o in [base, '2025']:
                r[f'{nom}_LB_{o if o == "2025" else "base"}'] = x.loc[o, par + '_lo']; r[f'{nom}_UB_{o if o == "2025" else "base"}'] = x.loc[o, par + '_hi']
            r[f'{nom}_dLB'] = x.loc['2025', par + '_lo'] - x.loc[base, par + '_lo']; r[f'{nom}_dUB'] = x.loc['2025', par + '_hi'] - x.loc[base, par + '_hi']
            r[f'{nom}_dLB_se'] = np.hypot(x.loc['2025', par + '_lo_ee'], x.loc[base, par + '_lo_ee'])
            r[f'{nom}_dUB_se'] = np.hypot(x.loc['2025', par + '_hi_ee'], x.loc[base, par + '_hi_ee'])
        for o, k in [(base, 'base'), ('2025', '2025')]:
            r[f't_{k}'] = abs(x.loc[o, 't_lee']); r[f'trimmed_sex_{k}'] = 'girls' if x.loc[o, 't_lee'] >= 0 else 'boys'
        filas.append(r)
pd.DataFrame(filas).to_csv(os.path.join(DST, 'S7_trend_bounds_mathematics_by_country.csv'), index=False, float_format='%.4f')

# S10: origen familiar por país (2025)
T = pd.read_csv(os.path.join(OUT, 'eer_paises.csv'))
for k in [c for c in T.columns if c.endswith('_fe') or c.endswith('_fe_ee')]:
    T.loc[T.CNT.isin(['ISL', 'LUX']), k] = np.nan
X = T.merge(pd.read_csv(os.path.join(OUT, 'eer_v4_tabla5_paises.csv')), on='CNT', how='outer') \
     .merge(pd.read_csv(os.path.join(OUT, 'eer_v8_fe_sexo_paises.csv')).rename(columns=lambda c: c if c == 'CNT' else 'sx_' + c), on='CNT', how='outer') \
     .merge(pd.read_csv(os.path.join(OUT, 'eer_v6_tabla7_sexo_paises.csv')).rename(columns=lambda c: c if c == 'CNT' else 'coverage_' + c), on='CNT', how='outer')
X.columns = [en(c).replace('sx_', 'v8_') for c in X.columns]
X.to_csv(os.path.join(DST, 'S10_family_background_by_country_2025.csv'), index=False, float_format='%.4f')
for f in sorted(os.listdir(DST)):
    d = pd.read_csv(os.path.join(DST, f)); print(f, d.shape, list(d.columns)[:8])
