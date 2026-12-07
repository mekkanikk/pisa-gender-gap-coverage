#!/usr/bin/env python3
"""Composición por sexo de la población de 15 años que PISA 2025 no cubre (17-oct-2026).
No cubiertos de cada sexo = población de 15 años × cuota de ese sexo (ONU, WPP 2024, media de
las edades 15 y 16 en 2025, pues la cohorte PISA va de 15 años y 3 meses a 16 y 2 meses)
− suma de pesos PISA de ese sexo. Población total: la de la Tabla I.A2.1 (col. 1), la que usa
la OCDE para el CI3. b = cuota de chicos entre los no cubiertos; EE por BRR (80 réplicas, Fay).
MALE = 0 incluye la categoría «otro» de 14 sistemas (pequeña). Se compara b con b* (cuota que
anula d14, script 18b) y se recalcula d14 con la b real (script 18, a = 0,25 y 0,4).
Fuente ONU: fuentes/wpp2024/wpp2024_edad14_16_2024_2026.csv (WPP2024 PopulationBySingleAgeSex).
"""
import os, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
c18 = mod('c18', '18_cota_todos.py'); e = c18.e; s12 = c18.s12


def tabla_pob():
    t = pd.read_excel(os.path.join(BASE, 'fuentes', 'OCDE_PISA2025_TablaI_A2_1_cobertura.xlsx'),
                      sheet_name='Table I.A2.1', header=None)
    f = []
    for _, r in t.iloc[9:].iterrows():
        nom = str(r[0]).strip().rstrip('*').strip()
        if nom in s12.ISO:
            f.append({'CNT': s12.ISO[nom], 'pob': float(r[1]), 'matric': float(r[2]), 'pesos': float(r[3])})
    return pd.DataFrame(f)


def main():
    w = pd.read_csv(os.path.join(BASE, 'fuentes', 'wpp2024', 'wpp2024_edad14_16_2024_2026.csv'))
    w = w[(w.Time == 2025) & w.AgeGrp.astype(str).isin(['15', '16'])].groupby('ISO3_code')[['PopMale', 'PopTotal']].sum()
    cuota_onu = (w.PopMale / w.PopTotal).rename('cuota_onu')
    P = tabla_pob().set_index('CNT').join(cuota_onu)
    d = e.cargar(); B = pd.read_csv(os.path.join(OUT, 'eer_cota_cuota_chicos.csv')).set_index('CNT')
    filas = []
    for c in B.index:
        s = d[d.CNT == c]; ch = s.MALE.values == 1; pob, q = P.loc[c, 'pob'], P.loc[c, 'cuota_onu']
        def b(wt):
            U = pob - wt.sum(); return (pob * q - wt[ch].sum()) / U
        w0 = s.W_FSTUWT.values.astype(float); b0 = b(w0)
        reps = np.array([b(s[f'W_FSTURWT{j}'].values.astype(float)) for j in range(1, 81)])
        filas.append({'CNT': c, 'U': 1 - w0.sum() / pob, 'cuota_onu': q,
                      'cuota_chicos_pisa': w0[ch].sum() / w0.sum(), 'b_real': b0,
                      'b_real_ee': np.sqrt(0.05 * np.sum((reps - b0) ** 2)),
                      'no_matric_pct': 100 * max(0, 1 - P.loc[c, 'matric'] / pob)})
    R = pd.DataFrame(filas).set_index('CNT').join(B.drop(columns='U'))
    s = d[d.CNT.isin(R.index) & d.ESCS.notna()]
    for a in (0.25, 0.4):
        for dom in e.DOM:
            R[f'{dom}_d14_breal_a{a}'] = np.nan
    for c in R.index:
        sc = s[s.CNT == c].reset_index(drop=True); U, bb = R.loc[c, 'U'], float(np.clip(R.loc[c, 'b_real'], 0, 1))
        for a in (0.25, 0.4):
            aj = c18.d14_aj(sc, U * a * bb, U * a * (1 - bb))
            for dom in e.DOM:
                R.loc[c, f'{dom}_d14_breal_a{a}'] = aj[dom]
        print(c, round(R.loc[c, 'b_real'], 3), flush=True)
    R.reset_index().to_csv(os.path.join(OUT, 'eer_no_cubiertos_sexo.csv'), index=False)
    pd.set_option('display.width', 220)
    print(R[['U', 'no_matric_pct', 'cuota_onu', 'cuota_chicos_pisa', 'b_real', 'b_real_ee', 'READ_bstar_a0.4']]
          .sort_values('b_real').round(3).to_string())
    print('\nb real: media', R.b_real.mean().round(3), 'mediana', R.b_real.median().round(3),
          '| ponderada por no cubiertos', np.average(R.b_real, weights=R.U * tabla_pob().set_index('CNT').loc[R.index, 'pob']).round(3))
    T = pd.read_csv(os.path.join(OUT, 'eer_paises.csv')).set_index('CNT')
    for dom in e.DOM:
        se = np.sqrt((T.loc[R.index, f'{dom}_d14_ee'] ** 2).sum()) / len(R)
        for a in (0.25, 0.4):
            v = R[f'{dom}_d14_breal_a{a}']
            print(dom, f'a={a}', 'd14 ajustado media', round(v.mean(), 2), 'z aprox', round(v.mean() / se, 2),
                  'positivos', int((v > 0).sum()), '| b_real < b*:', int((R.b_real < R[f'{dom}_bstar_a{a}']).sum()))


if __name__ == '__main__':
    main()
