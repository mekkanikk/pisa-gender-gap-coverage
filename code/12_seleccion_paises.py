#!/usr/bin/env python3
"""¿Explica la selección muestral el desplazamiento de la brecha chico − chica? PISA 2025, 37 OCDE.

Entre países, metarregresión ponderada por 1/EE² del desplazamiento (salidas/eer_paises.csv,
script 11) sobre:
  (a) 1 − CI3: fracción de los jóvenes de 15 años que la muestra no representa
      (OCDE, Tabla I.A2.1, en fuentes/);
  (b) infra-representación de chicos pobres dentro de la muestra: cuota de chicos (peso)
      en el Q1 de ESCS menos cuota en el Q4;
  (c) brecha de ESCS vacío por sexo (chicos − chicas, puntos porcentuales).
Si la selección (faltan chicos pobres y flojos) fabrica el patrón, (a), (b) y (c) deberían
predecir desplazamientos mayores (en (b), más negativos). Mismo signo que en 11: > 0 = la
desventaja pesa más sobre las chicas.
"""
import os, numpy as np, pandas as pd, importlib.util
from scipy import stats
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
ISO = {'Australia': 'AUS', 'Austria': 'AUT', 'Belgium': 'BEL', 'Canada': 'CAN', 'Chile': 'CHL',
       'Colombia': 'COL', 'Costa Rica': 'CRI', 'Czechia': 'CZE', 'Denmark': 'DNK', 'Estonia': 'EST',
       'Finland': 'FIN', 'France': 'FRA', 'Germany': 'DEU', 'Greece': 'GRC', 'Hungary': 'HUN',
       'Iceland': 'ISL', 'Ireland': 'IRL', 'Israel': 'ISR', 'Italy': 'ITA', 'Japan': 'JPN', 'Korea': 'KOR',
       'Latvia': 'LVA', 'Lithuania': 'LTU', 'Luxembourg': 'LUX', 'Mexico': 'MEX', 'Netherlands': 'NLD',
       'New Zealand': 'NZL', 'Norway': 'NOR', 'Poland': 'POL', 'Portugal': 'PRT', 'Slovak Republic': 'SVK',
       'Slovenia': 'SVN', 'Spain': 'ESP', 'Sweden': 'SWE', 'Switzerland': 'CHE', 'Türkiye': 'TUR',
       'United Kingdom': 'GBR', 'United States': 'USA'}


def ci3():
    t = pd.read_excel(os.path.join(BASE, 'fuentes', 'OCDE_PISA2025_TablaI_A2_1_cobertura.xlsx'),
                      sheet_name='Table I.A2.1', header=None)
    filas = []
    for _, r in t.iloc[9:].iterrows():
        nom = str(r[0]).strip().rstrip('*').strip()
        if nom in ISO:
            filas.append({'CNT': ISO[nom], 'CI3': float(r[4]), 'matric': float(r[2]) / float(r[1])})
    return pd.DataFrame(filas)


def internos(d):
    filas = []
    for c, s in d.groupby("CNT"):
        if s.ESCS.notna().sum() < 1000: continue
        w = s.W_FSTUWT.values.astype(float); ch = s.MALE.values == 1
        q = e.cuart(s.ESCS.values.astype(float), w)
        cuota = lambda g: np.sum(w[g & ch]) / np.sum(w[g])
        miss = s.ESCS.isna().values
        filas.append({'CNT': c, 'cuota_chicos_Q1_menos_Q4': 100 * (cuota(q == 1) - cuota(q == 4)),
                      'sinESCS_chicos_menos_chicas': 100 * (np.average(miss[ch], weights=w[ch]) - np.average(miss[~ch], weights=w[~ch]))})
    return pd.DataFrame(filas)


def metarreg(y, se, x):
    X = np.column_stack([np.ones(len(x)), x]); W = 1 / se ** 2
    XtW = X.T * W; V = np.linalg.inv(XtW @ X); b = V @ XtW @ y
    res = y - X @ b; k = len(y) - 2
    phi = max(1.0, np.sum(W * res ** 2) / k)        # sobredispersión si la hay
    se_b = np.sqrt(np.diag(V) * phi)
    return b[1], se_b[1], b[1] / se_b[1], stats.pearsonr(x, y)[0]


def main():
    T = pd.read_csv(os.path.join(OUT, 'eer_paises.csv'))
    d = pd.read_pickle(os.path.join(OUT, 'eer_2025.pkl'))
    X = ci3().merge(internos(d), on='CNT'); X['no_cubierto'] = 100 * (1 - X.CI3)
    D = T.merge(X, on='CNT'); print('países:', len(D))
    D[['CNT', 'CI3', 'matric', 'cuota_chicos_Q1_menos_Q4', 'sinESCS_chicos_menos_chicas']].to_csv(
        os.path.join(OUT, 'eer_seleccion_paises.csv'), index=False)
    lin = []
    for med in ['d14', 'cont', 'fe', 'p10', 'p50']:
        for dom in e.DOM:
            y, se = D[f'{dom}_{med}'].values, D[f'{dom}_{med}_ee'].values
            for xv in ['no_cubierto', 'cuota_chicos_Q1_menos_Q4', 'sinESCS_chicos_menos_chicas']:
                b, sb, z, r = metarreg(y, se, D[xv].values)
                lin.append({'medida': med, 'dom': dom, 'x': xv, 'pendiente': b, 'ee': sb, 'z': z, 'r': r})
    R = pd.DataFrame(lin); R.to_csv(os.path.join(OUT, 'eer_seleccion_metarreg.csv'), index=False)
    pd.set_option('display.width', 200)
    print(D[['CNT', 'CI3', 'cuota_chicos_Q1_menos_Q4', 'sinESCS_chicos_menos_chicas', 'READ_d14']]
          .sort_values('CI3').round(3).to_string(index=False))
    print(X.drop(columns='CNT').describe().round(3).to_string())
    print(R.round(3).to_string(index=False))


if __name__ == '__main__':
    main()
