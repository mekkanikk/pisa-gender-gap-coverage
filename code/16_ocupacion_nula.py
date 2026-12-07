#!/usr/bin/env python3
"""¿Por qué la ocupación de los padres (HISEI) no muestra el desplazamiento y la educación
(PAREDINT) sí? PISA 2018, 2022 y 2025, 37-38 OCDE. Cuatro contrastes:
 H1 muestra: todo se estima en la muestra común con ESCS, PAREDINT, HISEI y HOMEPOS no vacíos;
    si en ella el ESCS también se anula, era la muestra.
 H2 dato: % vacío por sexo y correlación HISEI-PAREDINT por sexo.
 H3 forma: desplazamiento Q1−Q4 con cuartiles de HISEI.
 H4 sustancia: carrera de caballos, puntuación ~ chico + zE + zO + chico·zE + chico·zO.
Signo como en 11: −β(chico × z) > 0 = la desventaja pesa más sobre las chicas. Se dan además
las pendientes por sexo (puntos por DT de ventaja). 10 VP + 80 BRR-Fay.
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(BASE); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
F = {'2018': os.path.join(RAIZ, 'PISA2018', 'STU', 'CY07_MSU_STU_QQQ.sav'),
     '2022': os.path.join(RAIZ, 'PISA2022', 'CY08MSP_STU_QQQ.SAV')}
M4 = ['ESCS', 'PAREDINT', 'HISEI', 'HOMEPOS']


def cargar(ola):
    if ola == '2025':
        return pd.read_pickle(os.path.join(OUT, 'eer_2025.pkl'))
    p = os.path.join(OUT, f'eer_ocup_{ola}.pkl')
    if os.path.exists(p):
        return pd.read_pickle(p)
    cols = ['CNT', 'ST004D01T', 'W_FSTUWT'] + M4 + e.RW + sum(e.PV.values(), [])
    d, _ = pyreadstat.read_sav(F[ola], usecols=cols)
    d = d[d.CNT.isin(e.OCDE) & d.ST004D01T.isin([1, 2])].copy()
    d['MALE'] = (d.ST004D01T == 2).astype(int); d = d.drop(columns='ST004D01T')
    for c in M4:
        d.loc[d[c] >= 95, c] = np.nan
    for c in e.RW + ['W_FSTUWT'] + M4 + sum(e.PV.values(), []):
        d[c] = d[c].astype('float32')
    d.to_pickle(p)
    return d


def pais(s):
    w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float)
    ch_all = s.MALE.values == 1
    r = {}
    for c in M4:   # H2: vacíos por sexo, sobre la muestra completa
        miss = s[c].isna().values
        r[f'vacio_{c}_chicos'] = 100 * np.average(miss[ch_all], weights=w0[ch_all])
        r[f'vacio_{c}_chicas'] = 100 * np.average(miss[~ch_all], weights=w0[~ch_all])
    ok = s[M4].notna().all(1).values
    if ok.sum() < 1000:
        return None
    t = s[ok].reset_index(drop=True); w = w0[ok]; Rr = R[ok]; ch = (t.MALE.values == 1).astype(float)
    z = {c: e.zstd(t[c].values.astype(float), w) for c in M4}
    for nm, g in [('chicos', ch == 1), ('chicas', ch == 0)]:
        r[f'corr_HISEI_PAREDINT_{nm}'] = np.corrcoef(t.HISEI.values[g], t.PAREDINT.values[g])[0, 1]
    qH = e.cuart(t.HISEI.values.astype(float), w)
    G = {k: (qH == a) & (ch == b) for k, (a, b) in {'1c': (1, 1), '1f': (1, 0), '4c': (4, 1), '4f': (4, 0)}.items()}
    X1 = {c: np.column_stack([np.ones(len(t)), ch, z[c], ch * z[c]]) for c in M4}
    Xh = np.column_stack([np.ones(len(t)), ch, z['PAREDINT'], z['HISEI'], ch * z['PAREDINT'], ch * z['HISEI']])
    nombres = []
    for d in e.DOM:
        nombres += [f'{d}_shift_{c}' for c in M4] + [f'{d}_pend_chicas_{c}' for c in M4] + \
                   [f'{d}_pend_chicos_{c}' for c in M4] + [f'{d}_d14_HISEIq', f'{d}_carrera_PAREDINT', f'{d}_carrera_HISEI']

    def f(Y, ww):
        out = []
        for i in range(3):
            y = Y[:, i]; b = {c: e.wls(X1[c], y, ww) for c in M4}
            out += [-b[c][3] for c in M4] + [b[c][2] for c in M4] + [b[c][2] + b[c][3] for c in M4]
            m = lambda k: np.average(y[G[k]], weights=ww[G[k]])
            out.append((m('1c') - m('1f')) - (m('4c') - m('4f')))
            bh = e.wls(Xh, y, ww); out += [-bh[4], -bh[5]]
        return np.array(out)

    P = [t[[e.PV[d][i] for d in e.DOM]].values.astype(float) for i in range(10)]
    pts = np.array([f(P[i], w) for i in range(10)])
    reps = np.array([f(P[0], Rr[:, j]) for j in range(80)])
    est, ee, _ = e.rubin(pts, reps)
    r.update(dict(zip(nombres, est))); r.update({k + '_ee': v for k, v in zip(nombres, ee)})
    r['n_comun'] = int(ok.sum()); r['pct_comun'] = 100 * ok.mean()
    return r


def main():
    todo = []
    for ola in ['2025', '2022', '2018']:
        d = cargar(ola)
        for c in e.OCDE:
            s = d[d.CNT == c].reset_index(drop=True)
            if len(s) == 0: continue
            r = pais(s)
            if r is None:
                print(ola, c, 'sin muestra común'); continue
            r['ola'] = ola; r['CNT'] = c; todo.append(r)
        print(ola, 'hecho', flush=True); del d
    T = pd.DataFrame(todo); T.to_csv(os.path.join(OUT, 'eer_ocupacion_paises.csv'), index=False)
    lin = []
    for ola, S in T.groupby('ola'):
        for c in [x for x in S.columns if x + '_ee' in S.columns]:
            v = S[[c, c + '_ee']].dropna(); m = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
            lin.append({'ola': ola, 'var': c, 'n': len(v), 'media': m, 'z': m / se,
                        'sig_pos': int((v.iloc[:, 0] / v.iloc[:, 1] > 1.96).sum()),
                        'sig_neg': int((v.iloc[:, 0] / v.iloc[:, 1] < -1.96).sum())})
        for c in [x for x in S.columns if x.startswith(('vacio_', 'corr_', 'pct_comun'))]:
            lin.append({'ola': ola, 'var': c, 'n': S[c].notna().sum(), 'media': S[c].mean()})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_ocupacion_resumen.csv'), index=False)
    pd.set_option('display.width', 200); pd.set_option('display.max_rows', 300)
    print(M.pivot_table(index='var', columns='ola', values=['media', 'z']).round(2).to_string())


if __name__ == '__main__':
    main()
