#!/usr/bin/env python3
"""Persistencia del desplazamiento de la brecha chico − chica por origen: PISA 2015, 2018, 2022, 2025.

Mismas medidas principales que en 11 (solo con ESCS): d14 (cuartiles), cont (pendiente
continua), fe (con efectos fijos de centro), p10 y p50. Signo: > 0 = la desventaja pesa más
sobre las chicas. Método PISA: 10 VP + 80 BRR-Fay en todas las olas (desde 2015 hay 10 VP).
Sexo: ST004D01T en 2015-2022; MALE en 2025 (ver 01).
⚠️ El ESCS de 2015-2022 incluye los libros en casa, que las chicas declaran más; el de 2025
no. ⚠️ La lectura de España en 2018 no se publicó (respuesta inverosímil): se excluye.
La composición OCDE cambia (Colombia, Lituania y Costa Rica entran después de 2015): las
medias se dan sobre los países disponibles en cada ola y sobre el panel común.
"""
import os, numpy as np, pandas as pd, pyreadstat, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); RAIZ = os.path.dirname(BASE); OUT = os.path.join(BASE, 'salidas')
sp = importlib.util.spec_from_file_location('e', os.path.join(BASE, '11_eer_analisis.py'))
e = importlib.util.module_from_spec(sp); sp.loader.exec_module(e)
F = {'2015': os.path.join(RAIZ, 'PISA_SERIE', 'bruto', 'CY6_MS_CMB_STU_QQQ.sav'),
     '2018': os.path.join(RAIZ, 'PISA2018', 'STU', 'CY07_MSU_STU_QQQ.sav'),
     '2022': os.path.join(RAIZ, 'PISA2022', 'CY08MSP_STU_QQQ.SAV')}
MED = ['d14', 'cont', 'fe', 'p10', 'p50']


def cargar(ola):
    if ola == '2025':
        return pd.read_pickle(os.path.join(OUT, 'eer_2025.pkl'))
    p = os.path.join(OUT, f'eer_{ola}.pkl')
    if os.path.exists(p):
        return pd.read_pickle(p)
    cols = ['CNT', 'CNTSCHID', 'ST004D01T', 'ESCS', 'W_FSTUWT'] + e.RW + sum(e.PV.values(), [])
    d, _ = pyreadstat.read_sav(F[ola], usecols=cols)
    d = d[d.CNT.isin(e.OCDE) & d.ST004D01T.isin([1, 2])].copy()
    d['MALE'] = (d.ST004D01T == 2).astype(int)
    d.loc[d.ESCS >= 95, 'ESCS'] = np.nan
    for c in e.RW + ['W_FSTUWT', 'ESCS'] + sum(e.PV.values(), []):
        d[c] = d[c].astype('float32')
    d = d.drop(columns='ST004D01T'); d.to_pickle(p)
    return d


def estad(s):
    w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float)
    ch = (s.MALE.values == 1).astype(float); sch = pd.factorize(s.CNTSCHID)[0]
    z = e.zstd(s.ESCS.values.astype(float), w0); q = e.cuart(s.ESCS.values.astype(float), w0)
    ok = ~np.isnan(z); gs = pd.factorize(sch[ok])[0]
    X = np.column_stack([np.ones(ok.sum()), ch[ok], z[ok], ch[ok] * z[ok]])
    g = {k: (q == a) & (ch == b) for k, (a, b) in {'1c': (1, 1), '1f': (1, 0), '4c': (4, 1), '4f': (4, 0)}.items()}

    def f(Y, w):
        out = []
        for di in range(3):
            y = Y[:, di]
            m = lambda k: np.average(y[g[k]], weights=w[g[k]])
            out.append((m('1c') - m('1f')) - (m('4c') - m('4f')))
            out.append(-e.wls(X, y[ok], w[ok])[3])
            Xd = e.demean(np.column_stack([y[ok], X[:, 1:]]), gs, w[ok])
            out.append(-e.wls(Xd[:, 1:], Xd[:, 0], w[ok])[2])
            for p in (0.1, 0.5):
                qq = lambda k: e.wq(y[g[k]], w[g[k]], p)
                out.append((qq('1c') - qq('1f')) - (qq('4c') - qq('4f')))
        return np.array(out)

    P = [s[[e.PV[d][i] for d in e.DOM]].values.astype(float) for i in range(10)]
    pts = np.array([f(P[i], w0) for i in range(10)])
    reps = np.array([f(P[0], R[:, j]) for j in range(80)])
    est, ee, _ = e.rubin(pts, reps)
    return est, ee


def main():
    filas = []
    for ola in ['2015', '2018', '2022', '2025']:
        d = cargar(ola)
        for c in e.OCDE:
            s = d[d.CNT == c].reset_index(drop=True)
            if s.ESCS.notna().sum() < 1000 or s.CNTSCHID.isna().all():
                continue
            est, ee = estad(s); r = {'ola': ola, 'CNT': c}; i = 0
            for dom in e.DOM:
                for k in MED:
                    r[f'{dom}_{k}'], r[f'{dom}_{k}_ee'] = est[i], ee[i]; i += 1
            if ola == '2018' and c == 'ESP':
                for k in MED:
                    r[f'READ_{k}'] = r[f'READ_{k}_ee'] = np.nan
            filas.append(r)
        print(ola, 'hecho', flush=True)
        del d
    T = pd.DataFrame(filas); T.to_csv(os.path.join(OUT, 'eer_olas_paises.csv'), index=False)
    panel = set.intersection(*[set(T[T.ola == o].CNT) for o in T.ola.unique()])
    lin = []
    for ola, S in T.groupby('ola'):
        for nombre, SS in [('todos', S), ('panel', S[S.CNT.isin(panel)])]:
            for dom in e.DOM:
                for k in MED:
                    v = SS[[f'{dom}_{k}', f'{dom}_{k}_ee']].dropna()
                    m = v.iloc[:, 0].mean(); se = np.sqrt((v.iloc[:, 1] ** 2).sum()) / len(v)
                    esp = S.loc[S.CNT == 'ESP', [f'{dom}_{k}', f'{dom}_{k}_ee']]
                    lin.append({'ola': ola, 'grupo': nombre, 'n': len(v), 'dom': dom, 'medida': k,
                                'media': m, 'ee': se, 'z': m / se,
                                'sig_pos': int((v.iloc[:, 0] / v.iloc[:, 1] > 1.96).sum()),
                                'sig_neg': int((v.iloc[:, 0] / v.iloc[:, 1] < -1.96).sum()),
                                'ESP': esp.iloc[0, 0] if len(esp) else np.nan,
                                'ESP_ee': esp.iloc[0, 1] if len(esp) else np.nan})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_olas_resumen.csv'), index=False)
    pd.set_option('display.width', 220)
    print('panel común:', len(panel), sorted(set(e.OCDE) - panel))
    for k in ['d14', 'cont', 'fe', 'p10', 'p50']:
        print(f'\n== {k}')
        print(M[(M.medida == k)].pivot_table(index=['grupo', 'dom'], columns='ola',
              values=['media', 'z', 'ESP']).round(2).to_string())
    print(M[M.grupo == 'todos'][['ola', 'dom', 'medida', 'n', 'sig_pos', 'sig_neg']].to_string(index=False))


if __name__ == '__main__':
    main()
