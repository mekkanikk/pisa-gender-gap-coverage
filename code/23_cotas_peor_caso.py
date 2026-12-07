#!/usr/bin/env python3
"""Cotas de identificación parcial para la brecha chico − chica con cobertura desigual por sexo
(respuesta a la revisión externa del v1, 17-oct-2026). PISA 2015, 2018, 2022 y 2025, OCDE.
Cobertura por sexo como en 21: π_c = W_c/(N·s), π_f = W_f/(N·(1−s)), truncadas a 1 (Manski); Lee usa π_c/π_f sin truncar.
 (1) Manski, soporte: brecha de la POBLACIÓN de 15 años si los no cubiertos pueden puntuar
     cualquier valor entre el P1 y el P99 del país (cubiertos, ambos sexos). Sin supuestos.
 (2) Manski monótono: los no cubiertos no superan la mediana del país, soporte [P1, P50].
 (3) Lee (2009): brecha entre los «siempre cubiertos». Se recorta del sexo más cubierto la
     fracción t = 1 − π_menor/π_mayor, por abajo (cota inferior si el recortado son las chicas) y
     por arriba. Solo supone que la cobertura es monótona en el sexo dentro del país. Media, P10, P90.
Todo dentro de cada VP y cada réplica BRR (U y t se recalculan por réplica). 10 VP + 80 BRR-Fay.
Agregado OCDE: media de cotas por país; IC de Imbens-Manski al 95 % (cota ∓ 1,645·EE).
"""
import os, numpy as np, pandas as pd, importlib.util, warnings
warnings.filterwarnings('ignore')
BASE = os.path.dirname(os.path.abspath(__file__)); OUT = os.path.join(BASE, 'salidas')
def mod(n, f):
    sp = importlib.util.spec_from_file_location(n, os.path.join(BASE, f)); m = importlib.util.module_from_spec(sp)
    sp.loader.exec_module(m); return m
e = mod('e', '11_eer_analisis.py'); s21 = mod('s21', '21_cobertura_olas_y_revision.py')
MED = ['manski_lo', 'manski_hi', 'mono_lo', 'mono_hi', 'lee_lo', 'lee_hi',
       'lee_p10_lo', 'lee_p10_hi', 'lee_p90_lo', 'lee_p90_hi', 'obs', 'obs_p10', 'obs_p90', 't_lee']


def recorte(y, w, t, abajo):
    """Reparte el peso eliminando la fracción t del peso total por abajo o por arriba."""
    o = np.argsort(y) if abajo else np.argsort(-y); y, w = y[o], w[o]
    cw = np.cumsum(w); quita = t * cw[-1]
    nw = np.clip(cw - quita, 0, None); nw = np.diff(np.concatenate([[0], nw]))
    return y, nw


def f(y, w, ch, N, s):
    Wc, Wf = w[ch].sum(), w[~ch].sum()
    pc, pf = min(Wc / (N * s), 1), min(Wf / (N * (1 - s)), 1)
    Uc, Uf = max(N * s - Wc, 0), max(N * (1 - s) - Wf, 0)
    yc, wc, yf, wf = y[ch], w[ch], y[~ch], w[~ch]
    Mc, Mf = np.average(yc, weights=wc), np.average(yf, weights=wf)
    p1, p50, p99 = e.wq(y, w, .01), e.wq(y, w, .5), e.wq(y, w, .99)
    pob = lambda sc, sf: (Mc * Wc + sc * Uc) / (Wc + Uc) - (Mf * Wf + sf * Uf) / (Wf + Uf)
    out = [pob(p1, p99), pob(p99, p1), pob(p1, p50), pob(p50, p1)]
    # Lee: se recorta el sexo con mayor cobertura; π_c/π_f sin truncar, en el que N se cancela (cuarta revisión)
    rat = (Wc / Wf) * (1 - s) / s
    chicas = rat <= 1; t = 1 - (rat if chicas else 1 / rat)
    yr, wr = (yf, wf) if chicas else (yc, wc)
    yo, wo = (yc, wc) if chicas else (yf, wf)
    sg = 1 if chicas else -1          # brecha = chico − chica = sg·(otro − recortado)
    def stat(abajo):
        a, b = recorte(yr, wr, t, abajo)
        return [sg * (np.average(yo, weights=wo) - np.average(a, weights=b)),
                sg * (e.wq(yo, wo, .1) - e.wq(a[b > 0], b[b > 0], .1)),
                sg * (e.wq(yo, wo, .9) - e.wq(a[b > 0], b[b > 0], .9))]
    A, B = stat(True), stat(False)   # recortar por abajo sube al recortado
    lo = [min(x, z) for x, z in zip(A, B)]; hi = [max(x, z) for x, z in zip(A, B)]
    out += [lo[0], hi[0], lo[1], hi[1], lo[2], hi[2],
            Mc - Mf, e.wq(yc, wc, .1) - e.wq(yf, wf, .1), e.wq(yc, wc, .9) - e.wq(yf, wf, .9), sg * t]
    return np.array(out)


def main():
    P = s21.poblacion(); filas = []
    for ola in ['2015', '2018', '2022', '2025']:
        d = pd.read_pickle(os.path.join(OUT, 'eer_2025_extra.pkl' if ola == '2025' else f'eer_{ola}.pkl'))
        doms = e.DOM + (['CMPS'] if ola == '2025' else [])
        for c in e.OCDE:
            pp = P[(P.CNT == c) & (P.ola == ola)]; s = d[d.CNT == c].reset_index(drop=True)
            if len(pp) == 0 or len(s) == 0: continue
            N, sh = float(pp.N.iloc[0]), float(pp.s.iloc[0])
            w0 = s.W_FSTUWT.values.astype(float); R = s[e.RW].values.astype(float); ch = s.MALE.values == 1
            for dom in doms:
                if s[f'PV1{dom}'].isna().all() or (ola == '2018' and c == 'ESP' and dom == 'READ'): continue
                Y = s[[f'PV{i}{dom}' for i in range(1, 11)]].values.astype(float)
                est, ee, _ = e.rubin(np.array([f(Y[:, i], w0, ch, N, sh) for i in range(10)]),
                                     np.array([f(Y[:, 0], R[:, j], ch, N, sh) for j in range(80)]))
                r = {'ola': ola, 'CNT': c, 'dom': dom, 'U': 1 - w0.sum() / N}
                for k, a, b in zip(MED, est, ee): r[k], r[k + '_ee'] = a, b
                filas.append(r)
        print(ola, flush=True); del d
    A = pd.DataFrame(filas); A.to_csv(os.path.join(OUT, 'eer_cotas_peor_caso_paises.csv'), index=False)
    panel = set.intersection(*[set(A[A.ola == o].CNT) for o in ['2015', '2018', '2022', '2025']])
    agr = lambda S, k: (S[k].mean(), np.sqrt((S[k + '_ee'] ** 2).sum()) / len(S))
    lin = []
    for (ola, dom), S in A.groupby(['ola', 'dom']):
        for grupo, SS in [('todos', S), ('panel', S[S.CNT.isin(panel)])]:
            r = {'ola': ola, 'dom': dom, 'grupo': grupo, 'n': len(SS)}
            for k in MED:
                m, se = agr(SS, k); r[k], r[k + '_ee'] = m, se
            for par in ['manski', 'mono', 'lee', 'lee_p10', 'lee_p90']:
                r[par + '_ic_lo'] = r[par + '_lo'] - 1.645 * r[par + '_lo_ee']
                r[par + '_ic_hi'] = r[par + '_hi'] + 1.645 * r[par + '_hi_ee']
            for k in ['lee_lo', 'lee_p10_lo', 'mono_lo']:   # cuántos países con cota inferior > 0
                r['npos_' + k] = int((SS[k] / SS[k + '_ee'] > 1.645).sum())
            lin.append(r)
    M = pd.DataFrame(lin)
    # cambio 2015→2025 y 2022→2025 en el panel: cota inferior = lo_2025 − hi_base (sin supuestos sobre la ola)
    Pn = A[A.CNT.isin(panel)]
    for dom in e.DOM:
        for base in ['2015', '2022']:
            for par in ['lee', 'lee_p10', 'lee_p90', 'mono']:
                x = Pn[Pn.dom == dom].pivot(index='CNT', columns='ola')
                lo = (x[(par + '_lo', '2025')] - x[(par + '_hi', base)]).dropna()
                hi = (x[(par + '_hi', '2025')] - x[(par + '_lo', base)]).dropna()
                ob = (x[('obs' if par in ('lee', 'mono') else 'obs_' + par[-3:], '2025')] -
                      x[('obs' if par in ('lee', 'mono') else 'obs_' + par[-3:], base)]).dropna()
                sel = lambda k, o: x[(k + '_ee', o)].loc[lo.index]
                se_lo = np.sqrt((sel(par + '_lo', '2025') ** 2 + sel(par + '_hi', base) ** 2).sum()) / len(lo)
                se_hi = np.sqrt((sel(par + '_hi', '2025') ** 2 + sel(par + '_lo', base) ** 2).sum()) / len(hi)
                # cota de cambio con el mismo recorte en ambas olas (selección estable en el tiempo)
                est_lo = (x[(par + '_lo', '2025')] - x[(par + '_lo', base)]).mean()
                est_hi = (x[(par + '_hi', '2025')] - x[(par + '_hi', base)]).mean()
                lin.append({'ola': f'2025-{base}', 'dom': dom, 'grupo': 'panel', 'n': len(lo), 'medida': par,
                            'obs': ob.mean(), 'lo': lo.mean(), 'hi': hi.mean(),
                            'ic_lo': lo.mean() - 1.645 * se_lo, 'ic_hi': hi.mean() + 1.645 * se_hi,
                            'estable_lo': est_lo, 'estable_hi': est_hi})
    M = pd.DataFrame(lin); M.to_csv(os.path.join(OUT, 'eer_cotas_peor_caso_resumen.csv'), index=False)
    pd.set_option('display.width', 250); pd.set_option('display.max_rows', 300); pd.set_option('display.max_columns', 40)
    nv = M[M.medida.isna()]
    print(nv[nv.grupo == 'todos'][['ola', 'dom', 'n', 'obs', 'manski_lo', 'manski_hi', 'mono_lo', 'mono_hi',
                                   'lee_lo', 'lee_hi', 'lee_ic_lo', 'lee_ic_hi', 'npos_lee_lo', 't_lee']].round(1).to_string(index=False))
    print(nv[nv.grupo == 'todos'][['ola', 'dom', 'obs_p10', 'lee_p10_lo', 'lee_p10_hi', 'npos_lee_p10_lo',
                                   'obs_p90', 'lee_p90_lo', 'lee_p90_hi']].round(1).to_string(index=False))
    print(M[M.medida.notna()][['ola', 'dom', 'medida', 'n', 'obs', 'lo', 'hi', 'ic_lo', 'ic_hi',
                               'estable_lo', 'estable_hi']].round(1).to_string(index=False))


if __name__ == '__main__':
    main()
