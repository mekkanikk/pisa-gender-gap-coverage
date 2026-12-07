#!/usr/bin/env python3
"""Gráfico «Dos fracasos»: repetición por sexo y origen (izquierda) y distancia a la OCDE
del cuarto más pobre por sexo en las tres materias (derecha). PISA 2025, España."""
import os, numpy as np, pandas as pd, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
BASE = os.path.dirname(os.path.abspath(__file__))
FONDO='#fafaf8'; TINTA='#1a1a1a'; SEC='#6b6760'; CHICA='#b8651b'; CHICO='#2a78d6'
fr = pd.read_csv(os.path.join(BASE, 'salidas', 'fracaso_masculino.csv'))
nv = pd.read_csv(os.path.join(BASE, 'salidas', 'niveles_sexo_cuartil_2025.csv'))
fig, (a1, a2) = plt.subplots(1, 2, figsize=(14, 8.2), gridspec_kw={'width_ratios': [1, 1.25], 'wspace': .28})
fig.patch.set_facecolor(FONDO)
for ax in (a1, a2):
    ax.set_facecolor(FONDO)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#d8d6cf')
    ax.tick_params(colors='#7d7970', labelsize=11)
# --- izquierda: repetición
e = fr[fr.CNT == 'ESP'].set_index(['q', 'chico']).repite
x = np.array([0, 1.15]); w = .38
for sx, col, off, nom in ((0, CHICA, -w / 2 - .02, 'Chicas'), (1, CHICO, w / 2 + .02, 'Chicos')):
    v = [e[(1, sx)], e[(4, sx)]]
    a1.bar(x + off, v, w, color=col, zorder=3)
    for xi, vi in zip(x + off, v):
        a1.text(xi, vi + 1, f'{vi:.1f} %'.replace('.', ','), ha='center', va='bottom', fontsize=13, fontweight='bold', color=TINTA)
    a1.text(x[0] + off, 2, nom, ha='center', va='bottom', fontsize=11, color='white', fontweight='bold', zorder=4)
a1.set_xticks(x); a1.set_xticklabels(['Cuarto más pobre', 'Cuarto más rico'], fontsize=12, color='#4a4740')
a1.set_ylim(0, 52); a1.set_yticks([]); a1.spines['left'].set_visible(False)
a1.set_title('El fracaso ruidoso\nHa repetido curso alguna vez', loc='left', fontsize=15, fontweight='bold', color=TINTA, linespacing=1.4)
a1.text(0, -.17, 'Los chicos repiten más. Pero la clase pesa más que el sexo.', transform=a1.transAxes, fontsize=11.5, color=SEC)
# --- derecha: distancia a la OCDE, cuarto más pobre
DOMS = [('READ', 'Lectura'), ('MATH', 'Matemáticas'), ('SCIE', 'Ciencias')]
y0 = np.arange(len(DOMS))[::-1] * 1.0
a2.axvline(0, color='#8d8980', lw=1.4, zorder=1)
a2.text(0, len(DOMS) - .38, 'Media OCDE', ha='center', va='bottom', fontsize=10.5, color=SEC, bbox=dict(boxstyle='round,pad=0.25', fc=FONDO, ec='none'), zorder=5)
for (dom, nom), yy in zip(DOMS, y0):
    for sx, col, dy in ((0, CHICA, .17), (1, CHICO, -.17)):
        r = nv[(nv.CNT == 'ESP') & (nv.dom == dom) & (nv.q == 1) & (nv.chico == sx)].iloc[0]
        o = nv[(nv.CNT != 'ESP') & (nv.dom == dom) & (nv.q == 1) & (nv.chico == sx)]
        dif = r.m - o.m.mean(); se = np.sqrt(r.m_ee ** 2 + (np.sqrt((o.m_ee ** 2).sum()) / len(o)) ** 2)
        a2.plot([dif - 1.96 * se, dif + 1.96 * se], [yy + dy] * 2, color=col, lw=2.5, alpha=.35, solid_capstyle='round', zorder=2)
        a2.plot(dif, yy + dy, 'o', ms=13, color=col, mec=FONDO, mew=2, zorder=3)
        lab = f'{dif:+.1f}'.replace('.', ',').replace('-', '−')
        a2.text(dif + (-1.3 if dif < 0 else 1.3) - 1.96 * se * (1 if dif < 0 else -1), yy + dy, lab, va='center',
                ha='right' if dif < 0 else 'left', fontsize=12.5, fontweight='bold' if sx == 0 else 'normal', color=TINTA)
a2.set_yticks(y0); a2.set_yticklabels([n for _, n in DOMS], fontsize=13, color=TINTA)
a2.tick_params(axis='y', length=0); a2.spines['left'].set_visible(False)
a2.set_xlim(-24, 12); a2.set_ylim(-.6, len(DOMS) - .25)
a2.set_xlabel('Puntos por encima o por debajo de sus pares de la OCDE', fontsize=11.5, color='#4a4740', labelpad=8)
a2.grid(axis='x', color='#ebe8e1', lw=.8, zorder=0)
a2.set_title('El fracaso silencioso\nCuarto más pobre: distancia a sus pares de la OCDE', loc='left', fontsize=15, fontweight='bold', color=TINTA, linespacing=1.4)
a2.text(0, -.17, 'Ellos están en la media. Ellas, por debajo en las tres materias.', transform=a2.transAxes, fontsize=11.5, color=SEC)
# --- cabecera y pie
fig.suptitle('El fracaso escolar es masculino. El silencioso, no.', fontsize=24, fontweight='bold', color=TINTA, x=.055, ha='left', y=.975)
fig.text(.055, .885, 'PISA 2025, España. Alumnado de 15 años por sexo y cuarto socioeconómico del país (ESCS).', fontsize=12.5, color=SEC)
fig.text(.055, .845, '●  Chicas', color=CHICA, fontsize=13, fontweight='bold')
fig.text(.135, .845, '●  Chicos', color=CHICO, fontsize=13, fontweight='bold')
fig.text(.055, .012, 'Cálculo propio sobre microdatos de PISA 2025 (OCDE): 10 valores plausibles y 80 pesos de replicación BRR-Fay. Derecha: media española menos media\n'
         'simple de los otros 36 países de la OCDE, mismo sexo y cuarto; trazo = intervalo de confianza del 95 %. Repetición: variable REPEAT. Sexo: variable MALE.\n'
         'La inclinación de la brecha hacia los chicos en el cuarto más pobre resiste sin Cataluña ni Murcia, solo con nativos y con ajuste por regresión. Asociación, no causa.',
         fontsize=8.8, color=SEC, linespacing=1.5, va='bottom')
fig.text(.985, .012, 'Jesús Fernández-Cid Román', ha='right', va='bottom', fontsize=9.5, color='#8d8980')
plt.subplots_adjust(left=.07, right=.975, top=.74, bottom=.2)
out = os.path.join(BASE, 'dos_fracasos_espana_2025.png'); plt.savefig(out, dpi=160, facecolor=FONDO); print(out)
