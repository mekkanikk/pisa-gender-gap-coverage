#!/usr/bin/env python3
"""Gráfico: brecha chicos − chicas por cuartil de ESCS, España frente a la OCDE (PISA 2025)."""
import os, pandas as pd, numpy as np, matplotlib
matplotlib.use('Agg'); import matplotlib.pyplot as plt
BASE = os.path.dirname(os.path.abspath(__file__))
FONDO='#fafaf8'; TINTA='#1a1a1a'; SEC='#6b6760'; OCRE='#b8651b'; GRIS='#9a968d'; LINEA='#dcd9d1'
t = pd.read_csv(os.path.join(BASE, 'salidas', 'ocde_gap_escs.csv'))
DOMS = [('MATH', 'Matemáticas'), ('SCIE', 'Ciencias'), ('READ', 'Lectura')]
fig, axs = plt.subplots(1, 3, figsize=(14, 8.2), sharey=True); fig.patch.set_facecolor(FONDO)
x = np.arange(1, 5)
for ax, (dom, nom) in zip(axs, DOMS):
    ax.set_facecolor(FONDO)
    e = t[(t.CNT == 'ESP') & (t.dom == dom)].iloc[0]
    o = t[(t.CNT != 'ESP') & (t.dom == dom)][['q1', 'q2', 'q3', 'q4']].mean().values
    ye = np.array([e[f'q{k}'] for k in x]); se = np.array([e[f'q{k}_ee'] for k in x])
    ax.axhline(0, color='#bdb9b0', lw=1.2, zorder=1)
    ax.fill_between(x, ye - 1.96 * se, ye + 1.96 * se, color=OCRE, alpha=.13, lw=0, zorder=2)
    ax.plot(x, o, color=GRIS, lw=2, zorder=3, marker='o', ms=7, mec=FONDO, mew=2)
    ax.plot(x, ye, color=OCRE, lw=2.6, zorder=4, marker='o', ms=9, mec=FONDO, mew=2)
    ax.annotate(f'{ye[0]:+.1f}'.replace('.', ',').replace('-', '−'), (1, ye[0]), xytext=(0, 14), textcoords='offset points',
                ha='center', va='bottom', fontsize=15, fontweight='bold', color=TINTA)
    ax.annotate(f'{ye[3]:+.1f}'.replace('.', ',').replace('-', '−'), (4, ye[3]), xytext=(0, -14), textcoords='offset points',
                ha='center', va='top', fontsize=12, color=TINTA)
    d14 = e.d14
    ax.text(.5, .985, nom, transform=ax.transAxes, ha='center', va='top', fontsize=16, fontweight='bold', color=TINTA)
    ax.text(.5, .925, f'El cuarto más pobre se inclina {d14:.0f} puntos\nhacia los chicos (OCDE: {o[0]-o[3]:.0f})'.replace('.', ','),
            transform=ax.transAxes, ha='center', va='top', fontsize=11, color=SEC, linespacing=1.35)
    ax.set_xticks(x); ax.set_xticklabels(['Cuarto\nmás pobre', '2.º', '3.º', 'Cuarto\nmás rico'], fontsize=10.5, color='#4a4740')
    ax.set_xlim(.5, 4.5); ax.grid(axis='y', color='#ebe8e1', lw=.8, zorder=0)
    for s in ('top', 'right'): ax.spines[s].set_visible(False)
    for s in ('left', 'bottom'): ax.spines[s].set_color('#d8d6cf')
    ax.tick_params(colors='#7d7970', labelsize=10.5)
axs[0].set_ylim(-38, 50)
axs[0].set_ylabel('↓ ventaja de ellas      Puntos      ventaja de ellos ↑', fontsize=11.5, color='#4a4740', labelpad=10)
# leyenda directa en el panel de lectura
fig.text(.055, .775, '●  España', color=OCRE, fontsize=13, fontweight='bold')
fig.text(.16, .775, '●  Media de los otros 36 países de la OCDE', color=GRIS, fontsize=13, fontweight='bold')
fig.suptitle('En el cuarto más pobre del alumnado español,\nla balanza se inclina hacia los chicos en las tres materias',
             fontsize=22, color=TINTA, x=.055, ha='left', y=.975, fontweight='bold', linespacing=1.15)
fig.text(.055, .83, 'PISA 2025. Diferencia de puntuación media entre chicos y chicas dentro de cada cuarto socioeconómico del país (ESCS).\n'
         'España es el único país de la OCDE donde ese desplazamiento es estadísticamente significativo en las tres materias.',
         fontsize=12, color=SEC, linespacing=1.4)
fig.text(.055, .012, 'Cálculo propio sobre microdatos de PISA 2025 (OCDE): 10 valores plausibles y 80 pesos de replicación BRR-Fay; banda = intervalo de confianza del 95 % de España.\n'
         'Cuartos nacionales de ESCS (en 2025 el índice ya no incluye los libros en casa, que las chicas declaran más que los chicos). Sexo: variable MALE.\n'
         'Resiste sin Cataluña ni Murcia (exclusión disparada), solo con nativos y ajustando por inmigración, repetición, curso y ESCS. Asociación, no causa.',
         fontsize=8.8, color=SEC, linespacing=1.5, va='bottom')
fig.text(.985, .012, 'Jesús Fernández-Cid Román', ha='right', va='bottom', fontsize=9.5, color='#8d8980')
plt.subplots_adjust(left=.07, right=.975, top=.74, bottom=.2, wspace=.08)
out = os.path.join(BASE, 'brecha_sexo_origen_espana_2025.png')
plt.savefig(out, dpi=160, facecolor=FONDO); print(out)
