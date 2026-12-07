#!/usr/bin/env python3
"""Genera el póster A0 (castellano) del paper EER v5. Cifras de las tablas 1-7 del v5. Uso: 30_poster.py <salida.html>; PDF con Chrome headless (--print-to-pdf)."""
import sys

OUT = sys.argv[1]
INK, MUTED, GRID = '#1d1d1b', '#6b6b66', '#d9d8d2'
C1, C2, C3 = '#1f4e79', '#c0602f', '#8a8a84'
F = 'font-family="Helvetica Neue, Helvetica, Arial, sans-serif"'


def n(x, d=1, signo=False):
    s = f'{x:+.{d}f}' if signo else f'{x:.{d}f}'
    return s.replace('-', '−').replace('.', ',')


def svg(w, h, body):
    return f'<svg viewBox="0 0 {w} {h}" width="100%" {F} role="img">{body}</svg>'


def t(x, y, s, size=22, fill=INK, anchor='start', weight='400', extra=''):
    return f'<text x="{x:.1f}" y="{y:.1f}" font-size="{size}" fill="{fill}" text-anchor="{anchor}" font-weight="{weight}" {extra}>{s}</text>'


def ln(x1, y1, x2, y2, c=GRID, w=2, dash=''):
    d = f' stroke-dasharray="{dash}"' if dash else ''
    return f'<line x1="{x1:.1f}" y1="{y1:.1f}" x2="{x2:.1f}" y2="{y2:.1f}" stroke="{c}" stroke-width="{w}"{d}/>'


# 1. Brecha 2025 por dominio: P10, media, P90
def g_2025():
    W, H, L, R = 1000, 470, 340, 960
    lo, hi = -45, 30
    X = lambda v: L + (v - lo) / (hi - lo) * (R - L)
    filas = [('Matemáticas', 3.2, 13.1, 23.6), ('Resolución de problemas', 0.0, 13.8, 25.6),
             ('Ciencias', -11.5, -1.2, 10.1), ('Lectura', -40.2, -29.6, -18.7)]
    b = ''
    for v in range(-40, 31, 10):
        b += ln(X(v), 40, X(v), 380) + t(X(v), 410, n(v, 0, v > 0), 20, MUTED, 'middle')
    b += ln(X(0), 30, X(0), 385, INK, 3)
    for i, (dom, p10, m, p90) in enumerate(filas):
        y = 85 + i * 85
        b += t(L - 20, y + 8, dom, 25, INK, 'end', '600')
        b += ln(X(p10), y, X(p90), y, C3, 6)
        b += f'<circle cx="{X(p10):.1f}" cy="{y}" r="11" fill="#fafaf8" stroke="{C1}" stroke-width="4"/>'
        b += f'<circle cx="{X(p90):.1f}" cy="{y}" r="11" fill="{C1}"/>'
        b += f'<rect x="{X(m) - 4:.1f}" y="{y - 20}" width="8" height="40" fill="{C2}"/>'
        b += t(X(m), y - 28, n(m, 1, True), 21, C2, 'middle', '700')
    b += t(X(-44), 455, '← a favor de las chicas', 22, MUTED) + t(X(29), 455, 'a favor de los chicos →', 22, MUTED, 'end')
    leyenda = (f'<circle cx="320" cy="20" r="9" fill="#fafaf8" stroke="{C1}" stroke-width="4"/>' + t(337, 27, 'P10', 21, MUTED) +
               f'<rect x="410" y="6" width="7" height="28" fill="{C2}"/>' + t(428, 27, 'media', 21, MUTED) +
               f'<circle cx="530" cy="20" r="9" fill="{C1}"/>' + t(547, 27, 'P90', 21, MUTED))
    return svg(W, H, leyenda + b)


# Brecha 2025 publicada y corregida por cobertura
def g_corr():
    W, H, L, R = 1000, 500, 330, 960
    lo, hi = -35, 16
    X = lambda v: L + (v - lo) / (hi - lo) * (R - L)
    filas = [('Matemáticas', 13.1, 9.1, 7.2), ('Resolución de problemas', 13.8, 9.7, 7.5),
             ('Ciencias', -1.2, -3.7, -5.8), ('Lectura', -29.6, -28.7, -30.9)]
    b = ''
    for v in range(-30, 16, 10):
        b += ln(X(v), 50, X(v), 420, INK if v == 0 else GRID, 3 if v == 0 else 1.5)
        b += t(X(v), 448, n(v, 0, v > 0), 20, MUTED, 'middle')
    est = [('Publicada', C1, C1), ('Corregida, P25', '#e9c3ad', C2), ('Corregida, P10', C2, C2)]
    x0 = L
    for nom, f_, st in est:
        b += f'<rect x="{x0}" y="8" width="24" height="24" fill="{f_}" stroke="{st}" stroke-width="2"/>' + t(x0 + 32, 28, nom, 20, MUTED)
        x0 += 225
    for i, fila in enumerate(filas):
        y = 62 + i * 90
        b += t(L - 18, y + 36, fila[0], 24, INK, 'end', '600')
        for j, v in enumerate(fila[1:]):
            a, z = sorted([X(0), X(v)]); nom, f_, st = est[j]; yy = y + j * 24
            b += f'<rect x="{a:.1f}" y="{yy}" width="{max(z - a, 3):.1f}" height="20" fill="{f_}" stroke="{st}" stroke-width="2"/>'
            lx, an = (z + 8, 'start') if v >= 0 else (a - 8, 'end')
            b += t(lx, yy + 17, n(v, 1, True), 18, st, an, '700')
    b += t(X(-34), 488, '← a favor de las chicas', 21, MUTED) + t(X(15.5), 488, 'de los chicos →', 21, MUTED, 'end')
    return svg(W, H, b)


def lineas(series, lo, hi, paso, H=400, notas=True, eje_dec=0):
    W, L, R, T, B = 1000, 90, 800, 40, H - 70
    anos = [2015, 2018, 2022, 2025]
    X = lambda a: L + (a - 2015) / 10 * (R - L)
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = ''
    v = lo
    while v <= hi + 1e-9:
        b += ln(L, Y(v), R, Y(v), INK if abs(v) < 1e-9 else GRID, 3 if abs(v) < 1e-9 else 1.5)
        b += t(L - 14, Y(v) + 7, n(v, eje_dec), 20, MUTED, 'end')
        v += paso
    for a in anos:
        b += t(X(a), B + 40, str(a), 22, MUTED, 'middle')
    for nombre, vals, col, dash, cambio, dy in series:
        pts = ' '.join(f'{X(a):.1f},{Y(x):.1f}' for a, x in zip(anos, vals))
        d = f' stroke-dasharray="{dash}"' if dash else ''
        b += f'<polyline points="{pts}" fill="none" stroke="{col}" stroke-width="6"{d}/>'
        for a, x in zip(anos, vals):
            b += f'<circle cx="{X(a):.1f}" cy="{Y(x):.1f}" r="8" fill="{col}"/>'
        b += t(R + 22, Y(vals[-1]) - 4 + dy, nombre, 22, col, 'start', '700')
        if notas:
            b += t(R + 22, Y(vals[-1]) + 24 + dy, cambio, 20, col)
    return svg(W, H, b)


def g_tendencia():
    return lineas([('Publicada', [7.9, 5.5, 9.1, 13.0], C1, '', '+5,1 (z 6,3)', 0),
                   ('Corregida, P25', [5.0, 2.5, 6.3, 8.9], C2, '', '+3,9 (z 4,7)', -14),
                   ('Corregida, P10', [3.4, 0.6, 5.0, 7.0], C2, '14 10', '+3,6 (z 3,2)', 30)], 0, 15, 5)


def g_evaluados():
    return lineas([('P90', [17.1, 15.1, 21.8, 25.6], C1, '', '+8,5 (z 4,9)', 0),
                   ('Mediana', [9.0, 7.3, 10.0, 13.7], C3, '', '+4,8 (z 3,4)', 0),
                   ('P10', [0.9, -1.4, -3.9, 0.1], C2, '', '−0,8 (n.s.)', 0)], -5, 30, 5, H=420)


def g_cuota():
    W, H, L, R, T, B = 1000, 400, 90, 960, 40, 340
    lo, hi = 0, 70
    Y = lambda v: B - (v - lo) / (hi - lo) * (B - T)
    b = ''
    for v in range(0, 71, 10):
        b += ln(L, Y(v), R, Y(v), GRID, 1.5) + t(L - 14, Y(v) + 7, f'{v} %', 20, MUTED, 'end')
    vals = [('2015', 58.9), ('2018', 59.1), ('2022', 57.2), ('2025', 58.7)]
    bw = 120
    for i, (a, v) in enumerate(vals):
        x = L + 60 + i * 200
        b += f'<rect x="{x}" y="{Y(v):.1f}" width="{bw}" height="{B - Y(v):.1f}" fill="{C1}"/>'
        b += t(x + bw / 2, Y(v) - 14, n(v) + ' %', 25, C1, 'middle', '700') + t(x + bw / 2, B + 38, a, 22, MUTED, 'middle')
    b += ln(L, Y(51.2), 880, Y(51.2), C2, 4, '14 8')
    b += t(888, Y(51.2) - 6, 'cohorte', 21, C2, 'start', '700') + t(888, Y(51.2) + 20, '51,2 %', 21, C2, 'start', '700')
    return svg(W, H, b)


def g_lee():
    W, H, L, R = 1000, 480, 430, 960
    lo, hi = -12, 30
    X = lambda v: L + (v - lo) / (hi - lo) * (R - L)
    filas = [('2015-2025', None, None, None, True),
             ('Selección libre entre olas', -10.3, 20.8, C3, False),
             ('Estable y común a los países', 4.1, 6.4, C1, False),
             ('Estable, propia de cada país', 0.2, 10.3, C2, False),
             ('Común; 27 países sin cambio', 5.2, 5.9, C1, False),
             ('2022-2025', None, None, None, True),
             ('Estable y común a los países', 1.9, 5.8, C3, False),
             ('Estable, propia de cada país', -1.3, 9.0, C3, False)]
    b = ''
    for v in range(-10, 21, 5):
        b += ln(X(v), 30, X(v), 425, INK if v == 0 else GRID, 3 if v == 0 else 1.5)
        b += t(X(v), 455, n(v, 0, v > 0), 20, MUTED, 'middle')
    y = 40
    for nom, a, z, col, cab in filas:
        if cab:
            b += t(20, y + 22, nom, 24, INK, 'start', '700'); y += 46; continue
        b += t(L - 18, y + 8, nom, 22, INK, 'end')
        b += f'<rect x="{X(a):.1f}" y="{y - 10}" width="{max(X(z) - X(a), 6):.1f}" height="20" rx="4" fill="{col}"/>'
        b += t(X(z) + 12, y + 8, f'[{n(a)}; {n(z)}]', 20, col, 'start', '700')
        y += 50
    return svg(W, H, b)


def g_origen():
    W, H, L, R = 1000, 480, 330, 960
    lo, hi = -12, 8
    X = lambda v: L + (v - lo) / (hi - lo) * (R - L)
    filas = [('Sin corrección', 0.3, 0.2, 4.8, 3.3), ('0,25 / 0,25 (como la población)', 0.5, 0.3, 5.2, 3.4),
             ('0,40 / 0,40', -2.4, -1.3, 2.2, 1.4), ('0,35 / 0,25', -6.1, -3.2, -2.0, -1.3),
             ('0,45 / 0,35', -7.7, -4.0, -3.5, -2.2), ('0,55 / 0,45', -9.2, -4.6, -4.9, -2.9)]
    b = ''
    for v in range(-10, 9, 2):
        b += ln(X(v), 60, X(v), 420, INK if v == 0 else GRID, 3 if v == 0 else 1.5)
        b += t(X(v), 448, n(v, 0, v > 0), 20, MUTED, 'middle')
    b += (f'<rect x="{L}" y="8" width="26" height="26" fill="{C1}"/>' + t(L + 36, 30, 'Matemáticas', 21, MUTED) +
          f'<rect x="{L + 220}" y="8" width="26" height="26" fill="{C2}"/>' + t(L + 256, 30, 'Ciencias', 21, MUTED) +
          t(L + 400, 30, 'hueco: no significativo', 21, MUTED))
    for i, (nom, m, zm, c, zc) in enumerate(filas):
        y = 72 + i * 58
        b += t(L - 18, y + 22, nom, 22, INK, 'end')
        for j, (v, z, col) in enumerate([(m, zm, C1), (c, zc, C2)]):
            x0, x1 = sorted([X(0), X(v)])
            yy = y + j * 24
            relleno = col if abs(z) >= 1.96 else '#fafaf8'
            b += f'<rect x="{x0:.1f}" y="{yy}" width="{max(x1 - x0, 3):.1f}" height="20" fill="{relleno}" stroke="{col}" stroke-width="3"/>'
    b += t(X(-11.5), 474, '← la desventaja perjudica más a los chicos', 21, MUTED)
    b += t(X(7.8), 474, 'más a las chicas →', 21, MUTED, 'end')
    return svg(W, H, b)


html = f'''<!doctype html>
<html lang="es">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Póster brecha matemáticas</title>
<style>
:root {{ --bg:#fafaf8; --ink:{INK}; --muted:{MUTED}; --c1:{C1}; --c2:{C2}; --line:{GRID}; }}
@page {{ size: 841mm 1189mm; margin: 0; }}
* {{ box-sizing: border-box; }}
html, body {{ margin: 0; background: var(--bg); color: var(--ink); }}
body {{ font-family: "Helvetica Neue", Helvetica, Arial, sans-serif; }}
.poster {{ width: 841mm; height: 1189mm; padding: 26mm 32mm 20mm; display: flex; flex-direction: column; gap: 9mm; overflow: hidden; }}
header {{ border-bottom: 2.5mm solid var(--c1); padding-bottom: 9mm; }}
h1 {{ font-family: Georgia, "Times New Roman", serif; font-size: 34mm; line-height: 1.04; margin: 0 0 8mm; letter-spacing: -0.5mm; font-weight: 700; }}
.sub {{ font-size: 13mm; color: var(--muted); margin: 0 0 9mm; line-height: 1.2; }}
.autor {{ font-size: 10.5mm; margin: 0; }}
.autor span {{ color: var(--muted); }}
.cifras {{ display: grid; grid-template-columns: repeat(4, 1fr); gap: 10mm; }}
.cifra {{ border-left: 2mm solid var(--c2); padding: 2mm 0 2mm 7mm; }}
.cifra b {{ display: block; font-family: Georgia, serif; font-size: 25mm; line-height: 1; color: var(--c1); }}
.cifra span {{ display: block; font-size: 8.4mm; line-height: 1.25; margin-top: 3mm; }}
.rejilla {{ display: grid; grid-template-columns: 1fr 1fr; gap: 9mm 18mm; flex: 1; }}
section h2 {{ font-size: 12mm; margin: 0 0 4mm; line-height: 1.15; }}
section h2 i {{ font-style: normal; color: var(--c2); margin-right: 4mm; }}
section p {{ font-size: 7.8mm; line-height: 1.32; margin: 0 0 4mm; }}
section p.nota {{ font-size: 6.4mm; color: var(--muted); margin-top: 2mm; }}
.conclusion {{ background: #eef2f6; border-radius: 4mm; padding: 8mm 14mm; display: grid; grid-template-columns: 1.35fr 1fr; gap: 16mm; }}
.conclusion h2 {{ font-size: 12mm; margin: 0 0 4mm; }}
.conclusion ol {{ margin: 0; padding-left: 10mm; font-size: 8.4mm; line-height: 1.32; }}
.conclusion li {{ margin-bottom: 3mm; }}
.metodo p {{ font-size: 6.6mm; line-height: 1.32; margin: 0 0 3mm; }}
footer {{ font-size: 5.6mm; color: var(--muted); line-height: 1.35; border-top: 0.6mm solid var(--line); padding-top: 5mm; }}
@media screen {{ body {{ padding: 16px; }} .poster {{ margin: 0 auto; box-shadow: 0 0 0 1px var(--line); }} }}
</style>
</head>
<body>
<div class="poster">
<header>
  <h1>PISA pierde más chicos que chicas. Lo que eso hace a la brecha de género</h1>
  <p class="sub">38 países de la OCDE, 2015-2025: quién falta en la prueba, cuánto pesa en las brechas publicadas y qué resiste</p>
  <p class="autor"><b>Jesús Víctor Fernández-Cid Román</b> <span>· Universidad Internacional de La Rioja (UNIR)</span></p>
</header>

<div class="cifras">
  <div class="cifra"><b>58,7 %</b><span>de los jóvenes de 15 años que PISA no cubre son chicos (2025), frente al 51,2 % de la cohorte; 57-59 % en las cuatro olas</span></div>
  <div class="cifra"><b>13,1 → 7-9</b><span>puntos de ventaja de los chicos en matemáticas en 2025, si los que faltan puntúan bajo; ciencias pasa a favor de las chicas</span></div>
  <div class="cifra"><b>+8,5 / −0,8</b><span>cambio 2015-2025 de la brecha en el P90 y en el P10 entre quienes hicieron matemáticas: crece por arriba</span></div>
  <div class="cifra"><b>+5 a +21</b><span>puntos de ventaja de los chicos en matemáticas en 2025 según las cotas de Lee, sin suponer cuánto puntúan los que faltan</span></div>
</div>

<div class="rejilla">
  <section>
    <h2><i>1</i>Quién falta en la prueba</h2>
    <p>Restando a la población de 15-16 años por sexo (ONU) los alumnos que PISA representa, los chicos salen infrarrepresentados en 34 de 38 países. Son el 57-59 % de los no cubiertos en cada ola. Que sepamos, no se había medido para toda la OCDE.</p>
    {g_cuota()}
    <p class="nota">Media de países; se excluyen los país-ola con menos del 3 % sin cubrir. Con los registros de Eurostat (26 países europeos) la cuota de chicos es aún mayor: 61,8 % en 2025. En Europa casi todos están escolarizados a los 15 años: los que faltan son excluidos o quedan fuera del marco muestral.</p>
  </section>
  <section>
    <h2><i>2</i>Lo que eso hace a la brecha de 2025</h2>
    <p>Si los que faltan puntúan en el P25 o el P10 de su país, la ventaja de los chicos en matemáticas baja entre un tercio y casi la mitad, y la paridad en ciencias se convierte en ventaja de las chicas. Lectura apenas se mueve.</p>
    {g_corr()}
    <p class="nota">Brecha chico − chica, media OCDE de 38 países. De los 5,9 puntos que pierde matemáticas con el P10, 4,4 se deben a que faltan más chicos que chicas y 1,5 a la cobertura incompleta de ambos.</p>
  </section>
  <section>
    <h2><i>3</i>La tendencia, publicada y corregida</h2>
    <p>La brecha media en matemáticas sube 5,1 puntos entre 2015 y 2025, en 30 de 37 países. Corregida ola a ola por los que faltan, la subida baja una cuarta parte, pero sigue siendo significativa.</p>
    {g_tendencia()}
    <p class="nota">37 países presentes en las cuatro olas. La OCDE publica la subida de 2022-2025 en la media; no su distribución ni el efecto de la cobertura.</p>
  </section>
  <section>
    <h2><i>4</i>Crece por arriba, no por abajo</h2>
    <p>Con los ficheros de ítems se separa a quienes hicieron de verdad matemáticas de quienes tienen la nota imputada. Entre los primeros, la brecha crece en la mediana y en el P90, no en el P10: los chicos se dispersan más (1,07 → 1,10, z 4,0).</p>
    {g_evaluados()}
    <p class="nota">En la muestra completa el P10 salta +7,0 entre 2022 y 2025, pero unos 3 puntos son imputación: en 2025 solo el 42 % hizo matemáticas, frente al 92 % en 2022.</p>
  </section>
  <section>
    <h2><i>5</i>Lo que resiste sin suponer puntuaciones</h2>
    <p>Las cotas de Lee (2009) solo suponen que, en cada país, la cobertura es monótona en el sexo. En 2025 la ventaja de los chicos en matemáticas queda entre +5 y +21. Para la tendencia hace falta suponer cómo evoluciona la selección:</p>
    {g_lee()}
    <p class="nota">Cambio de la brecha media en matemáticas, en puntos. La subida de largo plazo resiste si la selección es estable y parecida entre países; el salto de 2022-2025 no resiste en ninguna versión.</p>
  </section>
  <section>
    <h2><i>6</i>Origen familiar: depende de quién falta</h2>
    <p>Entre los participantes, la desventaja perjudica relativamente más a las chicas, al revés que en Autor et al. (2019). Pero basta con que los chicos que faltan estén algo más concentrados que las chicas en el cuartil más pobre para que el resultado se invierta. Los datos no dicen dónde están: a más chicos que chicas les falta el índice socioeconómico (9,9 % frente a 6,4 %), y puntúan por debajo del cuartil inferior.</p>
    {g_origen()}
    <p class="nota">Desplazamiento Q1 − Q4 entre quienes hicieron cada dominio, 2025, según la cuota de chicos / chicas no cubiertos que cae en el cuartil inferior. Lo que PISA sí observa, la repetición, va en el sentido de Autor: el 18,3 % de los chicos del cuartil inferior ha repetido, frente al 15,1 % de las chicas.</p>
  </section>
</div>

<div class="conclusion">
  <div>
    <h2>Conclusiones</h2>
    <ol>
      <li>PISA no cubre igual a chicos y chicas: entre los que faltan, casi seis de cada diez son chicos, en todas las olas.</li>
      <li>Por eso la ventaja publicada de los chicos en matemáticas está inflada y la de las chicas en ciencias, oculta. La brecha sí crece, y crece por arriba.</li>
      <li>La OCDE debería publicar la cobertura por sexo: población, exclusiones y no respuesta. Con ella, estas correcciones se basarían en recuentos, no en proyecciones.</li>
    </ol>
  </div>
  <div class="metodo">
    <h2>Datos y método</h2>
    <p>PISA 2015, 2018, 2022 y 2025 (OCDE), 10 valores plausibles con reglas de Rubin y 80 réplicas BRR-Fay. Población por sexo: ONU, World Population Prospects 2024; contraste con Eurostat. Cotas de Manski (1990) y Lee (2009). Descriptivo, no causal. Límite principal: las proporciones por sexo de la ONU son estimaciones, no recuentos.</p>
  </div>
</div>

<footer>Autor, D., Figlio, D., Karbownik, K., Roth, J. y Wasserman, M. (2019). Family disadvantage and the gender gap in behavioral and educational outcomes. <i>American Economic Journal: Applied Economics</i>, 11(3), 338-381 · Lee, D. S. (2009). Training, wages, and sample selection: Estimating sharp bounds on treatment effects. <i>Review of Economic Studies</i>, 76(3), 1071-1102 · Manski, C. F. (1990). Nonparametric bounds on treatment effects. <i>American Economic Review</i>, 80(2), 319-323 · OECD (2026). <i>PISA 2025 Results (Volume I)</i>. OECD Publishing · Naciones Unidas (2024). <i>World Population Prospects 2024</i>.</footer>
</div>
</body>
</html>
'''
open(OUT, 'w').write(html)
print('ok', OUT)
