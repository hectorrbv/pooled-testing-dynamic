"""Notebook 31 for the session: four short cells (the rate, how it is obtained, finite budget,
general against laminar). The study material (rule, other q, ceiling) goes to figures for the PDF.

Every number is computed here and checked with asserts; figures and CSVs go to results/.
Run: python3 augmented/notebooks/build_31_avances.py
"""
from base64 import b64encode
from fractions import Fraction as F
from math import comb, log2
from pathlib import Path
import csv
import io
import sys
import time

import numpy as np
import nbformat as nb
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from figuras_separacion_28 import INK, GRAY, BLUE, WARM

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from augmented.tasa_laminar_bloque import rate, rate_float  # noqa: E402
from augmented.experimento_matriz15_laminar import ExactHomogeneousLaminar, matrix15  # noqa: E402

OUT = ROOT / 'results/sesion_2026-11-10/notebook_31'
BOOK = HERE / '31_tasa_laminar.ipynb'
OUT.mkdir(parents=True, exist_ok=True)
NINE_EIGHTHS = 9 / 8
_cache = {}


def c_star(G):
    """Exact for G <= 20, floating point above."""
    if G not in _cache:
        _cache[G] = float(rate(G)[0]) if G <= 20 else rate_float(G)[0]
    return _cache[G]


def png(fig):
    buf = io.BytesIO()
    fig.savefig(buf, format='png', dpi=180, facecolor='white', bbox_inches='tight', pad_inches=.12)
    plt.close(fig)
    return buf.getvalue()


def clean(ax):
    ax.spines[['top', 'right']].set_visible(False)
    ax.tick_params(colors=GRAY)


def write_csv(name, rows):
    with (OUT / name).open('w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0])); w.writeheader(); w.writerows(rows)


# ------------------------------------------------------------------ 1. the rate
def tasa():
    rows = []
    for G in range(1, 21):
        c, M, _, _ = rate(G)
        rows.append(dict(G=G, c=float(c), exacto=f'{c.numerator}/{c.denominator}', M=M))
        assert M == G and c <= F(9, 8)
    for G in (24, 32, 48, 64, 96):
        c, M = rate_float(G)
        rows.append(dict(G=G, c=c, exacto='', M=M))
        assert M == G and c <= NINE_EIGHTHS
    assert [r['exacto'] for r in rows[:4]] == ['1/2', '2/3', '9/13', '14/19']
    assert all(a['c'] < b['c'] for a, b in zip(rows, rows[1:]))
    write_csv('tasa_laminar_q05.csv', rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    fig.subplots_adjust(left=.1, right=.8, bottom=.17, top=.95)
    Gs = np.array([r['G'] for r in rows]); cs = np.array([r['c'] for r in rows])
    xs = np.arange(1, 97)
    ax.plot(xs, np.log2(xs + 1), color=GRAY, linestyle=':', lw=1.4)
    ax.text(99, log2(97), 'techo log₂(G+1)', color=GRAY, fontsize=10, va='center')
    ax.axhline(NINE_EIGHTHS, color=WARM, linestyle='--', lw=1.2)
    ax.text(99, NINE_EIGHTHS + .12, 'cota del borrador: 9/8', color=WARM, fontsize=10, va='center')
    ax.plot(Gs, cs, 'o-', color=BLUE, lw=1.8, markersize=4)
    ax.text(99, cs[-1] - .2, 'laminar c*(G)', color=BLUE, fontsize=10, va='center')
    ax.set(xlim=(0, 97), ylim=(0, 7), xticks=[1, 16, 32, 48, 64, 96], yticks=[0, 1, 2, 4, 6],
           xlabel='G (tamaño máximo de grupo)', ylabel='sanos acreditados por prueba')
    clean(ax)
    return png(fig), rows


# ------------------------------------------------------------------ 2. the C.1 table of the draft
def tabla_c1():
    def C(a, b):
        return comb(a, b) if 0 <= b <= a else 0

    def D(m, r, k):
        return (F(4 * r * (m - r), m * (m - 1)) - k * F(C(r, k), C(m, k))
                - (m - k) * F(C(r, m - k), C(m, m - k)))
    table = {m: max(D(m, r, k) for r in range(1, m) for k in range(1, m)) for m in range(2, 9)}
    assert table == {2: 1, 3: 1, 4: 1, 5: 1, 6: F(16, 15), 7: F(37, 35), 8: F(15, 14)}
    return table


# ------------------------------------------------------------------ 3. finite budget
def segunda_via():
    rows = []
    for G in (2, 3, 4):
        c = rate(G)[0]
        for B in range(2, 13, 2):
            v = ExactHomogeneousLaminar(G).value(B * G, B)
            assert v <= c * B, (G, B, v)
            rows.append(dict(G=G, B=B, n=B * G, V_lam=str(v), por_prueba=float(v / B), c=float(c)))
    write_csv('segunda_via.csv', rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    fig.subplots_adjust(left=.1, right=.82, bottom=.18, top=.95)
    for G, color in ((2, WARM), (3, GRAY), (4, BLUE)):
        sub = [r for r in rows if r['G'] == G]
        ax.plot([r['B'] for r in sub], [r['por_prueba'] for r in sub], 'o-', color=color, lw=1.6, markersize=4)
        ax.axhline(sub[0]['c'], color=color, linestyle='--', lw=1)
        ax.text(12.4, sub[0]['c'], f'c*({G})', color=color, fontsize=10, va='center')
    ax.set(xlim=(1.5, 12.2), ylim=(.6, .76), xticks=[2, 4, 6, 8, 10, 12], yticks=[.6, .65, .7, .75],
           xlabel='presupuesto B (con n = B·G personas)', ylabel='óptimo laminar exacto / B')
    clean(ax)
    return png(fig), rows


# ------------------------------------------------------------------ 4. general against laminar
def general():
    def identifies(pools, n):
        z = np.arange(1 << n, dtype=np.uint32)
        sig = np.stack([np.bitwise_count(z & np.uint32(p)) for p in pools], axis=1)
        return len(np.unique(sig, axis=0)) == (1 << n)
    m15 = [sum(int(b) << i for i, b in enumerate(row)) for row in matrix15()]
    det4 = [0b0111, 0b1011, 0b1101]
    assert identifies(m15, 15) and identifies(det4, 4)
    verified = [dict(diseno='detector de 4 (Lindström k=2)', n=4, B=3, G=3),
                dict(diseno='Söderberg–Shapiro', n=15, B=9, G=7)]
    # Lindström family, eq. (32) of the draft: B_k = 2^k - 1 tests identify n_k = k 2^(k-1) people;
    # every pool has at most n_k people, so G = n_k is enough (a conservative choice).
    lind = [dict(diseno=f'Lindström k={k}', n=k * 2 ** (k - 1), B=2 ** k - 1, G=k * 2 ** (k - 1)) for k in (3, 4, 5)]
    rows = verified + lind
    for r in rows:
        r['general'] = r['n'] / (2 * r['B'])
        r['laminar'] = c_star(r['G'])
        r['razon'] = r['general'] / r['laminar']
    ratios = [r['razon'] for r in lind]
    assert ratios[0] > 1 and all(a < b for a, b in zip(ratios, ratios[1:]))
    write_csv('general_vs_laminar.csv', rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.6))
    fig.subplots_adjust(left=.1, right=.82, bottom=.17, top=.95)
    Gs = list(range(2, 21)) + [24, 32, 48, 64, 80]
    ax.plot(Gs, [c_star(G) for G in Gs], '-', color=BLUE, lw=1.8)
    ax.text(88, c_star(80), 'laminar c*(G)', color=BLUE, fontsize=10, va='center')
    for r in verified:
        ax.plot(r['G'], r['general'], 's', color=WARM, markersize=7)
    for r in lind:
        ax.plot(r['G'], r['general'], 's', color=WARM, markersize=7, markerfacecolor='white', markeredgewidth=1.6)
        offset = (-44, -3) if r['G'] == 80 else (8, -3)
        ax.annotate(f"×{r['razon']:.2f}", (r['G'], r['general']), textcoords='offset points', xytext=offset,
                    fontsize=10, color=WARM)
    ax.annotate('Söderberg–Shapiro', (7, verified[1]['general']), textcoords='offset points', xytext=(-30, 10),
                fontsize=9, color=WARM)
    ax.annotate('detector de 4', (3, verified[0]['general']), textcoords='offset points', xytext=(-10, -16),
                fontsize=9, color=WARM)
    ax.text(88, .58, 'general\n(lleno: verificado;\nhueco: Lindström (32))', color=WARM, fontsize=9, va='center')
    ax.set_xscale('log', base=2)
    ax.set(xlim=(1.8, 85), ylim=(.4, 1.45), xticks=[2, 4, 8, 16, 32, 64], xticklabels=[2, 4, 8, 16, 32, 64],
           yticks=[.5, .75, 1, 1.25], xlabel='G (tamaño máximo de grupo)', ylabel='sanos acreditados por prueba')
    clean(ax)
    return png(fig), rows


# ------------------------------------------------------------------ study figures (PDF only)
def regla(G=8):
    _, _, rule, _ = rate(G)
    for m in range(2, G + 1):
        for r in range(1, m):
            k = rule[m, r]
            assert (k is None) == (2 * r > m), (m, r, k)
            assert k is None or k <= (m + 1) // 2
    fig, ax = plt.subplots(figsize=(6.4, 3.6))
    fig.subplots_adjust(left=.12, right=.98, bottom=.15, top=.95)
    for m in range(2, G + 1):
        for r in range(1, m):
            k = rule[m, r]
            color = BLUE if k else GRAY
            ax.add_patch(plt.Rectangle((r - .45, m - .45), .9, .9, color=color, alpha=.18 if k else .1, lw=0))
            ax.text(r, m, str(k) if k else '×', ha='center', va='center', fontsize=10, color=color)
    ax.set(xlim=(.4, G - .4), ylim=(1.4, G + .6), xticks=range(1, G), yticks=range(2, G + 1),
           xlabel='infectados conocidos r', ylabel='tamaño del átomo m')
    clean(ax)
    return png(fig)


def otros_q():
    qs = (.3, .5, .7, .9)
    rows = [dict(q=q, G=G, c=rate_float(G, q)[0]) for q in qs for G in range(1, 17)]
    assert rate(8, F(9, 10))[0] > 2
    write_csv('tasa_laminar_por_q.csv', rows)
    fig, ax = plt.subplots(figsize=(7.4, 3.4))
    fig.subplots_adjust(left=.1, right=.86, bottom=.18, top=.95)
    for q, color in zip(qs, (GRAY, BLUE, INK, WARM)):
        sub = [r for r in rows if r['q'] == q]
        ax.plot([r['G'] for r in sub], [r['c'] for r in sub], 'o-', color=color, lw=1.6, markersize=3)
        ax.text(16.4, sub[-1]['c'], f'q = {q}', color=color, fontsize=10, va='center')
    ax.set(xlim=(0, 16.2), ylim=(0, 5.5), xticks=[1, 4, 8, 12, 16], yticks=[0, 1, 2, 3, 4, 5],
           xlabel='G', ylabel='laminar c*(G, q) por prueba')
    clean(ax)
    return png(fig)


def build():
    t0 = time.time()
    images = {}
    images['tasa'], tasa_rows = tasa()
    tabla_c1()
    images['segunda_via'], sv_rows = segunda_via()
    images['general'], gen_rows = general()
    study = {'regla': regla(), 'otros_q': otros_q()}
    for name, content in {**images, **study}.items():
        (OUT / f'{name}.png').write_bytes(content)
    by_G = {r['G']: r['c'] for r in tasa_rows}
    k = {r['diseno']: r for r in gen_rows}
    ss = k['Söderberg–Shapiro']

    def cell(key, source, *figures):
        c = nb.v4.new_markdown_cell(source.strip(), id=key)
        c.attachments = {f'{n}.png': {'image/png': b64encode(images[n]).decode()} for n in figures}
        return c

    cells = [cell('p31-tasa', rf'''
## 1. La mejor constante laminar, para cada $G$

$q=1/2$, $u=1$, muchas pruebas y mucha gente.

![Sanos acreditados por prueba: la constante laminar crece despacio, siempre bajo 9/8; el techo de información crece como log G.](attachment:tasa.png)

Ninguna política laminar acredita más de $c^*(G)$ sanos por prueba, y repetir el mejor bloque lo alcanza. Vale $2/3$ en $G=2$, {by_G[8]:.2f} en $G=8$ y {by_G[96]:.2f} en $G=96$: siempre bajo el $9/8$ del borrador.
''', 'tasa'),
             cell('p31-potencial', r'''
## 2. Cómo se obtiene

Es el argumento de C.1 con otro potencial. En lugar de $(m-2r)^2/m$ se usa $W(m,r)$: lo que vale seguir explorando el átomo si cada prueba cuesta $c^*$. Cada prueba sube $\sum W$ a lo sumo $c^*$, así que $V_{\rm lam}\le c^*(G)\,B$.

La tabla de C.1 ($1,1,1,1,\tfrac{16}{15},\tfrac{37}{35},\tfrac{15}{14}$) se reproduce exacta.
'''),
             cell('p31-segunda-via', rf'''
## 3. Con pocas pruebas se obtiene algo menos

{len(sv_rows)} óptimos laminares exactos, $G\le4$, $B\le12$.

![Óptimo laminar exacto entre B: sube hacia c*(G) y nunca la cruza.](attachment:segunda_via.png)

Ninguno pasa de $c^*(G)\,B$. Con $G=2$ y $B=12$ el óptimo da {sv_rows[5]['por_prueba']:.3f} por prueba, contra $2/3$.
''', 'segunda_via'),
             cell('p31-general', rf'''
## 4. La ventaja del general crece con $G$

![Sanos por prueba del general (cuadros) contra la constante laminar (curva); los números indican cuántas veces gana el general.](attachment:general.png)

Con la familia de Lindström de la ecuación (32) y grupos de hasta $n_k$ personas, el general acredita {k['Lindström k=3']['razon']:.2f}, {k['Lindström k=4']['razon']:.2f} y {k['Lindström k=5']['razon']:.2f} veces lo que acredita laminar con $k=3,4,5$. Söderberg–Shapiro ya gana con $G=7$: {ss['general']:.3f} contra {ss['laminar']:.3f}.
''', 'general')]
    book = nb.v4.new_notebook(cells=cells)
    book.metadata.update(language_info={'name': 'python'}, generator='build_31_avances.py')
    nb.validate(book)
    nb.write(book, BOOK)
    print(BOOK, f'{time.time() - t0:.0f}s')


if __name__ == '__main__':
    build()
