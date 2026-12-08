#!/usr/bin/env python3
"""Verificacion cruzada de tesis_sim.analisis contra statsmodels (plan E7, decision 12c).

Dos fases, para no instalar statsmodels en el entorno de la tesis:

1. ``casos`` (en el entorno del benchmark): genera los casos de prueba (deterministas) y
   los resultados de NUESTRO codigo -> ``casos.json``.
2. ``referencia`` (en un entorno uv TEMPORAL con statsmodels): calcula los
   valores de statsmodels -> ``referencia.json`` + ``informe.md`` con la
   comparacion. Este archivo NO importa tesis_sim en esta fase.

Uso:
    python3 scripts/verificar_statsmodels.py casos --salida DIR
    uv run --no-project --with statsmodels==0.14.4 --with numpy --with scipy \
        python -I scripts/verificar_statsmodels.py referencia --salida DIR

Casos (sin datos reales):
* McNemar: TODAS las tablas con n = 90 pares (b + c <= 90): exacto y
  asintotico sin correccion (= Tango con d = 0).
* Cochran Q: matrices 90 x 3 y 90 x 6 con pareo (latente comun), mas bordes
  (todas concordantes, una sola fila discordante, un algoritmo perfecto).
* Holm: vectores de 3, 6 y 15 p-valores, con empates, ceros, unos y valores
  que cruzan 1 al multiplicar.
"""

from __future__ import annotations

import argparse
import json
import os
import platform
import sys

TOL_REL = 1e-9
TOL_ABS = 1e-12
SEMILLA = 20261108
N_PARES = 90


# --------------------------------------------------------------------------
# Fase 1: casos + nuestro codigo
# --------------------------------------------------------------------------

def _matrices_cochran(rng):
    import numpy as np
    from scipy.stats import norm
    mats = []
    for k in (3, 6):
        for i in range(150):
            rho = rng.uniform(0.0, 0.9)
            p = rng.uniform(0.02, 0.98, size=k)
            g = rng.standard_normal((N_PARES, 1))
            z = rho * g + np.sqrt(1 - rho ** 2) * rng.standard_normal((N_PARES, k))
            mats.append((norm.cdf(z) < p).astype(int))
    bordes = []
    for k in (3, 6):
        todo = np.zeros((N_PARES, k), dtype=int)
        todo[:40] = 1
        bordes.append(todo)                      # todas concordantes
        una = todo.copy()
        una[50, 0] = 1
        bordes.append(una)                       # una sola fila discordante
        perfecto = (rng.random((N_PARES, k)) < 0.4).astype(int)
        perfecto[:, 0] = 1
        bordes.append(perfecto)                  # un algoritmo acierta todo
    return mats + bordes


def _vectores_holm(rng):
    import numpy as np
    vecs = []
    for m in (3, 6, 15):
        for _ in range(100):
            v = rng.uniform(0, 0.2, size=m) ** rng.uniform(0.5, 3)
            vecs.append(v)
    vecs.append(np.array([0.01, 0.01, 0.01]))
    vecs.append(np.array([0.0, 1.0, 0.5]))
    vecs.append(np.array([0.4, 0.4, 0.4, 0.4, 0.4, 0.4]))
    vecs.append(np.array([0.004] * 15))
    vecs.append(np.array([0.003, 0.02, 0.02, 0.03, 0.9] + [0.5] * 10))
    return vecs


def fase_casos(salida: str) -> None:
    import numpy as np
    import scipy
    sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)),
                                    '..', 'src', 'tesis_sim'))
    from tesis_sim import analisis as A

    rng = np.random.default_rng(SEMILLA)
    mcnemar = []
    for b in range(N_PARES + 1):
        for c in range(N_PARES + 1 - b):
            mcnemar.append({'b': b, 'c': c, 'n': N_PARES,
                            'exacto': A.mcnemar_exacto(b, c),
                            'asintotico': A.tango_p(b, c, N_PARES)})
    cochran = []
    for m in _matrices_cochran(rng):
        r = A.cochran_q(m)
        cochran.append({'matriz': [''.join(map(str, fila)) for fila in m],
                        'q': r.q, 'gl': r.gl, 'p': r.p})
    holm = [{'p': v.tolist(), 'ajustados': A.holm(v).tolist()} for v in _vectores_holm(rng)]
    os.makedirs(salida, exist_ok=True)
    with open(os.path.join(salida, 'casos.json'), 'w') as f:
        json.dump({'semilla': SEMILLA,
                   'entorno': {'python': platform.python_version(),
                               'numpy': np.__version__, 'scipy': scipy.__version__},
                   'mcnemar': mcnemar, 'cochran': cochran, 'holm': holm}, f)
    print(f'casos: {len(mcnemar)} McNemar, {len(cochran)} Cochran, {len(holm)} Holm')


# --------------------------------------------------------------------------
# Fase 2: statsmodels + comparacion
# --------------------------------------------------------------------------

def _cerca(a, b) -> bool:
    import math
    if a is None or b is None:
        return a is b
    if math.isnan(a) or math.isnan(b):
        return math.isnan(a) and math.isnan(b)
    return abs(a - b) <= TOL_ABS + TOL_REL * abs(b)


def fase_referencia(salida: str) -> int:
    import numpy as np
    import scipy
    import statsmodels
    from statsmodels.stats.contingency_tables import cochrans_q, mcnemar
    from statsmodels.stats.multitest import multipletests

    with open(os.path.join(salida, 'casos.json')) as f:
        casos = json.load(f)

    filas = []      # (prueba, n_casos, n_ok, max_dif, nota)
    ref = {'mcnemar': [], 'cochran': [], 'holm': []}

    # McNemar. Tabla 2x2 [[a, b], [c, d]]: solo importan los discordantes.
    malos = {'exacto': [], 'asintotico': []}
    dif = {'exacto': 0.0, 'asintotico': 0.0}
    for cs in casos['mcnemar']:
        b, c, n = cs['b'], cs['c'], cs['n']
        tabla = np.array([[0, b], [c, n - b - c]])
        pe = float(mcnemar(tabla, exact=True).pvalue)
        if b + c == 0:
            pa = 1.0      # statsmodels da nan (0/0); el plan fija p = 1 (11d)
        else:
            pa = float(mcnemar(tabla, exact=False, correction=False).pvalue)
        ref['mcnemar'].append({'b': b, 'c': c, 'n': n, 'exacto': pe, 'asintotico': pa})
        for clave, v in (('exacto', pe), ('asintotico', pa)):
            dif[clave] = max(dif[clave], abs(cs[clave] - v))
            if not _cerca(cs[clave], v):
                malos[clave].append((b, c, cs[clave], v))
    nm = len(casos['mcnemar'])
    filas.append(('McNemar exacto (binomial)', nm, nm - len(malos['exacto']), dif['exacto'], ''))
    filas.append(('McNemar asintotico sin correccion = Tango(d=0)', nm,
                  nm - len(malos['asintotico']), dif['asintotico'],
                  'b+c=0: statsmodels da nan; el plan fija p = 1 (decision 11d)'))

    # Cochran Q
    malos_c = []
    dq = dp = 0.0
    nota_c = ''
    for cs in casos['cochran']:
        m = np.array([[int(ch) for ch in fila] for fila in cs['matriz']])
        with np.errstate(divide='ignore', invalid='ignore'):
            r = cochrans_q(m, return_object=True)
        q, p, gl = float(r.statistic), float(r.pvalue), int(r.df)
        indefinido = not np.isfinite(q)
        if indefinido:
            nota_c = 'todas concordantes: statsmodels da nan (0/0); el plan fija Q = 0, p = 1'
            q, p = 0.0, 1.0
        ref['cochran'].append({'q': float(r.statistic) if not indefinido else None,
                               'p': float(r.pvalue) if not indefinido else None, 'gl': gl})
        dq = max(dq, abs(cs['q'] - q))
        dp = max(dp, abs(cs['p'] - p))
        if not (_cerca(cs['q'], q) and _cerca(cs['p'], p) and cs['gl'] == gl):
            malos_c.append((cs['q'], q, cs['p'], p))
    nc = len(casos['cochran'])
    filas.append(('Cochran Q (estadistico)', nc, nc - len(malos_c), dq, nota_c))
    filas.append(('Cochran Q (p)', nc, nc - len(malos_c), dp, ''))

    # Holm
    malos_h = []
    dh = 0.0
    for cs in casos['holm']:
        aj = multipletests(cs['p'], alpha=0.05, method='holm')[1]
        ref['holm'].append({'ajustados': [float(x) for x in aj]})
        dh = max(dh, float(np.max(np.abs(np.array(cs['ajustados']) - aj))))
        if not all(_cerca(a, b) for a, b in zip(cs['ajustados'], aj)):
            malos_h.append((cs['p'], cs['ajustados'], list(aj)))
    nh = len(casos['holm'])
    filas.append(('Holm (p ajustados)', nh, nh - len(malos_h), dh, ''))

    entorno_ref = {'python': platform.python_version(), 'numpy': np.__version__,
                   'scipy': scipy.__version__, 'statsmodels': statsmodels.__version__}
    with open(os.path.join(salida, 'referencia.json'), 'w') as f:
        json.dump({'entorno': entorno_ref, 'tolerancia': {'rel': TOL_REL, 'abs': TOL_ABS},
                   **ref}, f)

    total_malos = len(malos['exacto']) + len(malos['asintotico']) + len(malos_c) + len(malos_h)
    lineas = ['# Verificación cruzada contra statsmodels (plan E7, decisión 12c)', '',
              f"- Nuestro código: Python {casos['entorno']['python']}, numpy "
              f"{casos['entorno']['numpy']}, scipy {casos['entorno']['scipy']} (entorno del benchmark).",
              f"- Referencia: statsmodels {entorno_ref['statsmodels']}, Python "
              f"{entorno_ref['python']}, numpy {entorno_ref['numpy']}, scipy "
              f"{entorno_ref['scipy']} (entorno uv temporal).",
              f'- Tolerancia: |dif| ≤ {TOL_ABS:g} + {TOL_REL:g}·|ref|. Semilla de los casos: '
              f"{casos['semilla']}.", '',
              '| Prueba | Casos | Coinciden | Máx. diferencia absoluta | Nota |',
              '|---|---:|---:|---:|---|']
    for prueba, n, ok, d, nota in filas:
        lineas.append(f'| {prueba} | {n} | {ok} | {d:.2e} | {nota} |')
    lineas += ['', f'**Resultado: {"TODO COINCIDE" if total_malos == 0 else f"{total_malos} DISCREPANCIAS"}.**']
    if total_malos:
        lineas += ['', '## Discrepancias (primeras 20 de cada prueba)', '',
                   f"McNemar exacto: {malos['exacto'][:20]}",
                   f"McNemar asintótico: {malos['asintotico'][:20]}",
                   f'Cochran: {malos_c[:20]}', f'Holm: {malos_h[:20]}']
    texto = '\n'.join(lineas) + '\n'
    with open(os.path.join(salida, 'informe.md'), 'w') as f:
        f.write(texto)
    print(texto)
    return 1 if total_malos else 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('fase', choices=['casos', 'referencia'])
    ap.add_argument('--salida', required=True)
    a = ap.parse_args()
    if a.fase == 'casos':
        fase_casos(a.salida)
        return 0
    return fase_referencia(a.salida)


if __name__ == '__main__':
    sys.exit(main())
