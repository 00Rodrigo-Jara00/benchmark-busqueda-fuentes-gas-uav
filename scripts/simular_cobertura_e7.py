#!/usr/bin/env python3
"""Simulaciones de cobertura y error tipo I del plan de E7 (decision 12d).

Diseño registrado ANTES de correr. Sin datos reales.

A. Tango, exacto sobre las 4186 tablas con n = 90: cobertura del IC 95 % en la
   rejilla (psi, delta), error tipo I de Tango y de McNemar exacto (delta = 0) y
   probabilidad de declarar equivalencia con delta = +-0,15.
B. Bootstrap percentil de la robustez: 5 escenarios x 4000 replicas x 10 000
   remuestreos (semilla 20261109 + indice del escenario).

Uso:  python3 scripts/simular_cobertura_e7.py [--salida DIR] [--replicas N] [--remuestreos B]
"""

from __future__ import annotations

import argparse
import csv
import json
import os
import platform
import subprocess
import sys
import time

import numpy as np
import scipy

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'tesis_sim'))
from tesis_sim import simulacion_e7 as S  # noqa: E402

COB = (0.935, 0.965)
TIPO1_MAX = 0.06
TOST_MAX = 0.05
SEMILLA = 20261109


def _csv(ruta, filas):
    with open(ruta, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def _pct(x):
    return f'{100 * x:.2f}'.replace('.', ',')


def parte_a(salida):
    t = S.tablas_tango(90, 0.15)
    rejilla = S.rejilla_tango(t)
    _csv(os.path.join(salida, 'tango_cobertura.csv'), rejilla)
    conf = [f for f in rejilla if f['confirmatoria']]
    fuera = [f for f in conf if not COB[0] <= f['cobertura'] <= COB[1]]
    desc = [f for f in rejilla if not f['confirmatoria']]

    psis = [round(0.02 * i, 2) for i in range(1, 41)]
    tipo1 = [{'psi': p, 'tango': S.prob_rechazo(t, p, 0.0, 'tango'),
              'exacto': S.prob_rechazo(t, p, 0.0, 'exacto'), 'confirmatoria': p >= 0.10}
             for p in psis]
    _csv(os.path.join(salida, 'tipo1.csv'), tipo1)
    tost = []
    for p in psis:
        if p < 0.16 - 1e-12:
            continue
        tost.append({'psi': p, 'delta_+15': S.prob_rechazo(t, p, 0.15, 'tost'),
                     'delta_-15': S.prob_rechazo(t, p, -0.15, 'tost')})
    _csv(os.path.join(salida, 'tost.csv'), tost)
    return {
        'cobertura': {'puntos_confirmatorios': len(conf), 'fuera_de_rango': fuera,
                      'min': min(f['cobertura'] for f in conf),
                      'max': max(f['cobertura'] for f in conf),
                      'min_descriptiva': min(f['cobertura'] for f in desc),
                      'max_descriptiva': max(f['cobertura'] for f in desc),
                      'puntos_descriptivos': len(desc),
                      'descriptivos_fuera': sum(not COB[0] <= f['cobertura'] <= COB[1] for f in desc)},
        'tipo1': {'max_tango_conf': max(f['tango'] for f in tipo1 if f['confirmatoria']),
                  'max_exacto_conf': max(f['exacto'] for f in tipo1 if f['confirmatoria']),
                  'max_tango_desc': max(f['tango'] for f in tipo1 if not f['confirmatoria']),
                  'max_exacto_desc': max(f['exacto'] for f in tipo1 if not f['confirmatoria']),
                  'filas': tipo1},
        'tost': {'max': max(max(f['delta_+15'], f['delta_-15']) for f in tost), 'filas': tost},
    }


def parte_b(salida, replicas, remuestreos):
    filas, resumen = [], []
    for i, esc in enumerate(S.ESCENARIOS_ROBUSTEZ):
        t0 = time.time()
        r = S.cobertura_bootstrap(esc, replicas, remuestreos, SEMILLA + i)
        nombres = S.nombres_caidas(['A', 'B', 'C'])
        for nombre, v, c, n in zip(nombres, r['verdad'], r['cobertura'], r['replicas_validas']):
            filas.append({'escenario': esc.nombre, 'cantidad': nombre, 'verdad': float(v),
                          'cobertura': float(c), 'replicas_validas': int(n),
                          'en_rango': bool(COB[0] <= c <= COB[1])})
        resumen.append({'escenario': esc.nombre, 'replicas_con_nan': r['replicas_con_nan'],
                        'segundos': round(time.time() - t0, 1)})
        print(f'{esc.nombre}: {time.time() - t0:.0f} s', flush=True)
    _csv(os.path.join(salida, 'bootstrap_cobertura.csv'), filas)
    return {'filas': filas, 'resumen': resumen}


def informe(a, b, meta):
    L = ['# Cobertura y error tipo I (plan de E7, decisión 12d)', '',
         f"Diseño registrado antes de correr. Commit {meta['commit']}. "
         f"Python {meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}. Sin datos reales.", '',
         '## A. Tango (cálculo exacto sobre las 4186 tablas con n = 90)', '']
    c = a['cobertura']
    ok_c = not c['fuera_de_rango']
    n_fuera = len(c['fuera_de_rango'])
    L += [f"- **Cobertura del IC 95 %**, región confirmatoria (ψ ≥ 0,10, {c['puntos_confirmatorios']} puntos): "
          f"mín {_pct(c['min'])} %, máx {_pct(c['max'])} % → "
          + ('**CUMPLE** [93,5; 96,5].' if ok_c else f'**NO CUMPLE** en {n_fuera} puntos.')]
    L += [f"- Descriptivo (ψ < 0,10, {c['puntos_descriptivos']} puntos): mín {_pct(c['min_descriptiva'])} %, "
          f"máx {_pct(c['max_descriptiva'])} %; fuera de [93,5; 96,5]: {c['descriptivos_fuera']}."]
    t1 = a['tipo1']
    ok_t = t1['max_tango_conf'] <= TIPO1_MAX and t1['max_exacto_conf'] <= TIPO1_MAX
    L += [f"- **Error tipo I** (Δ = 0), máximo en ψ ≥ 0,10: Tango {_pct(t1['max_tango_conf'])} %, "
          f"McNemar exacto {_pct(t1['max_exacto_conf'])} % → {'**CUMPLE** (≤ 6 %)' if ok_t else '**NO CUMPLE**'}. "
          f"Descriptivo ψ < 0,10: Tango {_pct(t1['max_tango_desc'])} %, exacto {_pct(t1['max_exacto_desc'])} %."]
    ok_e = a['tost']['max'] <= TOST_MAX
    L += [f"- **TOST con diferencia real ±15** (ψ ≥ 0,16): P(\"equivalentes\") máx {_pct(a['tost']['max'])} % → "
          f"{'**CUMPLE** (≤ 5 %)' if ok_e else '**NO CUMPLE**'}."]
    if not ok_c:
        L += ['', 'Puntos confirmatorios fuera de rango (ψ, Δ, cobertura):', '']
        L += [f"- {f['psi']:.2f}, {f['delta']:+.2f}: {_pct(f['cobertura'])} %" for f in c['fuera_de_rango']]
    L += ['', '| ψ | tipo I Tango | tipo I exacto |', '|---:|---:|---:|']
    L += [f"| {f['psi']:.2f} | {_pct(f['tango'])} % | {_pct(f['exacto'])} % |" for f in t1['filas'] if round(f['psi'] * 100) % 10 == 0 or f['psi'] < 0.1]
    L += ['', f"## B. Bootstrap percentil de la robustez ({meta['replicas']} réplicas × {meta['remuestreos']} remuestreos por escenario)", '',
          '| Escenario | Cantidad | Verdad | Cobertura | En rango |', '|---|---|---:|---:|:---:|']
    for f in b['filas']:
        L.append(f"| {f['escenario']} | {f['cantidad']} | {f['verdad']:+.3f} | {_pct(f['cobertura'])} % | "
                 f"{'sí' if f['en_rango'] else '**NO**'} |")
    fallas = [f for f in b['filas'] if not f['en_rango']]
    L += ['', 'Réplicas con algún remuestreo con p₁ = 0 (caída relativa indefinida): ' +
          '; '.join(f"{r['escenario']} {r['replicas_con_nan']}" for r in b['resumen']) + '.']
    ok_b = not fallas
    n_comb = len(b['filas'])
    veredicto_b = (f'CUMPLE en las {n_comb} combinaciones' if ok_b
                   else f'NO CUMPLE en {len(fallas)} de {n_comb} → corresponde BCa (plan §12d)')
    L += ['', f'**Bootstrap percentil: {veredicto_b}.**']
    L += ['', f"## Veredicto: {'TODOS LOS CRITERIOS SE CUMPLEN' if (ok_c and ok_t and ok_e and ok_b) else 'HAY CRITERIOS QUE NO SE CUMPLEN (ver arriba)'}"]
    return '\n'.join(L) + '\n', {'cobertura_tango': ok_c, 'tipo1': ok_t, 'tost': ok_e, 'bootstrap': ok_b}


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    raiz = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap.add_argument('--salida', default=os.path.join(raiz, 'resultados', 'e7_cobertura'))
    ap.add_argument('--replicas', type=int, default=4000)
    ap.add_argument('--remuestreos', type=int, default=10_000)
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    commit = subprocess.run(['git', '-C', raiz, 'rev-parse', '--short', 'HEAD'],
                            capture_output=True, text=True).stdout.strip()
    meta = {'commit': commit, 'python': platform.python_version(), 'numpy': np.__version__,
            'scipy': scipy.__version__, 'replicas': a.replicas, 'remuestreos': a.remuestreos,
            'semilla': SEMILLA}
    t0 = time.time()
    ra = parte_a(a.salida)
    print(f'parte A: {time.time() - t0:.0f} s', flush=True)
    rb = parte_b(a.salida, a.replicas, a.remuestreos)
    texto, criterios = informe(ra, rb, meta)
    meta['criterios'] = criterios
    meta['segundos'] = round(time.time() - t0, 1)
    with open(os.path.join(a.salida, 'informe.md'), 'w') as f:
        f.write(texto)
    with open(os.path.join(a.salida, 'metadatos.json'), 'w') as f:
        json.dump(meta, f, indent=1)
    print(texto)


if __name__ == '__main__':
    main()
