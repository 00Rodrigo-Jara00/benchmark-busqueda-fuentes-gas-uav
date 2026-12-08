#!/usr/bin/env python3
"""Potencia del diseño de E7 (plan §13 + enmienda 4). Sin datos reales.

Diseño registrado ANTES de correr.

A. Pares de éxito (Tango), exacto: curvas de potencia y diferencia mínima
   detectable (DMD, potencia >= 80 %) con alfa/m y alfa; m = 15 (x1) y 3
   (x2,5, x5, downwash); psi = 0,10 / 0,20 / 0,40 / 0,60.
B. Equivalencia (TOST), exacto: P(equivalentes) con delta real 0 / 5 / 10.
C. Robustez, simulado: 5000 réplicas x 10 000 remuestreos por punto,
   tasa x1 = 20 / 35 / 50 %, rho = 0,2 / 0,5 / 0,8, caída 0 ... min(0,40; p1).

Uso:  python3 scripts/potencia_e7.py [--salida DIR] [--replicas N] [--remuestreos B] [--procesos P]
"""

from __future__ import annotations

import os

os.environ.setdefault('OMP_NUM_THREADS', '1')
os.environ.setdefault('OPENBLAS_NUM_THREADS', '1')

import argparse  # noqa: E402
import csv  # noqa: E402
import json  # noqa: E402
import platform  # noqa: E402
import subprocess  # noqa: E402
import sys  # noqa: E402
import time  # noqa: E402
from multiprocessing import Pool  # noqa: E402

import numpy as np  # noqa: E402
import scipy  # noqa: E402

sys.path.insert(0, os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'src', 'tesis_sim'))
from tesis_sim import simulacion_e7 as S  # noqa: E402

SEMILLA = 20261107
ALFA = 0.05
PSIS = (0.10, 0.20, 0.40, 0.60)
FAMILIAS = (('x1 (15 pares)', 15), ('x2,5 / x5 / downwash (3)', 3))
TASAS = (0.20, 0.35, 0.50)
RHOS = (0.2, 0.5, 0.8)
M_ROBUSTEZ = 6


def _pct(x):
    return f'{100 * x:.1f}'.replace('.', ',')


def _pts(d):
    return '—' if d is None else f'{100 * d:.0f}'


def _csv(ruta, filas):
    with open(ruta, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)


def parte_ab(salida):
    t = S.tablas_tango(90, 0.15)
    curvas, dmds, equiv = [], [], []
    for nombre, m in FAMILIAS:
        for psi in PSIS:
            fila_dmd = {'familia': nombre, 'm': m, 'psi': psi}
            for etiqueta, alfa in (('holm_inferior', ALFA / m), ('holm_superior', ALFA)):
                deltas, pot = S.curva_tango(t, psi, alfa)
                curvas += [{'familia': nombre, 'm': m, 'psi': psi, 'alfa': alfa,
                            'cota': etiqueta, 'delta': d, 'potencia': p}
                           for d, p in zip(deltas, pot)]
                fila_dmd[etiqueta] = S.dmd(deltas, pot)
            dmds.append(fila_dmd)
            for d in (0.0, 0.05, 0.10):
                if d > psi + 1e-12:
                    continue
                equiv.append({'familia': nombre, 'm': m, 'psi': psi, 'delta': d,
                              'holm_inferior': S.prob_rechazo(t, psi, d, 'tost', ALFA / m),
                              'holm_superior': S.prob_rechazo(t, psi, d, 'tost', ALFA)})
    _csv(os.path.join(salida, 'tango_curvas.csv'), curvas)
    _csv(os.path.join(salida, 'tango_dmd.csv'), dmds)
    _csv(os.path.join(salida, 'equivalencia.csv'), equiv)
    return dmds, equiv


def _tarea(args):
    i_tasa, i_rho, caida, replicas, remuestreos = args
    semilla = np.random.SeedSequence([SEMILLA, i_tasa, i_rho])
    r = S.potencia_robustez(TASAS[i_tasa], caida, RHOS[i_rho], replicas, remuestreos,
                            semilla, [ALFA / M_ROBUSTEZ, ALFA])
    return {'tasa_x1': TASAS[i_tasa], 'rho': RHOS[i_rho], 'caida_nominal': caida, **r}


def parte_c(salida, replicas, remuestreos, procesos):
    tareas = []
    for i_t, p1 in enumerate(TASAS):
        for i_r, _ in enumerate(RHOS):
            n = int(np.floor(min(0.40, p1) / 0.01 + 1e-9))
            tareas += [(i_t, i_r, round(j * 0.01, 10), replicas, remuestreos) for j in range(n + 1)]
    t0 = time.time()
    filas = []
    with Pool(procesos) as pool:
        for k, r in enumerate(pool.imap_unordered(_tarea, tareas, chunksize=1), 1):
            filas.append(r)
            if k % 20 == 0 or k == len(tareas):
                print(f'robustez: {k}/{len(tareas)} puntos, {time.time() - t0:.0f} s', flush=True)
    filas.sort(key=lambda f: (f['tasa_x1'], f['rho'], f['caida_nominal']))
    planas = [{'tasa_x1': f['tasa_x1'], 'rho': f['rho'], 'caida_nominal': f['caida_nominal'],
               'verdad_a': f['verdad_a'], 'verdad_b': f['verdad_b'],
               'pot_a_holm_inferior': f['potencia_a'][0], 'pot_a_holm_superior': f['potencia_a'][1],
               'pot_b_holm_inferior': f['potencia_b'][0], 'pot_b_holm_superior': f['potencia_b'][1]}
              for f in filas]
    _csv(os.path.join(salida, 'robustez_curvas.csv'), planas)
    resumen = []
    for p1 in TASAS:
        for rho in RHOS:
            sel = [f for f in planas if f['tasa_x1'] == p1 and f['rho'] == rho]
            fila = {'tasa_x1': p1, 'rho': rho}
            for clave, verdad in (('a', 'verdad_a'), ('b', 'verdad_b')):
                for cota in ('holm_inferior', 'holm_superior'):
                    fila[f'{clave}_{cota}'] = S.dmd([f[verdad] for f in sel],
                                                    [f[f'pot_{clave}_{cota}'] for f in sel])
            resumen.append(fila)
    return resumen, round(time.time() - t0, 1)


def informe(dmds, equiv, rob, meta):
    L = ['# Potencia del diseño de E7 (plan §13 + enmienda 4)', '',
         f"Diseño registrado antes de correr. Commit {meta['commit']}. "
         f"Python {meta['python']}, numpy {meta['numpy']}, scipy {meta['scipy']}. Sin datos reales.", '',
         'DMD = diferencia mínima detectable con potencia ≥ 80 %, en puntos porcentuales. '
         'Holm queda entre las dos columnas: "α/m" es la cota pesimista (Bonferroni), '
         '"α" la optimista (último paso de Holm). "—" = no se alcanza dentro de lo posible.', '',
         '## A. Pares de éxito (Tango, exacto)', '',
         '| Familia | ψ (discordantes) | DMD con α/m | DMD con α |', '|---|---:|---:|---:|']
    for f in dmds:
        L.append(f"| {f['familia']} | {_pct(f['psi'])} % | {_pts(f['holm_inferior'])} | {_pts(f['holm_superior'])} |")
    L += ['', 'La tasa base no interviene: Tango solo ve los discordantes. Solo limita qué '
          'diferencias son posibles (Δ ≤ ψ; con tasa base 50 % y ψ = 60 %, Δ ≤ 40).', '',
          '## B. Equivalencia (TOST ±15): probabilidad de declarar "equivalentes"', '',
          '| Familia | ψ | Δ real | con α/m | con α |', '|---|---:|---:|---:|---:|']
    for f in equiv:
        L.append(f"| {f['familia']} | {_pct(f['psi'])} % | {_pts(f['delta'])} | "
                 f"{_pct(f['holm_inferior'])} % | {_pct(f['holm_superior'])} % |")
    L += ['', f"## C. Robustez (bootstrap, {meta['replicas']} réplicas × {meta['remuestreos']} remuestreos por punto)", '',
          '(a) = caída de un algoritmo; (b) = diferencia de caídas entre dos. m = 6. '
          'DMD en puntos de caída VERDADERA.', '',
          '| Tasa ×1 | ρ | (a) α/m | (a) α | (b) α/m | (b) α |', '|---:|---:|---:|---:|---:|---:|']
    for f in rob:
        L.append(f"| {_pct(f['tasa_x1'])} % | {str(f['rho']).replace('.', ',')} | {_pts(f['a_holm_inferior'])} | "
                 f"{_pts(f['a_holm_superior'])} | {_pts(f['b_holm_inferior'])} | {_pts(f['b_holm_superior'])} |")
    L += ['', '(a) no depende de ρ (es un solo algoritmo); sus tres filas por tasa son '
          'réplicas independientes del mismo cálculo y deben coincidir dentro del error de simulación '
          '(±1,1 puntos de potencia).']
    return '\n'.join(L) + '\n'


def main():
    raiz = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..')
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--salida', default=os.path.join(raiz, 'resultados', 'e7_potencia'))
    ap.add_argument('--replicas', type=int, default=5000)
    ap.add_argument('--remuestreos', type=int, default=10_000)
    ap.add_argument('--procesos', type=int, default=max(1, (os.cpu_count() or 2) - 2))
    a = ap.parse_args()
    os.makedirs(a.salida, exist_ok=True)
    meta = {'commit': subprocess.run(['git', '-C', raiz, 'rev-parse', '--short', 'HEAD'],
                                     capture_output=True, text=True).stdout.strip(),
            'python': platform.python_version(), 'numpy': np.__version__, 'scipy': scipy.__version__,
            'replicas': a.replicas, 'remuestreos': a.remuestreos, 'semilla': SEMILLA,
            'procesos': a.procesos}
    t0 = time.time()
    dmds, equiv = parte_ab(a.salida)
    print(f'partes A-B (exactas): {time.time() - t0:.0f} s', flush=True)
    rob, seg = parte_c(a.salida, a.replicas, a.remuestreos, a.procesos)
    meta['segundos_robustez'] = seg
    meta['segundos'] = round(time.time() - t0, 1)
    texto = informe(dmds, equiv, rob, meta)
    with open(os.path.join(a.salida, 'informe.md'), 'w') as f:
        f.write(texto)
    with open(os.path.join(a.salida, 'metadatos.json'), 'w') as f:
        json.dump({**meta, 'dmd_tango': dmds, 'dmd_robustez': rob}, f, indent=1)
    print(texto)


if __name__ == '__main__':
    main()
