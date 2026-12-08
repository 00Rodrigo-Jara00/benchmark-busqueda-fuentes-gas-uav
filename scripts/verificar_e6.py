#!/usr/bin/env python3
"""
Verifica una fase de E6 ya corrida: completa, sin duplicados, archivos sanos y
reproducible contra baterias anteriores.

Comprobaciones:
1. La tabla tiene EXACTAMENTE las corridas de la matriz (o de sus primeras
   ``--reps`` repeticiones): ni faltan, ni sobran, ni se repiten.
2. Hay un ``.npz`` legible por corrida y ningun temporal ``.tmp.npz``.
3. Salud de la planta: ``falla_planta`` vacia, 0 esperas agotadas, reset estable.
4. Coherencia de la sensibilidad a delta: exito == (d_min <= delta) y el
   exito implica exito con cada radio mayor.
5. Reproduccion BIT A BIT contra baterias previas (mismas claves: fase piloto,
   nivel de ruido 0, sin downwash): misma salida en exito, t_final, pasos,
   longitud, cobertura y distancia_final, como texto (17 digitos).

    python3 scripts/verificar_e6.py resultados/e6_prueba --fase piloto --reps 1 \\
        --referencia resultados/bateria_a resultados/bateria_b
"""
from __future__ import annotations

import argparse
import csv
import glob
import sys
from pathlib import Path

import numpy as np

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.matriz import enumerar

COLUMNAS_BIT_A_BIT = ('exito', 't_final', 'pasos', 'longitud', 'cobertura',
                      'distancia_final')


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('raiz', type=Path)
    ap.add_argument('--fase', required=True, choices=('piloto', 'formal'))
    ap.add_argument('--reps', type=int, default=None)
    ap.add_argument('--referencia', nargs='*', default=[],
                    help='carpetas de baterias previas (CSV por mapa y '
                         'estrategia); si una clave esta en varias, manda la ultima')
    args = ap.parse_args()

    comun = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    esperadas = [c for c in enumerar(protocolo, args.fase, comun)
                 if args.reps is None or c.clave.repeticion < args.reps]
    d = args.raiz / args.fase
    filas = list(csv.DictReader(open(d / 'tabla.csv')))
    ids = [f['identificador'] for f in filas]
    problemas = []

    # 1. completitud
    faltan = {c.identificador for c in esperadas} - set(ids)
    sobran = set(ids) - {c.identificador for c in esperadas}
    repetidas = {i for i in ids if ids.count(i) > 1}
    print(f'1. corridas: {len(ids)} en la tabla, {len(esperadas)} en la matriz; '
          f'faltan {len(faltan)}, sobran {len(sobran)}, repetidas {len(repetidas)}')
    if faltan or sobran or repetidas:
        problemas.append('completitud')

    # 2. archivos
    tmp = glob.glob(str(d / 'series' / '*.tmp.npz'))
    malos = []
    for i in ids:
        try:
            with np.load(d / 'series' / f'{i}.npz') as npz:
                if npz['trayectoria'].shape[1] != 4:
                    malos.append(i)
        except Exception:   # noqa: BLE001
            malos.append(i)
    print(f'2. series: {len(ids) - len(malos)}/{len(ids)} legibles, {len(tmp)} temporales')
    if tmp or malos:
        problemas.append('series')

    # 3. planta
    planta = [f['identificador'] for f in filas
              if f['falla_planta'] or f['esperas_agotadas'] != '0'
              or f['reset_estable'] != 'True']
    print(f'3. planta: {len(filas) - len(planta)}/{len(filas)} limpias {planta or ""}')
    if planta:
        problemas.append('planta')

    # 4. sensibilidad
    incoherentes = []
    for f in filas:
        exito = f['exito'] == 'True'
        if exito != (float(f['d_min']) <= protocolo.delta):
            incoherentes.append(f['identificador'])
        for r in protocolo.delta_sensibilidad:
            if exito and f[f'exito_{r:g}m'] != 'True':
                incoherentes.append(f['identificador'])
    print(f'4. sensibilidad a delta: {len(incoherentes)} incoherentes')
    if incoherentes:
        problemas.append('sensibilidad')

    # 5. bit a bit
    referencia = {}
    for carpeta in args.referencia:
        for p in sorted(glob.glob(f'{carpeta}/mapa*_*.csv')):
            for r in csv.DictReader(open(p)):
                # La ULTIMA carpeta manda: p. ej. el DQN v3
                # reemplaza al v1 (otro modelo).
                referencia[r['identificador']] = (p, r)
    comparadas = distintas = 0
    for f in filas:
        if f['downwash'] == 'True' or f['identificador'] not in referencia:
            continue
        p, r = referencia[f['identificador']]
        comparadas += 1
        dif = [k for k in COLUMNAS_BIT_A_BIT if r.get(k) != f[k]]
        if dif:
            distintas += 1
            print(f'   DISTINTA {f["identificador"]} ({p}): '
                  + ', '.join(f'{k} {r.get(k)} -> {f[k]}' for k in dif))
    print(f'5. bit a bit: {comparadas - distintas}/{comparadas} identicas '
          f'(sin referencia: {len(filas) - comparadas})')
    if distintas or (args.referencia and not comparadas):
        problemas.append('bit a bit')

    print('OK' if not problemas else f'PROBLEMAS: {problemas}')
    return 1 if problemas else 0


if __name__ == '__main__':
    sys.exit(main())
