#!/usr/bin/env python3
"""
Curvas de exito vs t_max y criterio de calibracion.

Criterio (fijado el 08/10, ANTES de ver datos): t_max es
el MENOR valor de la grilla con el que ninguna estrategia queda en 0 % ni en
100 % de exito en ningun mapa, excluyendo el random walk.

- Estrategias sin t_max en su logica: exito a T  <=>  exito y t_loc <= T,
  sobre la bateria a 900 s (resultados/tmax_900).
- KLD: solo tiene los puntos 300 / 600 / 900 s (corridas aparte). Para un T
  intermedio se exige, de forma conservadora, que cumpla en los dos puntos
  vecinos, y se marca.
- Control: el recorte a 300 s debe reproducir la bateria previa a 300 s
  (resultados/bateria_300s, mismas claves), si no, el recorte NO es valido.

Uso: python3 scripts/curvas_tmax.py [--raiz resultados]
"""
from __future__ import annotations

import argparse
import csv
import math
from pathlib import Path

GRILLA = list(range(150, 901, 50))
ESTRATEGIAS = ('lawnmower', 'polilla', 'polilla_surge', 'random_walk',
               'trayectoria_predefinida', 'dqn')
EXCLUIDAS = ('random_walk',)
KLD = 'kld_clustering'
PUNTOS_KLD = (300, 600, 900)


def leer(ruta: Path) -> list[dict]:
    if not ruta.exists():
        return []
    with open(ruta) as f:
        return list(csv.DictReader(f))


def exito_a(fila: dict, t: float) -> bool:
    if fila['exito'] != 'True':
        return False
    t_loc = float(fila['t_loc'])
    return not math.isnan(t_loc) and t_loc <= t


def tasa(filas: list[dict], t: float) -> float:
    return sum(exito_a(f, t) for f in filas) / len(filas) if filas else math.nan


def sin_saturar(p: float) -> bool:
    return 0.0 < p < 1.0


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--raiz', type=Path, default=Path('resultados'))
    args = ap.parse_args()
    r = args.raiz
    datos = {(m, e): leer(r / 'tmax_900' / f'mapa{m}_{e}.csv')
             for m in (1, 2, 3) for e in ESTRATEGIAS}
    kld = {(m, t): leer(r / (f'tmax_kld_{t}' if t != 900 else 'tmax_900')
                        / f'mapa{m}_{KLD}.csv')
           for m in (1, 2, 3) for t in PUNTOS_KLD}

    print('== Corridas y fallas de planta')
    for (m, e), filas in sorted(datos.items()):
        fallas = sum(1 for f in filas if f.get('falla_planta'))
        print(f'mapa {m} {e:24s} n={len(filas):2d}  falla_planta={fallas}')
    for (m, t), filas in sorted(kld.items()):
        fallas = sum(1 for f in filas if f.get('falla_planta'))
        print(f'mapa {m} {KLD} @{t:3d}s       n={len(filas):2d}  falla_planta={fallas}')

    print('\n== Control: recorte a 300 s vs bateria previa a 300 s (mismas claves)')
    for (m, e), filas in sorted(datos.items()):
        ref = {f['identificador']: f for f in leer(r / 'bateria_300s' / f'mapa{m}_{e}.csv')}
        comunes = [f for f in filas if f['identificador'] in ref]
        if not comunes:
            continue
        distintas = sum(exito_a(f, 300) != (ref[f['identificador']]['exito'] == 'True')
                        for f in comunes)
        print(f'mapa {m} {e:24s} comunes={len(comunes):2d}  exito distinto={distintas}')

    print('\n== Exito (%) vs t_max  [* = saturada 0/100 %]')
    cab = ''.join(f'{t:>6d}' for t in GRILLA)
    for m in (1, 2, 3):
        print(f'\nMapa {m}{"":28s}{cab}')
        for e in ESTRATEGIAS:
            celdas = ''
            for t in GRILLA:
                p = tasa(datos[(m, e)], t)
                marca = '' if sin_saturar(p) or math.isnan(p) else '*'
                celdas += f'{100 * p:5.0f}{marca or " "}'
            print(f'  {e:32s}{celdas}')
        celdas = ''
        for t in GRILLA:
            if t in PUNTOS_KLD:
                p = tasa(kld[(m, t)], t)
                marca = '' if sin_saturar(p) or math.isnan(p) else '*'
                celdas += f'{100 * p:5.0f}{marca or " "}'
            else:
                celdas += f'{"·":>6s}'
        print(f'  {KLD:32s}{celdas}')

    print('\n== Criterio (sin random walk)')
    def kld_ok(t: int) -> tuple[bool, bool]:
        def punto(tp):
            return all(sin_saturar(tasa(kld[(m, tp)], tp)) for m in (1, 2, 3))
        if t in PUNTOS_KLD:
            return punto(t), False
        vecinos = [max(p for p in PUNTOS_KLD if p < t) if t > 300 else None,
                   min(p for p in PUNTOS_KLD if p > t)]
        return all(v is not None and punto(v) for v in vecinos), True

    elegido = None
    for t in GRILLA:
        malas = [(m, e) for m in (1, 2, 3) for e in ESTRATEGIAS
                 if e not in EXCLUIDAS and not sin_saturar(tasa(datos[(m, e)], t))]
        ok_kld, interpolado = kld_ok(t)
        cumple = not malas and ok_kld
        nota = ' (KLD por vecinos)' if interpolado else ''
        print(f't_max {t:3d} s: {"CUMPLE" if cumple else "no"}{nota}'
              + ('' if not malas else f'  saturadas: {malas}')
              + ('' if ok_kld else '  KLD saturado'))
        if cumple and elegido is None:
            elegido = (t, interpolado)
    if elegido is None:
        print('\n=> NINGUN t_max de la grilla cumple el criterio. Hay que decidir otro criterio.')
    else:
        t, interp = elegido
        print(f'\n=> t_max segun el criterio: {t} s'
              + ('  OJO: entre puntos del KLD: revisar' if interp else ''))


if __name__ == '__main__':
    main()
