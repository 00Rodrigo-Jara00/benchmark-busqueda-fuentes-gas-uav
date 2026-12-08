#!/usr/bin/env python3
"""
Mide la AUTORIDAD de control del X3 bajo el viento de un mapa.

Por que existe
--------------
El barrido de ``<maximumLinearAcceleration>`` con un random walk no era un experimento controlado: con cada valor el UAV sigue una
trayectoria distinta, cruza rafagas distintas en lugares distintos (cerca o
lejos del borde de Omega), y el resultado mezcla el efecto de la autoridad con
el azar de la trayectoria. Asi aparecio que 5 m/s^2 "salia peor" que 4.

Aca se fija todo lo demas:

* **Prueba 1, sostener**: el UAV sostiene un punto fijo durante ``--duracion`` s.
  La serie de viento depende SOLO de la semilla y del tiempo de simulacion, asi
  que con la misma clave todas las variantes del SDF reciben EXACTAMENTE las
  mismas rafagas. Mide cuanto lo desplazan.
* **Prueba 2, vaiven**: alterna ESTE/OESTE entre dos celdas vecinas (a favor y
  en contra del viento), ``--vaivenes`` veces. Mide el costo y las llegadas en
  el peor caso de navegacion, sin depender de la geometria del mapa.

Uso (mundo PAUSADO; el nombre del mundo es el del SDF, aunque sea una copia):
    ign gazebo -s -v 1 /tmp/mapa_3_a4.sdf &
    python3 scripts/medir_autoridad.py --mundo mapa_3 --mapa mapa_3.yaml
"""
from __future__ import annotations

import argparse
import sys

import numpy as np
import rclpy
from rclpy.node import Node

from tesis_sim.config import (
    cargar_entorno_comun,
    cargar_escenario,
    cargar_protocolo,
)
from tesis_sim.entorno import Accion, UAVEnv
from tesis_sim.piloto import PilotoGazebo
from tesis_sim.puente import puente_gazebo
from tesis_sim.semillas import ClaveCorrida


def _celda_de_prueba(env):
    """Celda libre, centrada, con sus vecinas ESTE y OESTE libres."""
    nx, ny = env.dominio.n_celdas
    candidatas = sorted(
        ((i, j) for i in range(1, nx - 1) for j in range(1, ny - 1)
         if all(env.celda_libre(i + d, j) for d in (-1, 0, 1))),
        key=lambda c: (c[0] - nx / 2) ** 2 + (c[1] - ny / 2) ** 2)
    if not candidatas:
        sys.exit('no hay celda de prueba libre')
    return candidatas[0]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument('--mundo', default='mapa_3')
    ap.add_argument('--mapa', default='mapa_3.yaml')
    ap.add_argument('--repeticion', type=int, default=0)
    ap.add_argument('--duracion', type=float, default=120.0)
    ap.add_argument('--vaivenes', type=int, default=20)
    ap.add_argument('--etiqueta', default='')
    ap.add_argument('--kp', type=float, default=None,
                    help='sobrescribe ganancia_posicion del piloto')
    ap.add_argument('--ki', type=float, default=None,
                    help='sobrescribe ganancia_integral del piloto')
    args = ap.parse_args()

    with puente_gazebo(
            [f'/world/{args.mundo}/control@ros_gz_interfaces/srv/ControlWorld'],
            mundo_viento=args.mundo):
        rclpy.init()
        nodo = Node('medir_autoridad')
        try:
            comun = cargar_entorno_comun()
            protocolo = cargar_protocolo('protocolo.yaml', comun)
            escenario = cargar_escenario(args.mapa, comun)
            piloto = PilotoGazebo(args.mundo, comun.uav.velocidad_max_horizontal,
                                  comun.uav.velocidad_max_vertical, nodo=nodo)
            if args.kp is not None:
                piloto.ganancia_posicion = args.kp
            if args.ki is not None:
                piloto.ganancia_integral = args.ki
            env = UAVEnv(escenario, comun, protocolo, piloto)
            env.reset(ClaveCorrida(estrategia='autoridad', mapa_id=escenario.id,
                                   nivel_ruido_idx=0, repeticion=args.repeticion,
                                   fase='piloto'))
            i, j = _celda_de_prueba(env)
            cx, cy = env.dominio.centro_celda(i, j)
            z = env.dominio.altitud_vuelo
            piloto.teletransportar(cx, cy, z)
            piloto.estabilizar((cx, cy), z)

            # -- prueba 1: sostener ------------------------------------------
            n0 = len(env.trayectoria)
            vientos = []

            def tick(t, x, y, zz):
                env._tick(t, x, y, zz)
                vientos.append(env.serie_viento.actual().u)

            piloto.sostener((cx, cy), z, duracion=args.duracion,
                            en_cada_tick=tick)
            tray = np.array(env.trayectoria[n0:])
            err = np.hypot(tray[:, 1] - cx, tray[:, 2] - cy)
            u = np.array(vientos)

            # -- prueba 2: vaiven ---------------------------------------------
            costos, fallos = {'ESTE': [], 'OESTE': []}, 0
            for k in range(args.vaivenes):
                accion = Accion.ESTE if k % 2 == 0 else Accion.OESTE
                t0 = piloto.tiempo()
                r = env.step(accion)
                costos[accion.name].append(piloto.tiempo() - t0)
                fallos += 0 if r.info.get('llego', True) else 1
            piloto.detener()
        finally:
            nodo.destroy_node()
            rclpy.shutdown()

    print(f'{args.etiqueta:>6s} rep={args.repeticion}  SOSTENER {args.duracion:.0f}s: '
          f'err medio {err.mean():5.2f} m  p95 {np.percentile(err, 95):5.2f}  '
          f'max {err.max():5.2f}  >1m {np.mean(err > 1.0):5.1%}  '
          f'z [{tray[:, 3].min():.1f},{tray[:, 3].max():.1f}]  '
          f'u max {u.max():4.1f}  | VAIVEN: ESTE {np.mean(costos["ESTE"]):5.2f}s  '
          f'OESTE {np.mean(costos["OESTE"]):5.2f}s  max '
          f'{max(costos["ESTE"] + costos["OESTE"]):5.1f}s  no llego {fallos}/{args.vaivenes}  '
          f'esperas agotadas {piloto.esperas_agotadas}')


if __name__ == '__main__':
    main()
