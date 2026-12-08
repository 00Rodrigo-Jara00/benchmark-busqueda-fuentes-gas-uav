#!/usr/bin/env python3
"""
Reproduce UNA corrida sobre Gazebo real y guarda su trayectoria completa.

Para diagnosticar fallas de planta: como con un
servidor nuevo por corrida el lazo es determinista bit a bit, cualquier corrida
de una bateria se puede volver a ver exactamente, ahora con la trayectoria
(t, x, y, z) de cada tick, las acciones y las celdas.

Uso (con UN servidor NUEVO y PAUSADO del mapa):
    ign gazebo -s -v 1 mapa_2.sdf &
    python3 scripts/reproducir_corrida_gazebo.py --mapa 2 --estrategia polilla \\
        --rep 6 --salida /tmp/polilla_m2_r6.pkl
    # matar ese servidor por PID al terminar

El .pkl trae: tray (lista de (t, x, y, z)), acciones (enteros de Accion),
celdas, fuente, metricas (las mismas columnas del CSV de la bateria).
"""
from __future__ import annotations

import argparse
import pickle
import sys
from pathlib import Path

import rclpy
from rclpy.node import Node

sys.path.insert(0, str(Path(__file__).resolve().parent))
from correr_baselines_gazebo import configuracion  # noqa: E402

from tesis_sim.config import (cargar_entorno_comun, cargar_escenario,  # noqa: E402
                              cargar_protocolo)
from tesis_sim.entorno import UAVEnv  # noqa: E402
from tesis_sim.episodio import correr_episodio, crear_estrategia  # noqa: E402
from tesis_sim.piloto import PilotoGazebo  # noqa: E402
from tesis_sim.puente import puente_gazebo  # noqa: E402
from tesis_sim.semillas import ClaveCorrida  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--mapa', type=int, required=True)
    ap.add_argument('--estrategia', required=True)
    ap.add_argument('--rep', type=int, required=True)
    ap.add_argument('--fase', default='piloto', choices=('piloto', 'formal'))
    ap.add_argument('--surge-celdas', type=int, default=6)
    ap.add_argument('--salida', type=Path, required=True)
    args = ap.parse_args()
    mundo = f'mapa_{args.mapa}'
    with puente_gazebo([f'/world/{mundo}/control@ros_gz_interfaces/srv/ControlWorld'],
                       mundo_viento=mundo):
        rclpy.init()
        nodo = Node('reproducir_corrida')
        try:
            comun = cargar_entorno_comun()
            prot = cargar_protocolo('protocolo.yaml', comun)
            esc = cargar_escenario(f'{mundo}.yaml', comun)
            piloto = PilotoGazebo(mundo, comun.uav.velocidad_max_horizontal,
                                  comun.uav.velocidad_max_vertical, nodo=nodo)
            env = UAVEnv(esc, comun, prot, piloto)
            cfg = configuracion(prot, args.estrategia, args.surge_celdas)
            clave = ClaveCorrida(args.estrategia, args.mapa, 0, args.rep, args.fase)
            ep = correr_episodio(env, crear_estrategia(cfg), clave)
            piloto.detener()
            with open(args.salida, 'wb') as f:
                pickle.dump({'tray': env.trayectoria,
                             'acciones': [int(a) for a in ep.acciones],
                             'celdas': [o.celda for o in ep.observaciones],
                             'fuente': env.fuente,
                             'reset_estable': env.ultimo_reset_estable,
                             'metricas': ep.metricas()}, f)
            print(f'-> {args.salida}  exito={ep.exito}  pasos={ep.pasos}  '
                  f'sin_llegar={ep.pasos_sin_llegar}  reset={env.ultimo_reset_estable}')
        finally:
            nodo.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
