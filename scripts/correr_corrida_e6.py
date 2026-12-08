#!/usr/bin/env python3
"""
Corre UNA corrida de la matriz de E6 sobre el Gazebo vivo y la registra.

No se usa a mano: lo llama ``scripts/e6.py``, que levanta un Gazebo nuevo
(PAUSADO, sin -r) para cada corrida y lo mata al terminar (dos
corridas seguidas sobre el mismo servidor no son reproducibles bit a bit).

La corrida se identifica por su nombre en la matriz; si no esta en la matriz
de la fase, el script se niega a correrla. Escribe la fila en
``<salida>/<fase>/tabla.csv`` y las series en ``<salida>/<fase>/series/``.

    python3 scripts/correr_corrida_e6.py --fase piloto \\
        --id piloto__mapa2__ruido1__polilla__rep003 --salida resultados/e6
"""
from __future__ import annotations

import argparse
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.episodio import medir_memoria
from tesis_sim.estrategia import VistaMapa
from tesis_sim.matriz import enumerar
from tesis_sim.piloto import PilotoGazebo
from tesis_sim.puente import puente_gazebo
from tesis_sim.runner import Registro, crear_entorno, ejecutar, fila, series


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--fase', required=True, choices=('piloto', 'formal'))
    ap.add_argument('--id', required=True, help='identificador de la corrida')
    ap.add_argument('--salida', type=Path, required=True)
    args = ap.parse_args()

    comun = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    corridas = {c.identificador: c for c in enumerar(protocolo, args.fase, comun)}
    if args.id not in corridas:
        sys.exit(f'FALLO: {args.id} no esta en la matriz de la fase {args.fase}.')
    corrida = corridas[args.id]
    registro = Registro(args.salida, args.fase)
    if args.id in registro.hechas():
        sys.exit(f'FALLO: {args.id} ya esta registrada.')

    pids = subprocess.run(['pgrep', '-f', '^ign gazebo'],
                          capture_output=True, text=True).stdout.split()
    if len(pids) != 1:
        sys.exit(f'FALLO: hay {len(pids)} servidores de Gazebo; se necesita '
                 'exactamente uno, PAUSADO.')

    mundo = Path(corrida.mapa_yaml).stem          # mapa_2.yaml -> mapa_2
    with puente_gazebo(
            [f'/world/{mundo}/control@ros_gz_interfaces/srv/ControlWorld'],
            mundo_viento=mundo):
        rclpy.init()
        nodo = Node('correr_corrida_e6')
        try:
            piloto = PilotoGazebo(mundo, comun.uav.velocidad_max_horizontal,
                                  comun.uav.velocidad_max_vertical, nodo=nodo)
            env = crear_entorno(corrida, comun, protocolo, piloto)
            esperas0 = piloto.esperas_agotadas
            t0 = time.perf_counter()
            try:
                ep, estrategia = ejecutar(corrida, env, protocolo)
            finally:
                piloto.detener()
            pared = time.perf_counter() - t0
            medir_memoria(protocolo.estrategia(corrida.clave.estrategia), ep,
                          VistaMapa.de_entorno(env), protocolo.semilla_maestra)
            f = fila(corrida, ep, env, protocolo, estrategia)
            f.update({
                'pared_s': round(pared, 1),
                'rtf': round(ep.t_final / pared, 2) if pared > 0 else None,
                'esperas_agotadas': piloto.esperas_agotadas - esperas0,
            })
            registro.guardar(f, series(ep, env))
            print(f'{args.id}  exito={int(ep.exito)}  t={ep.t_final:6.1f}s  '
                  f'pasos={ep.pasos:3d}  d_min={f["d_min"]:.1f}m  '
                  f'planta={ep.falla_planta or "ok"}  RTF={f["rtf"]}  '
                  f'mem={ep.memoria_pico / 2**20:.1f}MB', flush=True)
        finally:
            nodo.destroy_node()
            rclpy.shutdown()


if __name__ == '__main__':
    main()
