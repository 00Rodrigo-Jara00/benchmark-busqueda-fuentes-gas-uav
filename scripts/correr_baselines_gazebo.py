#!/usr/bin/env python3
"""
Corre estrategias (baselines y polilla) sobre Gazebo REAL y las compara con el piloto ideal.

Por que esta prueba
-------------------
Es la primera vez que el lazo completo del benchmark —estrategia, UAVEnv,
piloto en lock-step, puente, viento a 10 Hz, sensor— corre de punta a punta
sobre el simulador real, con corridas enteras hasta el exito o t_max. Responde
dos preguntas:

1. **¿El entorno aguanta corridas completas?** Ningun paso sin llegar, ninguna
   espera agotada, reset estable, determinismo.
2. **¿Donde queda el piso real del benchmark?** La prueba de humo con el piloto
   ideal (~1 s por paso) sugeria un piso alto; en Gazebo cada paso cuesta
   1,4-2,3 s y caben menos pasos en t_max.

Para cada corrida se corre ADEMAS la misma clave con ``PilotoIdeal``: la
diferencia entre ambas es lo que la planta real le cambia al resultado.

OJO: Reproducibilidad: dos corridas seguidas sobre el MISMO
servidor de Gazebo no son identicas bit a bit (el reset hereda estado del
servidor: 0,1-0,4 m de diferencia desde el primer tick). Con un Gazebo nuevo
por corrida si lo son. Para baterias reproducibles usar
``scripts/bateria_aislada.sh``, que llama a este script corrida por corrida.

Uso (el mundo tiene que estar corriendo PAUSADO, sin -r; uno solo):
    ign gazebo -s -v 1 mapa_1.sdf &
    python3 scripts/correr_baselines_gazebo.py --mundo mapa_1 --mapa mapa_1.yaml \\
        --reps 5 --salida resultados/baselines_mapa1.csv
"""
from __future__ import annotations

import argparse
import csv
import subprocess
import sys
import time
from pathlib import Path

import rclpy
from rclpy.node import Node

from tesis_sim.config import (
    EstrategiaCfg,
    cargar_entorno_comun,
    cargar_escenario,
    cargar_protocolo,
)
from tesis_sim.entorno import UAVEnv
from tesis_sim.episodio import correr_episodio, crear_estrategia, medir_memoria
from tesis_sim.estrategia import VistaMapa
from tesis_sim.piloto import PilotoGazebo, PilotoIdeal
from tesis_sim.puente import puente_gazebo
from tesis_sim.semillas import ClaveCorrida

BASELINES = ('lawnmower', 'trayectoria_predefinida', 'random_walk')


def configuracion(protocolo, id_estrategia: str, surge_celdas: int) -> EstrategiaCfg:
    """Bloque del YAML, o el de la variante B de la polilla, que
    NO esta en la matriz de protocolo.yaml: usa los parametros de la polilla
    fiel mas ``surge_celdas``."""
    if id_estrategia != 'polilla_surge':
        return protocolo.estrategia(id_estrategia)
    base = protocolo.estrategia('polilla')
    return EstrategiaCfg(
        id='polilla_surge', nombre='Polilla + surge (variante B)', usa_sensor=True,
        familia=base.familia,
        parametros=tuple(sorted({**base.params, 'surge_celdas': surge_celdas}.items())))


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--mundo', default='mapa_1')
    ap.add_argument('--mapa', default='mapa_1.yaml')
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--rep-inicial', type=int, default=0,
                    help='primera repeticion; con --reps 1 corre una sola '
                         '(lo usa scripts/bateria_aislada.sh, que lanza un '
                         'Gazebo nuevo por corrida)')
    ap.add_argument('--fase', default='piloto', choices=('piloto', 'formal'))
    ap.add_argument('--estrategias', nargs='*', default=list(BASELINES))
    ap.add_argument('--surge-celdas', type=int, default=6,
                    help='solo para polilla_surge (variante B)')
    ap.add_argument('--salida', type=Path, required=True)
    ap.add_argument('--t-max', type=float, default=None,
                    help='presupuesto de tiempo distinto al del protocolo')
    args = ap.parse_args()

    pids = subprocess.run(['pgrep', '-f', '^ign gazebo'],
                          capture_output=True, text=True).stdout.split()
    if len(pids) != 1:
        sys.exit(f'FALLO: hay {len(pids)} servidores de Gazebo; se necesita '
                 'exactamente uno, PAUSADO.')

    with puente_gazebo(
            [f'/world/{args.mundo}/control@ros_gz_interfaces/srv/ControlWorld'],
            mundo_viento=args.mundo):
        correr(args)


def correr(args) -> None:
    rclpy.init()
    nodo = Node('correr_baselines')
    filas = []
    try:
        comun = cargar_entorno_comun()
        protocolo = cargar_protocolo('protocolo.yaml', comun)
        if args.t_max is not None:
            protocolo = protocolo.con_t_max(args.t_max)
        escenario = cargar_escenario(args.mapa, comun)
        piloto = PilotoGazebo(args.mundo, comun.uav.velocidad_max_horizontal,
                              comun.uav.velocidad_max_vertical, nodo=nodo)
        env = UAVEnv(escenario, comun, protocolo, piloto)

        for id_estrategia in args.estrategias:
            cfg = configuracion(protocolo, id_estrategia, args.surge_celdas)
            for rep in range(args.rep_inicial, args.rep_inicial + args.reps):
                clave = ClaveCorrida(id_estrategia, escenario.id, 0, rep,
                                     args.fase)
                esperas0 = piloto.esperas_agotadas
                t0 = time.perf_counter()
                estrategia = crear_estrategia(cfg)
                ep = correr_episodio(env, estrategia, clave)
                pared = time.perf_counter() - t0
                piloto.detener()
                medir_memoria(cfg, ep, VistaMapa.de_entorno(env),
                              protocolo.semilla_maestra)

                # Gemela con el piloto ideal: misma clave, misma instancia.
                env_ideal = UAVEnv(escenario, comun, protocolo, PilotoIdeal(
                    comun.uav.velocidad_max_horizontal,
                    comun.uav.velocidad_max_vertical))
                ideal = correr_episodio(env_ideal, crear_estrategia(cfg), clave)

                fila = ep.metricas()
                fila.update({
                    'mapa': args.mapa,
                    't_max': protocolo.t_max,
                    'pared_s': round(pared, 1),
                    'rtf': round(ep.t_final / pared, 2) if pared > 0 else None,
                    'reset_estable': ep.registro_entorno.get('reset_estable'),
                    'esperas_agotadas': piloto.esperas_agotadas - esperas0,
                    'distancia_inicial': round(
                        ((ep.observaciones[0].posicion[0] - ep.fuente[0]) ** 2
                         + (ep.observaciones[0].posicion[1] - ep.fuente[1]) ** 2)
                        ** 0.5, 1) if ep.observaciones else None,
                    's_por_paso': round(ep.t_final / ep.pasos, 2) if ep.pasos else None,
                    'ideal_exito': ideal.exito,
                    'ideal_t_final': round(ideal.t_final, 1),
                    'ideal_pasos': ideal.pasos,
                })
                # Diagnostico de las estrategias con maquina de estados
                # (polilla): cuanto tiempo paso en cada modo.
                for modo, n in getattr(estrategia, 'pasos_por_modo', {}).items():
                    fila[f'pasos_{modo}'] = n
                if hasattr(estrategia, 'detecciones'):
                    fila['detecciones'] = estrategia.detecciones
                filas.append(fila)
                print(f"{id_estrategia:24s} rep {rep}  exito={int(ep.exito)} "
                      f"(ideal {int(ideal.exito)})  t={ep.t_final:6.1f}s  "
                      f"pasos={ep.pasos:3d} ({fila['s_por_paso']} s/paso)  "
                      f"sin_llegar={ep.pasos_sin_llegar}  "
                      f"esperas={fila['esperas_agotadas']}  "
                      f"reset_ok={fila['reset_estable']}  "
                      f"RTF={fila['rtf']}  mem={ep.memoria_pico / 2**20:.1f}MB",
                      flush=True)
    finally:
        try:
            piloto.detener()
        except Exception:   # noqa: BLE001
            pass
        nodo.destroy_node()
        rclpy.shutdown()
        if filas:
            args.salida.parent.mkdir(parents=True, exist_ok=True)
            with open(args.salida, 'w', newline='') as f:
                # Union de columnas en orden de aparicion: estrategias
                # distintas traen diagnosticos distintos (p. ej. pasos_surge).
                columnas = list(dict.fromkeys(k for fila in filas for k in fila))
                w = csv.DictWriter(f, fieldnames=columnas, restval='')
                w.writeheader()
                w.writerows(filas)
            print(f'-> {args.salida} ({len(filas)} corridas)')


if __name__ == '__main__':
    main()
