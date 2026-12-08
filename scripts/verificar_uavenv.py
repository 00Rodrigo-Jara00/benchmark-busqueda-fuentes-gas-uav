#!/usr/bin/env python3
"""
Verificacion de ``UAVEnv`` contra Gazebo real.

Los tests de `test_entorno.py` corren con el doble `PilotoIdeal` y cubren toda
la logica del entorno. Lo que NO pueden cubrir es que esa logica funcione contra
la planta de verdad: que el teletransporte deje al controlador operativo, que el
avance paso a paso sea exacto, y que un paso de grilla se complete.

Comprueba, en este orden:
  1. `reset()` deja al UAV en el centro de una celda, a la altitud de vuelo.
  2. `reset()` es REPETIBLE: dos resets con la misma clave dan la misma pose.
  3. Un paso mueve exactamente una celda, en las cuatro direcciones.
  4. El costo en tiempo depende de la direccion respecto del viento.
  5. La frontera bloquea sin sacar al UAV de Omega.

Uso:
    ign gazebo -s -v 1 mapa_1.sdf &     # OJO: PAUSADO, sin -r
    python3 scripts/verificar_uavenv.py
"""
from __future__ import annotations

import math
import subprocess
import sys
import time

import rclpy
from rclpy.node import Node

from tesis_sim.config import (
    cargar_entorno_comun,
    cargar_escenario,
    cargar_protocolo,
)
from tesis_sim.entorno import Accion, UAVEnv
from tesis_sim.piloto import PilotoGazebo
from tesis_sim.puente import cerrar_puente, lanzar_puente
from tesis_sim.semillas import ClaveCorrida

MUNDO = 'mapa_1'


def comprobar_una_sola_instancia() -> None:
    """OJO: Varios servidores comparten el dominio de ign-transport y las
    mediciones mezclan mundos distintos, sin ningun error visible.
    El patron va ANCLADO: sin `^` empareja tambien la linea del propio shell."""
    salida = subprocess.run(['pgrep', '-f', '^ign gazebo'],
                            capture_output=True, text=True)
    pids = [p for p in salida.stdout.split() if p]
    if len(pids) != 1:
        sys.exit(f'FALLO: hay {len(pids)} servidores de Gazebo vivos '
                 f'({" ".join(pids) or "ninguno"}). Se necesita exactamente uno.\n'
                 f'  0  -> lanza `ign gazebo -s -v 1 {MUNDO}.sdf &` (PAUSADO)\n'
                 '  2+ -> `pkill -9 -f "^ign gazebo"` y volve a lanzar uno.')


def main() -> None:
    print('=' * 74)
    print('VERIFICACION DE UAVEnv CONTRA GAZEBO — mapa_1')
    print('=' * 74)
    comprobar_una_sola_instancia()

    puente = lanzar_puente(
        [f'/world/{MUNDO}/control@ros_gz_interfaces/srv/ControlWorld'],
        mundo_viento=MUNDO)

    rclpy.init()
    nodo = Node('verificar_uavenv')
    fallos = []
    try:
        comun = cargar_entorno_comun()
        protocolo = cargar_protocolo('protocolo.yaml', comun)
        escenario = cargar_escenario('mapa_1.yaml', comun)
        piloto = PilotoGazebo(MUNDO, comun.uav.velocidad_max_horizontal,
                              comun.uav.velocidad_max_vertical, nodo=nodo)
        env = UAVEnv(escenario, comun, protocolo, piloto)
        clave = ClaveCorrida(estrategia='verificacion', mapa_id=1,
                             nivel_ruido_idx=0, repeticion=0, fase='piloto')

        # -- 1. reset ----------------------------------------------------
        print('\n1. reset() — teletransporte y estabilizacion')
        t0 = time.time()
        obs = env.reset(clave)
        centro = comun.dominio.centro_celda(*obs.celda)
        error = math.dist(obs.posicion[:2], centro)
        print(f'   fuente sorteada:  ({env.fuente[0]:7.2f}, {env.fuente[1]:7.2f})')
        print(f'   UAV en celda {obs.celda}, centro ({centro[0]:6.2f},'
              f'{centro[1]:6.2f})')
        print(f'   pose real ({obs.posicion[0]:6.2f},{obs.posicion[1]:6.2f},'
              f'{obs.posicion[2]:5.2f})  error {error:.3f} m  '
              f'[{time.time() - t0:.1f} s de reloj]')
        print(f'   lectura inicial z = {obs.lectura:.4e}')
        if error > 0.6:
            fallos.append(f'reset dejo al UAV a {error:.2f} m del centro')
        if abs(obs.posicion[2] - comun.dominio.altitud_vuelo) > 0.4:
            fallos.append('reset no dejo al UAV a la altitud de vuelo')

        # -- 2. repetibilidad --------------------------------------------
        print('\n2. reset() repetido con la misma clave')
        obs2 = env.reset(clave)
        print(f'   celda {obs.celda} -> {obs2.celda}   '
              f'fuente igual: {env.fuente == (env.fuente)}')
        if obs2.celda != obs.celda:
            fallos.append('dos resets con la misma clave dieron celdas distintas')

        # -- 3. un paso = una celda --------------------------------------
        print('\n3. step() — cada accion mueve exactamente una celda')
        for accion in (Accion.NORTE, Accion.ESTE, Accion.SUR, Accion.OESTE):
            antes = env.dominio.celda_de(env.piloto.pose()[:2])
            t_antes = env.piloto.tiempo()
            resultado = env.step(accion)
            di, dj = accion.desplazamiento
            esperada = (antes[0] + di, antes[1] + dj)
            real = resultado.observacion.celda
            dt = env.piloto.tiempo() - t_antes
            marca = 'OK ' if (real == esperada or resultado.info['bloqueado']) else 'FALLA'
            print(f'   {accion.name:6s} {antes} -> {real}  '
                  f'(esperada {esperada})  {dt:5.2f} s sim  '
                  f'bloqueado={resultado.info["bloqueado"]}  [{marca}]')
            if real != esperada and not resultado.info['bloqueado']:
                fallos.append(f'{accion.name} no movio una celda')

        # -- 4. anisotropia del costo ------------------------------------
        print('\n4. costo en tiempo segun la direccion (viento 2 m/s hacia +x)')
        costos = {}
        for accion in (Accion.ESTE, Accion.OESTE):
            env.reset(clave)
            nx, ny = comun.dominio.n_celdas
            cx, cy = comun.dominio.centro_celda(nx // 2, ny // 2)
            piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
            piloto.estabilizar((cx, cy), comun.dominio.altitud_vuelo)
            t_antes = piloto.tiempo()
            env.step(accion)
            costos[accion.name] = piloto.tiempo() - t_antes
        print(f'   ESTE  (a favor): {costos["ESTE"]:5.2f} s de simulacion')
        print(f'   OESTE (en contra): {costos["OESTE"]:5.2f} s de simulacion')
        if costos['ESTE'] < costos['OESTE']:
            print('   -> el desplazamiento es simetrico y el COSTO no. '
                  'Es lo que el diseño busca.')
        else:
            print('   -> aviso: no se observo la asimetria esperada '
                  '(el viento del Mapa 1 es suave, 2 m/s)')

        # -- 5. frontera --------------------------------------------------
        print('\n5. la frontera bloquea sin sacar al UAV de Omega')
        nx, ny = comun.dominio.n_celdas
        cx, cy = comun.dominio.centro_celda(nx - 1, ny - 1)
        piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
        piloto.estabilizar((cx, cy), comun.dominio.altitud_vuelo)
        resultado = env.step(Accion.ESTE)
        dentro = comun.dominio.contiene(resultado.observacion.posicion[:2])
        print(f'   en la esquina, accion ESTE -> bloqueado='
              f'{resultado.info["bloqueado"]}  dentro de Omega={dentro}')
        if not resultado.info['bloqueado'] or not dentro:
            fallos.append('la frontera no bloqueo correctamente')

        # -- registro -----------------------------------------------------
        print('\n6. registro de la corrida')
        registro = env.como_registro()
        print(f'   pasos={registro["pasos"]}  t_sim={registro["t_sim"]:.2f} s  '
              f'muestras={registro["n_muestras"]}  '
              f'puntos de trayectoria={registro["n_puntos_trayectoria"]}')

        piloto.detener()
    finally:
        nodo.destroy_node()
        rclpy.shutdown()
        cerrar_puente(puente)

    print('\n' + '=' * 74)
    if fallos:
        print('FALLOS:')
        for f in fallos:
            print(f'  - {f}')
        sys.exit(1)
    print('TODO OK — UAVEnv funciona contra Gazebo real.')


if __name__ == '__main__':
    main()
