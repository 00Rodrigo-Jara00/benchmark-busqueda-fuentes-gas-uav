#!/usr/bin/env python3
"""
Entrena el DQN de Byun y Nam (2022) sobre EntornoDQN, sin Gazebo.

Un modelo por mapa. Hiperparametros: bloque ``parametros`` de ``dqn`` en
``protocolo.yaml`` (Tabla 1 + decisiones del 2026-10-03). Reanudable: si en la
carpeta de salida hay un ``control.pt``, sigue desde ahi y el resultado es el
mismo que si no se hubiera detenido (test_dqn_red.py).

El YAML trae la VERSION 3 (recompensa sin bonus de pluma,
potencial k = 2, Double DQN). ``--variante v2`` reproduce la
v2 y ``--variante byun_nam`` la v1 (ec. 3 y DQN clasico).

Uso:
    python3 scripts/entrenar_dqn.py --mapa 1                    # 20 000 episodios
    python3 scripts/entrenar_dqn.py --mapa 1 --episodios 200 \\
        --salida /tmp/humo_m1                                   # humo
    python3 scripts/entrenar_dqn.py --mapa 1 --variante v2         # la v2
    python3 scripts/entrenar_dqn.py --mapa 1 --variante byun_nam   # la v1

Escribe en la carpeta de salida (por defecto <directorio_modelos>/mapa_N/ del
YAML, resultados/dqn_v3; con --variante v2, resultados/dqn_v2/mapa_N/; con
--variante byun_nam, resultados/dqn/mapa_N/):
    hiperparametros.json  lo que se uso, mas el codigo (git) y el dispositivo
    episodios.csv         una fila por episodio (retorno, llego, epsilon, ...)
    control.pt            punto de control completo (pesos, Adam, buffer)
    modelo_final.pt       pesos + C_pico + ocupacion: lo que carga EstrategiaDQN
"""
from __future__ import annotations

import argparse
import csv
import json
import subprocess
import time
from dataclasses import asdict
from pathlib import Path

import torch

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.dqn_entorno import EntornoDQN
from tesis_sim.dqn_red import (VARIANTE_BYUN_NAM, VARIANTE_V2, Entrenador,
                               HiperparametrosDQN)

RAIZ = Path(__file__).resolve().parent.parent


def _git() -> str:
    try:
        return subprocess.run(['git', '-C', str(RAIZ), 'describe', '--always',
                               '--dirty'], capture_output=True, text=True,
                              check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return 'desconocido'


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--mapa', type=int, required=True, choices=(1, 2, 3))
    ap.add_argument('--episodios', type=int, default=None,
                    help='hasta que episodio entrenar (por defecto, el del YAML)')
    ap.add_argument('--salida', type=Path, default=None)
    ap.add_argument('--cada', type=int, default=250,
                    help='episodios entre puntos de control')
    ap.add_argument('--dispositivo', default='cuda')
    ap.add_argument('--variante', choices=('protocolo', 'v2', 'byun_nam'),
                    default='protocolo',
                    help='protocolo = el YAML (v3); v2 = la segunda version; '
                         'byun_nam = la v1')
    args = ap.parse_args()

    comun = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    if args.variante == 'byun_nam':
        hp = HiperparametrosDQN.desde_protocolo(protocolo, **VARIANTE_BYUN_NAM)
        defecto = RAIZ / 'resultados' / 'dqn'
    elif args.variante == 'v2':
        hp = HiperparametrosDQN.desde_protocolo(protocolo, **VARIANTE_V2)
        defecto = RAIZ / 'resultados' / 'dqn_v2'
    else:
        hp = HiperparametrosDQN.desde_protocolo(protocolo)
        defecto = RAIZ / protocolo.estrategia('dqn').params['directorio_modelos']
    salida = args.salida or defecto / f'mapa_{args.mapa}'
    salida.mkdir(parents=True, exist_ok=True)
    hasta = args.episodios if args.episodios is not None else hp.episodios

    env = EntornoDQN(args.mapa, comun=comun, protocolo=protocolo,
                     recompensa=hp.recompensa)
    ent = Entrenador(env, hp, protocolo.semilla_maestra, args.dispositivo)
    control = salida / 'control.pt'
    ruta_csv = salida / 'episodios.csv'
    if control.exists():
        ent.cargar(str(control))
        print(f'reanudando desde el episodio {ent.episodio}')
        # Descartar filas posteriores al punto de control (si se corto entre
        # dos puntos, esos episodios se vuelven a jugar, identicos).
        if ruta_csv.exists():
            with open(ruta_csv, newline='') as f:
                filas = [r for r in csv.DictReader(f)
                         if int(r['episodio']) < ent.episodio]
            with open(ruta_csv, 'w', newline='') as f:
                if filas:
                    w = csv.DictWriter(f, fieldnames=list(filas[0]))
                    w.writeheader()
                    w.writerows(filas)
    elif ruta_csv.exists():
        ruta_csv.unlink()

    (salida / 'hiperparametros.json').write_text(json.dumps({
        'hp': asdict(hp), 'variante': args.variante, 'mapa': args.mapa,
        'hasta_episodio': hasta,
        'git': _git(), 'dispositivo': args.dispositivo,
        'gpu': (torch.cuda.get_device_name(0)
                if args.dispositivo.startswith('cuda') else None),
        'torch': torch.__version__,
        'semilla_maestra': protocolo.semilla_maestra,
    }, indent=2))

    f_csv = open(ruta_csv, 'a', newline='')
    escritor = None
    t0, pasos0 = time.perf_counter(), ent.pasos_totales
    ventana = []

    def al_terminar(fila):
        nonlocal escritor
        if escritor is None:
            escritor = csv.DictWriter(f_csv, fieldnames=list(fila))
            if f_csv.tell() == 0:
                escritor.writeheader()
        escritor.writerow(fila)
        ventana.append(fila)
        ep = fila['episodio'] + 1
        if ep % 50 == 0 or ep == hasta:
            dt = time.perf_counter() - t0
            exito = sum(r['llego'] for r in ventana) / len(ventana)
            ret = sum(r['retorno'] for r in ventana) / len(ventana)
            print(f'ep {ep:6d}  eps {fila["epsilon"]:.3f}  exito {exito:5.1%}  '
                  f'retorno {ret:8.1f}  perdida {fila["perdida_media"]:.4f}  '
                  f'{(ent.pasos_totales - pasos0) / dt:6.0f} pasos/s  '
                  f'{dt / 60:6.1f} min', flush=True)
            ventana.clear()
        if ep % args.cada == 0:
            f_csv.flush()
            ent.guardar(str(control))

    try:
        ent.entrenar(hasta, al_terminar)
    finally:
        f_csv.close()
    ent.guardar(str(control))
    ent.guardar_modelo(str(salida / 'modelo_final.pt'))
    dt = time.perf_counter() - t0
    print(f'listo: {ent.episodio} episodios, {ent.pasos_totales} pasos, '
          f'{dt / 60:.1f} min ({(ent.pasos_totales - pasos0) / dt:.0f} pasos/s)')


if __name__ == '__main__':
    main()
