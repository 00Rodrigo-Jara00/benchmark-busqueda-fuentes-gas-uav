#!/usr/bin/env python3
"""
Calibra gamma (estiramiento del kernel por el viento) del KLD.

Mismo METODO que Ercolani et al. (2022, §II-A.2): elegir el parametro que
minimiza el RMSE entre el mapa Kernel DM+V/W y la verdad de terreno. Ellos
buscaron sigma0 y gamma al azar (1000 iteraciones); aqui sigma0 ya esta fijo
(1 celda, decision del 2026-10-03), asi que basta recorrer gamma en una grilla.

Datos: corridas del LAWNMOWER (recorrido fijo, no depende de gamma) sobre el
piloto ideal, en instancias de la fase ``entrenamiento`` (disjuntas de
piloto/formal: la calibracion no ve ninguna instancia de evaluacion), ruido
nominal. Las lecturas son las del sensor (con ruido y truncamiento).

Verdad de terreno: concentracion LIMPIA en el centro de cada celda libre,
promediada en el tiempo de la corrida (el analogo de los sensores fijos de
Ercolani). RMSE normalizado por el maximo de esa verdad, sobre las celdas
libres (ec. 6 de Ercolani, sin las celdas dentro de obstaculos).

No mira exitos ni ninguna metrica del benchmark.

Uso:
    python3 scripts/calibrar_gamma_kld.py              # 5 instancias por mapa
    python3 scripts/calibrar_gamma_kld.py --salida resultados/calibracion_gamma_kld.csv
"""
from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import numpy as np

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.dqn_entorno import EntornoDQN
from tesis_sim.episodio import crear_estrategia
from tesis_sim.estrategia import VistaMapa, filtrar_observacion
from tesis_sim.kld import KernelDMVW, integrar_observacion
from tesis_sim.semillas import ClaveCorrida

RAIZ = Path(__file__).resolve().parent.parent


def recolectar(mapa: int, rep: int, comun, protocolo):
    """Una corrida del lawnmower: observaciones COMPLETAS y verdad de terreno."""
    env = EntornoDQN(mapa, comun=comun, protocolo=protocolo).env
    clave = ClaveCorrida('lawnmower', mapa, 0, rep, fase='entrenamiento')
    obs = env.reset(clave)
    vista = VistaMapa.de_entorno(env, con_sensor=False)
    lawn = crear_estrategia(protocolo.estrategia('lawnmower'))
    lawn.reiniciar(vista, env.semillas.rng('politica'))
    dom = env.dominio
    nx, ny = dom.n_celdas
    cx = np.array([[dom.centro_celda(i, j)[0] for j in range(ny)] for i in range(nx)])
    cy = np.array([[dom.centro_celda(i, j)[1] for j in range(ny)] for i in range(nx)])
    libre = ~np.asarray(env.ocupada, dtype=bool)

    def campo():
        return np.asarray(env.sensor.concentracion_en(
            cx, cy, viento=env.serie_viento), dtype=float)

    observaciones = [obs]
    suma, t_prev, c_prev = np.zeros((nx, ny)), obs.t, campo()
    while True:
        r = env.step(lawn.decidir(filtrar_observacion(obs, False)))
        obs = r.observacion
        observaciones.append(obs)
        c = campo()
        suma += 0.5 * (c + c_prev) * (obs.t - t_prev)   # trapecio en el tiempo
        t_prev, c_prev = obs.t, c
        if r.terminado or r.truncado:
            break
    verdad = suma / max(obs.t - observaciones[0].t, 1e-9)
    return observaciones, verdad, cx, cy, libre, dom.delta


def rmse_normalizado(observaciones, verdad, cx, cy, libre, delta, gamma, p):
    k = KernelDMVW(cx, cy, sigma0=p['sigma0_celdas'] * delta,
                   rco=p['rco_celdas'] * delta, gamma=gamma,
                   sigma_omega2=p['sigma_omega2'])
    previa = None
    for o in observaciones:
        previa = integrar_observacion(k, o, previa)
    error = (k.media() - verdad)[libre]
    return float(np.sqrt(np.mean(error ** 2)) / verdad[libre].max())


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--reps', type=int, default=5)
    ap.add_argument('--gammas', type=float, nargs=3, default=(0.0, 2.0, 0.05),
                    metavar=('DESDE', 'HASTA', 'PASO'))
    ap.add_argument('--salida', type=Path,
                    default=RAIZ / 'resultados' / 'calibracion_gamma_kld.csv')
    args = ap.parse_args()
    comun = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    p = protocolo.estrategia('kld_clustering').params
    desde, hasta, paso = args.gammas
    gammas = np.round(np.arange(desde, hasta + paso / 2, paso), 6)

    filas = []
    t0 = time.perf_counter()
    for mapa in (1, 2, 3):
        for rep in range(args.reps):
            datos = recolectar(mapa, rep, comun, protocolo)
            for g in gammas:
                filas.append({'mapa': mapa, 'rep': rep, 'gamma': float(g),
                              'rmse_norm': rmse_normalizado(*datos, float(g), p)})
            print(f'mapa {mapa} rep {rep}: {len(datos[0])} observaciones '
                  f'({time.perf_counter() - t0:.0f} s)', flush=True)

    args.salida.parent.mkdir(parents=True, exist_ok=True)
    with open(args.salida, 'w', newline='') as f:
        w = csv.DictWriter(f, fieldnames=list(filas[0]))
        w.writeheader()
        w.writerows(filas)

    print('\ngamma   ' + '   '.join(f'mapa {m}' for m in (1, 2, 3)) + '   global')
    medias = {}
    for g in gammas:
        por_mapa = [np.mean([r['rmse_norm'] for r in filas
                             if r['mapa'] == m and r['gamma'] == g])
                    for m in (1, 2, 3)]
        medias[float(g)] = float(np.mean(por_mapa))
        print(f'{g:5.2f}   ' + '   '.join(f'{v:.4f}' for v in por_mapa)
              + f'   {medias[float(g)]:.4f}')
    mejor = min(medias, key=medias.get)
    print(f'\ngamma que minimiza el RMSE medio (los 3 mapas): {mejor:.2f} '
          f'(RMSE {medias[mejor]:.4f}; con gamma = 0: {medias[0.0]:.4f})')
    for m in (1, 2, 3):
        pm = {float(g): np.mean([r['rmse_norm'] for r in filas
                                 if r['mapa'] == m and r['gamma'] == g])
              for g in gammas}
        print(f'  mapa {m}: minimo en gamma = {min(pm, key=pm.get):.2f}')
    print(f'CSV: {args.salida}')


if __name__ == '__main__':
    main()
