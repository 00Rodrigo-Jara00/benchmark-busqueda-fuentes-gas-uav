#!/usr/bin/env python3
"""Analisis de E7 segun el plan registrado (docs/plan_analisis_e7.md).

POR DEFECTO CORRE SOBRE DATOS SINTETICOS (ensayo en seco, decision 12e):

    python3 scripts/analisis_e7.py                       # -> resultados/e7_ensayo_seco/

Los datos REALES se analizan UNA sola vez (decision 12f), y solo con:

    python3 scripts/analisis_e7.py --fuente real --confirmo-corrida-unica

Esa corrida exige el arbol git limpio, se niega si la carpeta de salida ya
existe y guarda el commit, las versiones y las semillas junto a los resultados.
"""

import argparse
import datetime
import json
import os
import platform
import subprocess
import sys

import numpy as np
import scipy

from tesis_sim import analisis_e7 as a
from tesis_sim import datos_sinteticos as ds
from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.tamano_modelo import tamanos_modelo

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
TABLA_FORMAL = os.path.join(RAIZ, 'resultados/e6/formal/tabla.csv')
TABLA_SIN_CORTE = os.path.join(RAIZ, 'resultados/e7_sin_corte/formal/tabla.csv')
SERIES_FORMAL = os.path.join(RAIZ, 'resultados/e6/formal/series')
SALIDA_REAL = os.path.join(RAIZ, 'resultados/e7_analisis_real')
SALIDA_ENSAYO = os.path.join(RAIZ, 'resultados/e7_ensayo_seco')
#: Potencia registrada ANTES de la corrida real (decision 13d): de aqui sale la
#: DMD de cada par (decision 10b). No se recalcula con los resultados.
POTENCIA = os.path.join(RAIZ, 'resultados/e7_potencia/metadatos.json')

SEMILLA_BOOTSTRAP = 20261106   # plan, decision 11c

#: Verdad plantada del ensayo en seco (decision 12e). Las estrategias no
#: listadas valen 0,3. Lo que el analisis debe recuperar:
#:   - lawnmower 20 pts sobre trayectoria_predefinida (distintos);
#:   - dqn y kld_clustering con la MISMA tasa en x1 (equivalentes o no
#:     concluyente, nunca distintos salvo falso positivo);
#:   - el dqn cae 25 pts con ruido; kld y polilla no caen;
#:   - el downwash no tiene efecto NETO, pero cambia el exito en ambos
#:     sentidos (con 0,2: ~9 de 90 gemelas discordantes), como en la real,
#:     donde las trayectorias si cambian.
VERDAD_ENSAYO = ds.Verdad(
    exito={('lawnmower', 0): 0.55, ('trayectoria_predefinida', 0): 0.35,
           ('random_walk', 0): 0.05,
           ('dqn', 0): 0.50, ('dqn', 1): 0.25, ('dqn', 2): 0.25,
           ('kld_clustering', 0): 0.50, ('kld_clustering', 1): 0.50,
           ('kld_clustering', 2): 0.50,
           ('polilla', 0): 0.20, ('polilla', 1): 0.20, ('polilla', 2): 0.20},
    efecto_downwash={}, rho=0.5,
    downwash_simetrico={'polilla': 0.2, 'dqn': 0.2, 'kld_clustering': 0.2})


def git(*args):
    return subprocess.run(['git', '-C', RAIZ, *args], capture_output=True,
                          text=True, check=True).stdout.strip()


def main():
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument('--fuente', choices=('sintetica', 'real'), default='sintetica')
    ap.add_argument('--confirmo-corrida-unica', action='store_true',
                    help='obligatorio con --fuente real')
    ap.add_argument('--salida', default=None)
    ap.add_argument('--n-boot', type=int, default=10_000)
    ap.add_argument('--semilla-sintetica', type=int, default=1)
    # Rutas de los datos reales. Existen para que los tests apunten a archivos
    # inexistentes: asi, aunque el seguro fallara, un test NUNCA puede leer los
    # datos reales (ya ocurrio: una mutacion que apago el seguro
    # corrio el analisis real dentro de un test).
    ap.add_argument('--tabla-formal', default=TABLA_FORMAL)
    ap.add_argument('--tabla-sin-corte', default=TABLA_SIN_CORTE)
    ap.add_argument('--series', default=SERIES_FORMAL)
    ap.add_argument('--potencia', default=POTENCIA)
    args = ap.parse_args()

    entorno = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    meta = {'fuente': args.fuente, 'fecha': datetime.datetime.now().isoformat(timespec='seconds'),
            'commit': git('rev-parse', 'HEAD'), 'python': platform.python_version(),
            'numpy': np.__version__, 'scipy': scipy.__version__,
            'semilla_bootstrap': SEMILLA_BOOTSTRAP, 'n_boot': args.n_boot,
            'plan': 'docs/plan_analisis_e7.md'}

    if args.fuente == 'real':
        if not args.confirmo_corrida_unica:
            sys.exit('Los datos reales se analizan UNA sola vez (plan, decision 12f). '
                     'Repetir con --confirmo-corrida-unica.')
        if git('status', '--porcelain', '--untracked-files=no'):
            sys.exit('El arbol git tiene cambios sin commitear: la corrida real '
                     'debe quedar atada a un commit.')
        salida = args.salida or SALIDA_REAL
        if os.path.exists(salida):
            sys.exit(f'{salida} ya existe: la corrida real no se repite en silencio.')
        if args.n_boot != 10_000:
            sys.exit('La corrida real usa los 10 000 remuestreos del plan.')
        formal = a.leer_tabla(args.tabla_formal)
        sin_corte = a.leer_tabla(args.tabla_sin_corte)
    else:
        salida = args.salida or SALIDA_ENSAYO
        meta['semilla_sintetica'] = args.semilla_sintetica
        formal = ds.generar(protocolo, entorno, VERDAD_ENSAYO, args.semilla_sintetica)
        sin_corte = ds.generar(protocolo, entorno, VERDAD_ENSAYO, args.semilla_sintetica,
                               sin_corte=True)

    problemas = (a.validar(formal, protocolo, entorno)
                 + a.validar(sin_corte, protocolo, entorno, sin_corte=True))
    if problemas:
        print('PROBLEMAS EN LOS DATOS (decision 11e: se informan, no se excluye nada):')
        for p in problemas:
            print('  -', p)
        sys.exit('Analisis detenido: revisar antes de seguir.')

    with open(args.potencia) as f:
        dmd_tabla = json.load(f)['dmd_tango']
    meta['potencia'] = os.path.relpath(args.potencia, RAIZ)
    resultados = a.analisis_completo(formal, protocolo, sin_corte, n_boot=args.n_boot,
                                     semilla_boot=SEMILLA_BOOTSTRAP, dmd_tabla=dmd_tabla)
    # Enmienda 2 (06/11): no depende de los datos de E6; se calcula siempre.
    resultados['tamano_modelo'] = tamanos_modelo(protocolo, entorno, RAIZ)
    if args.fuente == 'real':
        niveles = a.armar_niveles(formal, protocolo, 'principal')
        sensor = [e.id for e in protocolo.estrategias if e.usa_sensor]
        resultados['trayectorias_identicas'] = a.trayectorias_identicas(
            args.series, niveles[0], sensor)

    os.makedirs(salida, exist_ok=True)
    with open(os.path.join(salida, 'resultados.json'), 'w') as f:
        json.dump(a.a_json(resultados), f, indent=1, ensure_ascii=False)
    with open(os.path.join(salida, 'metadatos.json'), 'w') as f:
        json.dump(meta, f, indent=1, ensure_ascii=False)
    with open(os.path.join(salida, 'informe.md'), 'w') as f:
        f.write(a.informe_markdown(resultados, meta))
    if args.fuente == 'sintetica':
        with open(os.path.join(salida, 'verdad_plantada.json'), 'w') as f:
            json.dump(a.a_json({'exito': {f'{e}|{k}': p for (e, k), p in VERDAD_ENSAYO.exito.items()},
                                'efecto_downwash': VERDAD_ENSAYO.efecto_downwash,
                                'downwash_simetrico': VERDAD_ENSAYO.downwash_simetrico,
                                'rho': VERDAD_ENSAYO.rho}), f, indent=1)
    print(f'Listo: {salida}/informe.md')


if __name__ == '__main__':
    main()
