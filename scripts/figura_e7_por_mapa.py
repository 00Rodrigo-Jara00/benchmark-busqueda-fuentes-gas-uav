#!/usr/bin/env python3
"""Complemento descriptivo de la Figura 1 (4a): éxito acumulado con un panel por
mapa y nivel de ruido (decisión 6; agregado el 09/11, DESPUÉS de la corrida real).

    python3 scripts/figura_e7_por_mapa.py      # -> resultados/e7_figuras/e7_exito_acumulado_por_mapa.{pdf,png}

``resultados.json`` no guarda las curvas por mapa, así que se calculan desde la
tabla de E6 (solo lectura) con la misma función del análisis. Antes de dibujar se
comprueba contra la corrida real: el promedio de los mapas debe dar la curva del
conjunto en cada segundo, y el final de cada mapa su tasa por mapa. Si algo no
calza, se detiene. Nunca escribe dentro de la carpeta de la corrida real.
"""
import argparse
import importlib.util
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, 'src', 'tesis_sim'))
from tesis_sim import analisis_e7 as a  # noqa: E402
from tesis_sim import figuras_e7 as fg  # noqa: E402
from tesis_sim.config import cargar_entorno_comun, cargar_protocolo  # noqa: E402

REAL = os.path.join(RAIZ, 'resultados', 'e7_analisis_real')
TABLA_FORMAL = os.path.join(RAIZ, 'resultados', 'e6', 'formal', 'tabla.csv')


def _salida_permitida(salida: str, real: str) -> bool:
    spec = importlib.util.spec_from_file_location(
        'figuras_e7_script', os.path.join(RAIZ, 'scripts', 'figuras_e7.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m.salida_permitida(salida, real)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--tabla-formal', default=TABLA_FORMAL)
    ap.add_argument('--resultados', default=os.path.join(REAL, 'resultados.json'))
    ap.add_argument('--salida', default=os.path.join(RAIZ, 'resultados', 'e7_figuras'))
    args = ap.parse_args()
    salida = os.path.abspath(args.salida)
    if not _salida_permitida(salida, REAL):
        sys.exit('Se niega: no se escribe dentro de la carpeta de la corrida real.')

    entorno = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    filas = a.leer_tabla(args.tabla_formal)
    problemas = a.validar(filas, protocolo, entorno)
    if problemas:
        sys.exit('Problemas en la tabla de E6:\n  ' + '\n  '.join(problemas))
    niveles = a.armar_niveles(filas, protocolo, 'principal')
    with open(args.resultados) as f:
        r = json.load(f)

    c = fg.curvas_por_mapa(niveles, protocolo.t_max)
    problemas = fg.verificar_por_mapa(c, r)
    if problemas:
        sys.exit('No calza con la corrida real; no se dibuja:\n  ' + '\n  '.join(problemas))
    print('Verificación OK: promedio de mapas = curva del conjunto (todos los segundos, '
          'todos los niveles) y finales = tasas por mapa.')

    os.makedirs(salida, exist_ok=True)
    fig = fg.figura_exito_acumulado_por_mapa(c, r)
    nombre = 'e7_exito_acumulado_por_mapa'
    for ext in ('pdf', 'png'):
        fig.savefig(os.path.join(salida, f'{nombre}.{ext}'), dpi=200, bbox_inches='tight',
                    metadata={'CreationDate': None} if ext == 'pdf' else {'Software': None})
    print(os.path.join(salida, nombre + '.{pdf,png}'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
