#!/usr/bin/env python3
"""Figuras de E7 desde un resultados.json ya generado (no repite el análisis).

    python3 scripts/figuras_e7.py                       # corrida real -> resultados/e7_figuras/
    python3 scripts/figuras_e7.py --entrada resultados/e7_ensayo_seco/resultados.json \
        --salida /tmp/figs                              # ensayo en seco

Nunca escribe dentro de la carpeta de la corrida real (resultado único versionado).
"""
import argparse
import json
import os
import sys

RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(RAIZ, 'src', 'tesis_sim'))
from tesis_sim import figuras_e7 as fg  # noqa: E402

REAL = os.path.join(RAIZ, 'resultados', 'e7_analisis_real')


def salida_permitida(salida: str, real: str = REAL) -> bool:
    """False si ``salida`` cae dentro de la carpeta de la corrida real."""
    salida, real = os.path.abspath(salida), os.path.abspath(real)
    return os.path.commonpath([salida, real]) != real


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument('--entrada', default=os.path.join(REAL, 'resultados.json'))
    ap.add_argument('--salida', default=os.path.join(RAIZ, 'resultados', 'e7_figuras'))
    a = ap.parse_args()
    salida = os.path.abspath(a.salida)
    if not salida_permitida(salida, REAL):
        sys.exit('Se niega: no se escribe dentro de la carpeta de la corrida real.')
    with open(a.entrada) as f:
        r = json.load(f)
    os.makedirs(salida, exist_ok=True)
    figuras = {'e7_exito_acumulado': fg.figura_exito_acumulado(r)}
    for k in r['exito']:
        figuras[f'e7_bosque_nivel{k}'] = fg.figura_bosque(r, k)
    for nombre, fig in figuras.items():
        for ext in ('pdf', 'png'):
            fig.savefig(os.path.join(salida, f'{nombre}.{ext}'), dpi=200, bbox_inches='tight',
                        metadata={'CreationDate': None} if ext == 'pdf' else {'Software': None})
        print(os.path.join(salida, nombre + '.{pdf,png}'))
    return 0


if __name__ == '__main__':
    sys.exit(main())
