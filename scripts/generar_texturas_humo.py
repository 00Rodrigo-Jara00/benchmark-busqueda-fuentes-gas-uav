#!/usr/bin/env python3
"""
Genera las texturas del humo de la fuente contaminante (solo visualizacion).

Las usa :mod:`tesis_sim.visualizacion` para dibujar la fuente en la GUI de
Gazebo. Son deterministas (semilla fija), asi que regenerarlas da los mismos
PNG; se comitean junto con este script.

    python3 scripts/generar_texturas_humo.py

Escribe en ``src/tesis_worlds/models/fuente_contaminante/materials/textures/``:

* ``humo.png``: una bocanada (alfa con caida gaussiana radial + textura suave).
  Es la imagen de cada particula.
* ``humo_colores.png``: rampa de color a lo largo de la vida de la particula,
  de gris muy oscuro (recien emitida) a gris medio. Oscura a proposito: el
  suelo de los mapas es gris claro y un humo claro no se distingue.
"""
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from scipy.ndimage import gaussian_filter  # noqa: E402

REPO = Path(__file__).resolve().parent.parent
DESTINO = (REPO / 'src' / 'tesis_worlds' / 'models' / 'fuente_contaminante'
           / 'materials' / 'textures')
SEMILLA = 20261017
LADO = 128


def bocanada(rng: np.random.Generator) -> np.ndarray:
    y, x = np.mgrid[-1:1:LADO * 1j, -1:1:LADO * 1j]
    r = np.hypot(x, y)
    textura = np.zeros((LADO, LADO))
    for k in (4, 8, 16):
        textura += np.kron(rng.random((k, k)), np.ones((LADO // k, LADO // k))) / 3
    textura = gaussian_filter(textura, 4)
    alfa = np.clip(np.exp(-(r / 0.55) ** 2) * (0.6 + 0.6 * textura), 0, 1) * (r < 1)
    return np.dstack([np.ones((LADO, LADO))] * 3 + [alfa])


def rampa() -> np.ndarray:
    c = np.linspace(0, 1, 64)
    gris = 0.12 + 0.33 * c
    img = np.ones((4, 64, 4))
    img[..., 0] = img[..., 1] = img[..., 2] = gris
    return img


def main() -> None:
    DESTINO.mkdir(parents=True, exist_ok=True)
    plt.imsave(DESTINO / 'humo.png', bocanada(np.random.default_rng(SEMILLA)))
    plt.imsave(DESTINO / 'humo_colores.png', rampa())
    print(f'texturas en {DESTINO}')


if __name__ == '__main__':
    main()
