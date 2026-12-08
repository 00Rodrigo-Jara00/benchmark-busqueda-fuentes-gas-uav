"""Downwash: atenuacion de la lectura por la estela de los rotores del UAV.

Por que existe (decision del 2026-09-05, presentada en la defensa de E2)
-----------------------------------------------------------------------
La propuesta cita a Letheren et al. para decir que la estela de los rotores
—el *downwash*— es una de las causas principales de la brecha sim-to-real en
la localizacion de fuentes con UAVs, y afirma que eso "refuerza la necesidad de
un entorno de simulacion que modele explicitamente este efecto como variable de
control". Este modulo es ese modelado. Sin el, la palabra aparecia siete veces
en la mitad diagnostica del documento y desaparecia de objetivos, metricas y
etapas.

El modelo
---------
Es FENOMENOLOGICO, en el mismo registro que ``sombra.py``: un factor
multiplicativo sobre la concentracion, no una simulacion del flujo::

    z_t = f_dw * C(p_t) + eps_t

    f_dw = 1 - alfa * g(lambda)
    g(lambda) = lambda^2 / (1 + lambda^2)
    lambda = w_h / U_rel

donde

* ``w_h`` es la velocidad inducida por los rotores en vuelo estacionario, de la
  teoria de cantidad de movimiento: ``w_h = sqrt(m g / (2 rho A))``, con ``A``
  el area barrida total. Para el X3 (1,52 kg, 4 rotores de 0,1 m) da ~7,0 m/s;
* ``U_rel`` es el modulo de la velocidad HORIZONTAL del aire respecto del UAV,
  ``|v_viento - v_uav|``;
* ``alfa`` es la atenuacion maxima, la que se alcanza cuando no hay flujo
  cruzado que desvie la estela (``U_rel -> 0``, ``g -> 1``).

Lectura fisica de ``lambda``: compara cuanto empuja la estela hacia abajo con
cuanto la arrastra el aire de costado. Con ``lambda`` grande (poco flujo
cruzado) la estela cae sobre el sensor y lo "lava"; con ``lambda`` chico el
flujo cruzado se la lleva y el sensor ve aire limpio. ``g`` va de 0 a 1 de
forma suave y vale 1/2 justo cuando ``U_rel = w_h``.

OJO: Tres propiedades que hay que tener presentes al leer los resultados
---------------------------------------------------------------------
1. **Es un ruido CORRELACIONADO y acoplado a la trayectoria.** A diferencia de
   ``eps_t`` (blanco), ``f_dw`` depende de como vuela el UAV respecto del
   viento, o sea de las decisiones del ALGORITMO. Eso es lo que permite MEDIR
   —en vez de citar— si la severidad de la brecha depende de la familia.
2. **Es MAXIMO en el Mapa 1 y minimo en el Mapa 3**: con viento suave el flujo
   cruzado es poco y la estela cae de lleno. Puede invertir el orden de
   dificultad de los mapas en el sub-experimento. Anticiparlo en E7.
3. **``alfa`` NO esta calibrado.** No existe un dato publicado con el que
   calibrarlo sobre concentracion (el de Ercolani et al. es una metrica de
   mapeo, que la propia tesis declara incomparable). Se fija un valor declarado
   y el efecto se reporta como ANALISIS DE SENSIBILIDAD, no como modelo
   validado.

No hay componente vertical: el benchmark vuela a altitud constante (las 8
acciones son horizontales), asi que cualquier modelo basado en la velocidad
vertical seria
inaplicable.
"""
from __future__ import annotations

import math
from typing import Tuple

import numpy as np

__all__ = [
    'G_GRAVEDAD',
    'velocidad_inducida',
    'factor_downwash',
]

#: Aceleracion de la gravedad, m/s^2.
G_GRAVEDAD = 9.81


def velocidad_inducida(masa: float, radio_rotor: float, n_rotores: int,
                       densidad_aire: float) -> float:
    """``w_h = sqrt(m g / (2 rho A))``, teoria de cantidad de movimiento.

    Es la velocidad con que los rotores empujan el aire hacia abajo en vuelo
    estacionario. ``A`` es el area barrida TOTAL de los ``n_rotores``.
    """
    if min(masa, radio_rotor, densidad_aire) <= 0 or n_rotores <= 0:
        raise ValueError('masa, radio, densidad y n_rotores deben ser > 0.')
    area = n_rotores * math.pi * radio_rotor ** 2
    return math.sqrt(masa * G_GRAVEDAD / (2.0 * densidad_aire * area))


def factor_downwash(viento_xy: Tuple[float, float],
                    velocidad_uav_xy: Tuple[float, float], *,
                    alfa: float, w_h: float):
    """``f_dw`` en ``[1 - alfa, 1]``. Multiplica la concentracion limpia.

    Se evalua como ``g = w_h^2 / (w_h^2 + U_rel^2)``, que es algebraicamente
    ``lambda^2 / (1 + lambda^2)`` pero no divide por ``U_rel``: vuelo
    estacionario sin viento (``U_rel = 0``) es un caso legitimo, no un error.
    """
    if not 0.0 <= alfa <= 1.0:
        raise ValueError(f'alfa debe estar en [0, 1], no {alfa}.')
    ux = viento_xy[0] - velocidad_uav_xy[0]
    uy = viento_xy[1] - velocidad_uav_xy[1]
    u_rel2 = np.square(ux) + np.square(uy)
    w2 = w_h * w_h
    g = w2 / (w2 + u_rel2)
    return 1.0 - alfa * g
