"""Modelo de dispersion del contaminante: campo de concentracion C(x, y, z).

Subcomponente 2 de 3 del Modulo 1 (propuesta, seccion 4.5). Es **funcion pura**
y no depende de ROS ni de Gazebo: se valida numericamente en aislamiento y
recien despues se envuelve en el nodo que publica el campo.

Ecuacion 7 de la propuesta (pluma gaussiana con viento uniforme)::

    C(x, y, z) = Q / (2*pi*u*sigma_y*sigma_z)
                 * exp(-y^2 / (2*sigma_y^2))
                 * exp(-z^2 / (2*sigma_z^2))

con ``sigma_y(x) = a_y * x^b_y`` y ``sigma_z(x) = a_z * x^b_z``, donde ``x`` es
la distancia **aguas abajo** de la fuente e ``y``, ``z`` son las separaciones
lateral y vertical respecto del eje de la pluma.

Dos precisiones respecto de como esta escrita la Ecuacion 7 en el texto, ambas
necesarias para que el modelo sea evaluable en este benchmark:

1. **La fuente esta elevada.** El termino vertical se evalua con la separacion
   ``z - H`` respecto del eje de la pluma, no con la cota absoluta ``z``. Con
   ``H = 0`` las dos formas coinciden, asi que esto generaliza la Ecuacion 7 en
   vez de contradecirla.
2. **Reflexion en el suelo.** El suelo es una frontera impermeable: el
   contaminante que difunde hacia abajo no desaparece. La forma estandar del
   modelo lo representa con una fuente imagen en ``-H``, lo que agrega el
   termino ``exp(-(z + H)^2 / (2*sigma_z^2))``. Es opcional y se controla desde
   la configuracion (``dispersion.reflexion_suelo``) porque cambia de forma no
   despreciable la magnitud leida en el plano de vuelo.

Extension a los Mapas 2 y 3
--------------------------------------
La Ecuacion 7 vale para viento **uniforme y estacionario**, es decir, solo para
el Mapa 1. Los otros dos escenarios agregan dos efectos que ella no captura:

3. **Retardo advectivo.** Con viento no estacionario, lo que el UAV mide a
   distancia ``r`` de la fuente no fue emitido bajo el viento actual sino bajo
   el de hace ``r/u`` segundos. Cada punto se evalua entonces con el viento de
   esa **edad advectiva**, tomado del historial (:class:`viento.SerieViento`).
   La alternativa barata --girar la pluma entera con el viento instantaneo-- se
   descarto con evidencia: el tiempo de correlacion del viento es 0,20-0,33
   veces el de transito del dominio, de modo que el viento actual y el que
   emitio la pluma a 30 m estan practicamente decorrelacionados (corr = 0,22 en
   el Mapa 2 y 0,08 en el Mapa 3); ademas una pluma rigida implicaria
   velocidades laterales de 4,5 m/s a 30 m en el Mapa 3, comparables al propio
   viento. El resultado es una pluma **curvada**, que es lo que la propuesta
   pide cuando habla de un viento que distorsiona su forma.

   La edad se calcula con la distancia **radial** a la fuente y la magnitud
   **nominal** del escenario. Ambas son elecciones de contabilidad cinematica y
   evitan la circularidad de que la edad dependa de una direccion que a su vez
   depende de la edad. Cerca del eje de la pluma --el unico lugar donde ``C`` no
   es despreciable-- la distancia radial y la distancia aguas abajo coinciden.

4. **Sombra quimica.** Los obstaculos deprimen la concentracion en su estela.
   Vive en :mod:`tesis_sim.sombra` y entra aqui como factor multiplicativo.

Con viento constante ambas extensiones son inertes y el modelo se reduce
**exactamente** a la Ecuacion 7 original, de modo que el
Mapa 1 no cambia.

Convencion de coordenadas: **todas las posiciones son coordenadas de Gazebo**
(mundo centrado en el origen), coherente con ``config.py``. La rotacion al
marco de la pluma se hace internamente a partir de la direccion del viento.
"""

from __future__ import annotations

import math
from typing import Optional, Sequence, Tuple, Union

import numpy as np

from .config import Dispersion, Dominio, Escenario, Obstaculo
from .sombra import atenuacion_estela
from .viento import SerieViento, VientoInstantaneo, viento_nominal

__all__ = [
    'VientoInstantaneo',
    'viento_nominal',
    'concentracion',
    'campo_en_plano',
    'concentracion_referencia',
]

#: Viento aceptado por el modelo: un estado congelado (Mapa 1) o una serie con
#: historial, que activa el retardo advectivo (Mapas 2 y 3).
EstadoViento = Union[VientoInstantaneo, SerieViento]


def _viento_por_punto(viento: EstadoViento, dx, dy):
    """``(u, direccion)`` en cada punto, aplicando el retardo advectivo.

    Con un :class:`VientoInstantaneo` devuelve escalares y el resto del calculo
    queda identico al original. Con una :class:`SerieViento` devuelve
    arrays: cada punto lee el viento de su propia edad advectiva.
    """
    if isinstance(viento, VientoInstantaneo):
        viento.validar()
        return viento.u, viento.direccion

    edad = np.hypot(dx, dy) / viento.viento.u
    u, direccion = viento.en_edad(edad)
    if np.any(u <= 0.0):
        raise ValueError(
            'la serie de viento contiene u <= 0: aparece en el denominador de '
            'la Ecuacion 7 y con u=0 la concentracion diverge.')
    return u, direccion


def concentracion(x, y, z,
                  *,
                  fuente: Sequence[float],
                  altura_fuente: float,
                  dispersion: Dispersion,
                  viento: EstadoViento,
                  obstaculos: Optional[Sequence[Obstaculo]] = None,
                  reflexion_suelo: Optional[bool] = None):
    """Evalua ``C`` en uno o varios puntos. Vectorizada sobre ``x``, ``y``, ``z``.

    Args:
        x, y, z: coordenadas de Gazebo del punto de medicion. Escalares o
            arrays de numpy con formas difundibles entre si.
        fuente: posicion ``(x_s, y_s)`` de la fuente en coordenadas de Gazebo.
        altura_fuente: ``H``, altura de emision en metros.
        dispersion: parametros del modelo, leidos de la configuracion.
        viento: estado congelado del viento, o una :class:`viento.SerieViento`
            con historial, que activa el retardo advectivo.
        obstaculos: obstaculos del escenario. Si se pasan y
            ``dispersion.sombra_activa`` esta encendida, se aplica la sombra
            quimica. Con ``None`` se obtiene el campo en espacio libre, que es
            lo que corresponde al Mapa 1 y lo que usan las verificaciones
            analiticas (conservacion de masa, simetria lateral).
        reflexion_suelo: sobrescribe ``dispersion.reflexion_suelo``. Existe solo
            para que el script de calibracion pueda contrastar ambas variantes;
            en produccion se deja en ``None`` y manda la configuracion.

    Returns:
        Concentracion en mol/m^3, del mismo tipo que la entrada. Vale
        exactamente 0 aguas arriba de la fuente y por debajo de ``c_minima``.
    """
    if reflexion_suelo is None:
        reflexion_suelo = dispersion.reflexion_suelo

    x = np.asarray(x, dtype=float)
    y = np.asarray(y, dtype=float)
    z = np.asarray(z, dtype=float)

    # Traslacion a la fuente y rotacion al marco de la pluma: el eje +xd apunta
    # a favor del viento. Es la generalizacion que hace utilizable la Ecuacion 7
    # cuando la direccion del viento no coincide con el eje +x de Gazebo.
    dx = x - fuente[0]
    dy = y - fuente[1]
    u_local, direccion = _viento_por_punto(viento, dx, dy)
    cos_d = np.cos(direccion)
    sin_d = np.sin(direccion)
    xd = dx * cos_d + dy * sin_d          # distancia aguas abajo
    yd = -dx * sin_d + dy * cos_d         # separacion lateral

    # Aguas arriba (y en la fuente misma) el modelo no esta definido: sigma(x)
    # se anula y la expresion diverge. Fisicamente, una pluma advectiva no
    # transporta masa contra el viento. Se evalua sobre un xd saneado y se
    # enmascara despues, para no producir avisos de division por cero.
    corriente_abajo = xd > 0.0
    xd_seguro = np.where(corriente_abajo, xd, 1.0)

    a_y, b_y = dispersion.sigma_y
    a_z, b_z = dispersion.sigma_z
    sigma_y = a_y * xd_seguro ** b_y
    sigma_z = a_z * xd_seguro ** b_z

    amplitud = dispersion.Q / (2.0 * math.pi * u_local * sigma_y * sigma_z)
    lateral = np.exp(-(yd ** 2) / (2.0 * sigma_y ** 2))

    dz_directo = z - altura_fuente
    vertical = np.exp(-(dz_directo ** 2) / (2.0 * sigma_z ** 2))
    if reflexion_suelo:
        dz_imagen = z + altura_fuente
        vertical = vertical + np.exp(-(dz_imagen ** 2) / (2.0 * sigma_z ** 2))

    c = amplitud * lateral * vertical
    c = np.where(corriente_abajo, c, 0.0)

    if obstaculos and dispersion.sombra_activa:
        c = c * atenuacion_estela(
            x, y,
            fuente=fuente,
            obstaculos=obstaculos,
            direccion=direccion,
            atenuacion=dispersion.sombra_atenuacion,
            longitud_estela=dispersion.sombra_longitud_estela,
            # z y la expansion vertical hacen que un obstaculo SOBREVOLABLE
            # ensombrezca solo donde su estela ya subio hasta el punto de
            # medicion. Para los obstaculos mas altos que el punto la condicion
            # se cumple siempre y el resultado es identico al modelo 2D previo
            #.
            z=z,
            expansion_vertical=dispersion.sombra_expansion_vertical)

    # El recorte por c_minima se aplica al final, despues de la sombra: es el
    # umbral bajo el cual el modelo declara que no hay senal, y tiene que
    # evaluarse sobre la concentracion que el sensor realmente veria.
    c = np.where(c < dispersion.c_minima, 0.0, c)
    return c if c.ndim else float(c)


def campo_en_plano(dominio: Dominio,
                   *,
                   fuente: Sequence[float],
                   altura_fuente: float,
                   dispersion: Dispersion,
                   viento: EstadoViento,
                   obstaculos: Optional[Sequence[Obstaculo]] = None,
                   z: Optional[float] = None,
                   reflexion_suelo: Optional[bool] = None,
                   en_centros_de_celda: bool = True
                   ) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Evalua ``C`` sobre el plano de vuelo, en la grilla del benchmark.

    Devuelve ``(X, Y, C)`` con forma ``(nx, ny)``, indexado ``[i, j]`` igual que
    ``occupancy_grid``, para que ambos sean superponibles sin transponer.

    Se evalua en los **centros** de celda por defecto: es donde el UAV muestrea
    bajo la discretizacion de acciones {N, S, E, O}, y hace el campo directamente
    comparable con la occupancy grid de la metrica de cobertura (Ec. 8).
    """
    nx, ny = dominio.n_celdas
    x0, y0 = dominio.origen_gazebo
    delta = dominio.delta

    if en_centros_de_celda:
        ejes_x = x0 + (np.arange(nx) + 0.5) * delta
        ejes_y = y0 + (np.arange(ny) + 0.5) * delta
    else:
        ejes_x = np.linspace(x0, x0 + dominio.Lx, nx)
        ejes_y = np.linspace(y0, y0 + dominio.Ly, ny)

    X, Y = np.meshgrid(ejes_x, ejes_y, indexing='ij')
    altura = dominio.altitud_vuelo if z is None else z
    C = concentracion(X, Y, altura,
                      fuente=fuente,
                      altura_fuente=altura_fuente,
                      dispersion=dispersion,
                      viento=viento,
                      obstaculos=obstaculos,
                      reflexion_suelo=reflexion_suelo)
    return X, Y, C


def concentracion_referencia(escenario: Escenario,
                             dominio: Dominio,
                             *,
                             fuente: Sequence[float],
                             viento: Optional[VientoInstantaneo] = None,
                             reflexion_suelo: Optional[bool] = None) -> float:
    """``c_referencia`` del sensor: ``C`` en el eje, aguas abajo, al vuelo.

    Es el valor contra el que se define ``sigma_n`` cuando el ruido esta en
    modo relativo (ver ``mapa_1.yaml``): se evalua a
    ``sensor.punto_referencia_downwind`` metros de la fuente, sobre el eje de la
    pluma y **a la altitud de vuelo**, porque es la unica cota donde el sensor
    quimico existe. Definirlo a ras de suelo daria una escala de ruido que el
    UAV nunca observa.

    Se evalua siempre en **espacio libre y con el viento nominal**, sin sombra
    ni retardo: es una escala de referencia del escenario, no una medicion. Si
    dependiera de la sombra, el nivel de ruido de una corrida cambiaria segun si
    el punto de referencia cae o no detras de un obstaculo, y las corridas de un
    mismo mapa dejarian de ser comparables entre si.
    """
    viento = viento or viento_nominal(escenario.viento)
    d = escenario.sensor.punto_referencia_downwind
    x_ref = fuente[0] + d * math.cos(viento.direccion)
    y_ref = fuente[1] + d * math.sin(viento.direccion)
    return float(concentracion(x_ref, y_ref, dominio.altitud_vuelo,
                               fuente=fuente,
                               altura_fuente=escenario.fuente.altura,
                               dispersion=escenario.dispersion,
                               viento=viento,
                               reflexion_suelo=reflexion_suelo))
