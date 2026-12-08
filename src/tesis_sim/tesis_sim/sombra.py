"""Sombra quimica: atenuacion de la pluma en la estela de los obstaculos.

La Ecuacion 7 no conoce la geometria de ``O``: describe una pluma en espacio
libre. La propuesta (seccion 5.1) exige que en los Mapas 2 y 3 los obstaculos
generen **zonas de sombra quimica donde la concentracion detectada no refleja
directamente la direccion hacia la fuente**. Este modulo agrega ese efecto como
un factor multiplicativo sobre ``C``.

Que se modela y que no
----------------------
Esto es un modelo **fenomenologico**, no una solucion de la ecuacion de
adveccion-difusion con condiciones de borde sobre los obstaculos. Resolver el
campo real exigiria un CFD por escenario, incompatible con las 1260 corridas
del protocolo. Lo que se afirma es mas modesto y verificable: tras un obstaculo
queda una region de concentracion deprimida, alineada con el viento, que se
recupera aguas abajo.

Geometria: estela, no linea de vista
------------------------------------
La sombra se traza **hacia barlovento desde el punto de medicion**, no sobre el
segmento fuente->punto. El transporte del contaminante es advectivo: lo que un
obstaculo bloquea es el flujo que viene con el viento, de modo que la region
deprimida es su estela y esta alineada con el viento, no con la direccion a la
fuente. Sobre el eje de la pluma ambas construcciones coinciden (la fuente esta
aguas arriba); fuera de eje difieren, y es justamente fuera de eje donde la
sombra tiene que enganar al seguimiento de gradiente.

Como la direccion instantanea del viento es la **retardada** que usa
``dispersion.py``, la estela gira junto con la pluma: son el mismo viento.

Recuperacion de la estela
-------------------------
La atenuacion no es indefinida. Una estela real se cierra por mezcla turbulenta
tras unos pocos anchos del obstaculo; sin recuperacion, la sombra se extenderia
hasta el borde de Omega y podria partir en dos la region detectable. Se modela
con recuperacion **lineal** desde ``atenuacion`` justo detras del obstaculo
hasta 1 a la distancia ``longitud_estela * ancho_transversal``::

    A(d) = a0 + (1 - a0) * d / L_w        para 0 <= d <= L_w
    A(d) = 1                              para d > L_w

El ancho transversal se mide **respecto del viento**, no del eje x: una caja
alargada arroja una estela ancha o angosta segun como la enfrente el viento.

El borde **lateral** de la estela si queda discontinuo, y se deja asi a
proposito: es exactamente el salto de lectura que hace que la concentracion no
apunte a la fuente. El ruido del sensor (8 % en el Mapa 2, 20 % en el Mapa 3) lo
suaviza en lo que el UAV realmente observa.

Extension vertical de la estela
------------------------------------------
En su primera version, este modelo era **puramente 2D**: ignoraba la altura del
obstaculo. Podia hacerlo porque `config.py` exigia que todo obstaculo fuera mas
alto que la altitud de vuelo, de modo que todos alcanzaban al UAV por igual.

Al admitirse obstaculos **sobrevolables** (mas bajos que la altitud de vuelo),
esa simplificacion pasa a ser un error: una caja de 2 m ensombreceria a un UAV
que vuela a 10 m tanto como una de 12 m, lo cual es absurdo.

Se modela la estela como una cuna que **crece hacia arriba** a medida que se
aleja del obstaculo, por mezcla turbulenta::

    z_estela(d) = altura_obstaculo + expansion_vertical * d

y la sombra alcanza al punto de medicion solo si ``z <= z_estela(d)``::

     z ▲
       │                                              ┄┄┄ techo de la estela
    10 ┤ - - - - - - - - - - - - - - ┄┄┄┄┄┄┄┄┄●- - -   plano de vuelo
       │                       ┄┄┄┄┄┄        ╱
       │                ┄┄┄┄┄┄┄             ╱  a partir de aqui la estela
     4 ┤███████┄┄┄┄┄┄┄┄                        alcanza al UAV
       │███████
       └───────┴──────────────────────────────────────►  d (aguas abajo)
        obstaculo bajo (4 m)

OJO: **Propiedad clave**: para un obstaculo con ``altura >= altitud_vuelo`` la
condicion se cumple ya en ``d = 0`` y para siempre, de modo que el modelo
degenera EXACTAMENTE en el 2D anterior. Los Mapas 2 y 3 ya calibrados
no cambian ni un bit. Esta fijado por test.

Consecuencia fisica del modelo: un obstaculo bajo solo ensombrece **lejos**, y
para cuando la estela sube hasta el plano de vuelo ya se recupero lateralmente
casi del todo. Es decir, el modelo predice que su efecto sobre la lectura del
UAV es pequeño. Eso es un resultado, no una limitacion: si se quisiera un efecto
grande habria que ponerlo a mano, y seria inventarlo.
"""

from __future__ import annotations

import functools
from typing import NamedTuple, Sequence, Tuple

import numpy as np

from .config import Obstaculo

__all__ = [
    'atenuacion_estela',
    'ancho_transversal',
]

#: Umbral bajo el cual una componente de la direccion se considera paralela al
#: obstaculo, para no dividir por cero en el metodo de slabs.
_EPS = 1e-12


def ancho_transversal(obstaculo: Obstaculo, direccion):
    """Ancho de la huella del obstaculo proyectado perpendicular al viento.

    Es la escala que fija el largo de la estela. Para un cilindro es el diametro
    y no depende del viento; para una caja, la suma de las proyecciones de sus
    dos lados sobre la normal al viento.
    """
    if obstaculo.tipo == 'cilindro':
        return np.full(np.shape(direccion), 2.0 * obstaculo.radio, dtype=float)
    dx, dy = obstaculo.dim
    return dx * np.abs(np.sin(direccion)) + dy * np.abs(np.cos(direccion))


class _Tabla(NamedTuple):
    """Parametros de los obstaculos de UN tipo, apilados en arreglos ``(N,)``."""

    cx: np.ndarray
    cy: np.ndarray
    #: Cajas: semilados ``dim/2``. Cilindros: ``radio**2`` (en ``hx``) y el
    #: diametro (en ``hy``), para no mezclar significados en otro campo.
    hx: np.ndarray
    hy: np.ndarray
    #: Cajas: lados ``dim`` (los usa el ancho transversal). Cilindros: vacio.
    dx: np.ndarray
    dy: np.ndarray
    altura: np.ndarray


@functools.lru_cache(maxsize=64)
def _tablas(obstaculos: Tuple[Obstaculo, ...]) -> Tuple[_Tabla, _Tabla]:
    """Apila los obstaculos en arreglos, una tabla por tipo. Se cachea.

    OJO: Cada valor se calcula con la MISMA operacion escalar de Python que usaba
    la version obstaculo-por-obstaculo (``dim[0] / 2.0``, ``radio ** 2``,
    ``2.0 * radio``): asi el resultado vectorizado es identico bit a bit, y lo
    fija ``test_vectorizada_identica_a_la_referencia``.
    """
    def tabla(filas):
        columnas = list(zip(*filas)) if filas else [()] * 7
        return _Tabla(*(np.array(c, dtype=float) for c in columnas))

    cajas = [(o.centro[0], o.centro[1], o.dim[0] / 2.0, o.dim[1] / 2.0,
              o.dim[0], o.dim[1], o.altura)
             for o in obstaculos if o.tipo == 'caja']
    cilindros = [(o.centro[0], o.centro[1], o.radio ** 2, 2.0 * o.radio,
                  0.0, 0.0, o.altura)
                 for o in obstaculos if o.tipo != 'caja']
    return tabla(cajas), tabla(cilindros)


def _columna(valores: np.ndarray, ndim: int) -> np.ndarray:
    """``(N,)`` -> ``(N, 1, ..., 1)`` para difundir contra los puntos."""
    return valores.reshape(valores.shape + (1,) * ndim)


def _distancia_cajas(t: _Tabla, px, py, vx, vy):
    """Distancia desde ``p`` hasta la cara de sotavento de CADA caja.

    Marcha desde ``p`` en la direccion ``v`` (que apunta a barlovento) y devuelve
    ``(golpea, distancia)`` con forma ``(N,) + forma de p``. ``distancia`` vale
    0 si ``p`` esta dentro del obstaculo o justo en su borde de sotavento.
    Interseccion analitica (metodo de slabs): evita el error de discretizacion
    y el parametro libre de un marchado por pasos.
    """
    nd = np.ndim(px)
    entra = np.full((len(t.cx),) + np.shape(px), -np.inf, dtype=float)
    sale = np.full(entra.shape, np.inf, dtype=float)
    for p_i, v_i, c_i, h_i in ((px, vx, t.cx, t.hx), (py, vy, t.cy, t.hy)):
        c_i, h_i = _columna(c_i, nd), _columna(h_i, nd)
        paralelo = np.abs(v_i) < _EPS
        # Con el rayo paralelo a este par de caras, o el punto esta dentro
        # de la banda (y este eje no restringe nada) o no hay interseccion.
        v_seguro = np.where(paralelo, 1.0, v_i)
        t1 = (c_i - h_i - p_i) / v_seguro
        t2 = (c_i + h_i - p_i) / v_seguro
        lo = np.where(paralelo, -np.inf, np.minimum(t1, t2))
        hi = np.where(paralelo, np.inf, np.maximum(t1, t2))
        fuera_de_banda = paralelo & (np.abs(p_i - c_i) > h_i)
        lo = np.where(fuera_de_banda, np.inf, lo)
        hi = np.where(fuera_de_banda, -np.inf, hi)
        entra = np.maximum(entra, lo)
        sale = np.minimum(sale, hi)
    return _cerrar(entra, sale)


def _distancia_cilindros(t: _Tabla, px, py, vx, vy):
    """Lo mismo que :func:`_distancia_cajas`, para cilindros."""
    nd = np.ndim(px)
    dx = px - _columna(t.cx, nd)
    dy = py - _columna(t.cy, nd)
    # |p + t*v - c|^2 = R^2 con |v| = 1.
    b = dx * vx + dy * vy
    c = dx * dx + dy * dy - _columna(t.hx, nd)
    disc = b * b - c
    hay_raices = disc >= 0.0
    raiz = np.sqrt(np.where(hay_raices, disc, 0.0))
    entra = np.where(hay_raices, -b - raiz, np.inf)
    sale = np.where(hay_raices, -b + raiz, -np.inf)
    return _cerrar(entra, sale)


def _cerrar(entra, sale):
    golpea = (entra <= sale) & (sale >= 0.0)
    # entra < 0 significa que el punto ya esta dentro del obstaculo: la
    # distancia a su cara de sotavento es 0, la sombra maxima.
    return golpea, np.maximum(entra, 0.0)


def atenuacion_estela(x, y,
                      *,
                      fuente: Sequence[float],
                      obstaculos: Sequence[Obstaculo],
                      direccion,
                      atenuacion: float,
                      longitud_estela: float,
                      z=None,
                      expansion_vertical: float = 0.0):
    """Factor multiplicativo sobre ``C`` por sombra quimica, en ``[atenuacion, 1]``.

    Args:
        x, y: coordenadas de Gazebo de los puntos de medicion.
        fuente: posicion ``(x_s, y_s)`` de la fuente.
        obstaculos: lista de obstaculos del escenario.
        direccion: direccion del viento en cada punto, en radianes. Es la
            direccion **retardada** que usa el modelo de dispersion, para que la
            estela y la pluma compartan el mismo viento.
        atenuacion: factor ``a0`` justo detras del obstaculo.
        longitud_estela: largo de la estela en anchos transversales.
        z: altura de los puntos de medicion. Si es ``None`` la estela se
            considera de altura infinita y el modelo degenera en el 2D
            previo. Se acepta ``None`` para que las llamadas que solo
            miran el plano horizontal no tengan que inventar una altura.
        expansion_vertical: cuanto sube el techo de la estela por metro
            recorrido aguas abajo. Con 0 la estela no crece y un obstaculo bajo
            no ensombrece nunca por encima de su propia altura.

    Returns:
        Array de factores con la forma difundida de ``x``, ``y`` y ``direccion``.
        Cuando varios obstaculos ensombrecen el mismo punto manda el mas
        oscuro (minimo), no el producto: encadenar factores dejaria la lectura
        arbitrariamente cerca de cero al aumentar la densidad de obstaculos, y
        ``atenuacion`` dejaria de significar lo que dice el YAML.
    """
    x, y, direccion = np.broadcast_arrays(np.asarray(x, dtype=float),
                                          np.asarray(y, dtype=float),
                                          np.asarray(direccion, dtype=float))
    factor = np.ones(x.shape, dtype=float)
    if not obstaculos or atenuacion >= 1.0:
        return factor

    cos_d = np.cos(direccion)
    sin_d = np.sin(direccion)
    # Rayo hacia barlovento (contra el viento), unitario.
    vx, vy = -cos_d, -sin_d

    # Solo cuenta lo que se interponga entre la fuente y el punto: mas alla del
    # plano transversal de la fuente ya no hay pluma que bloquear.
    dx_f = x - fuente[0]
    dy_f = y - fuente[1]
    downwind = dx_f * cos_d + dy_f * sin_d

    z_arr = None if z is None else np.asarray(z, dtype=float)

    # Todos los obstaculos de un tipo se evaluan a la vez, en arreglos
    # ``(N,) + forma``. Es 10x mas rapido que recorrerlos uno por uno (la
    # sombra se comia el 90 % del paso del entorno de entrenamiento del
    # DQN) y da el MISMO resultado bit a bit: cada elemento pasa por las mismas
    # operaciones, y combinar con el minimo no depende del orden.
    nd = x.ndim
    cajas, cilindros = _tablas(tuple(obstaculos))
    for tabla, distancias in ((cajas, _distancia_cajas),
                              (cilindros, _distancia_cilindros)):
        if len(tabla.cx) == 0:
            continue
        golpea, distancia = distancias(tabla, x, y, vx, vy)
        golpea &= distancia <= downwind
        if z_arr is not None:
            # La estela crece hacia arriba con la distancia. Solo ensombrece a
            # los puntos que quedan por debajo de su techo. Para un obstaculo
            # mas alto que el punto de medicion esto es True desde d=0, y el
            # modelo degenera en el 2D anterior.
            techo = _columna(tabla.altura, nd) + expansion_vertical * distancia
            golpea &= z_arr <= techo
        if tabla is cajas:
            ancho = (_columna(tabla.dx, nd) * np.abs(np.sin(direccion))
                     + _columna(tabla.dy, nd) * np.abs(np.cos(direccion)))
        else:
            ancho = _columna(tabla.hy, nd)       # el diametro
        largo = longitud_estela * ancho
        recuperacion = np.clip(distancia / np.maximum(largo, _EPS), 0.0, 1.0)
        propio = atenuacion + (1.0 - atenuacion) * recuperacion
        factor = np.minimum(factor,
                            np.where(golpea, propio, np.inf).min(axis=0))

    return factor
