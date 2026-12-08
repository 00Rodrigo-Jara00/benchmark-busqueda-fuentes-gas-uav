"""Viento del escenario: estado instantaneo, proceso estocastico e historial.

El viento entra en el benchmark de dos formas distintas que conviene no
confundir (ver ``mapa_1.yaml``): empuja fisicamente al UAV dentro de Gazebo, y
define el eje y la amplitud de la pluma en la Ecuacion 7. Este modulo cubre la
segunda: **genera** la serie temporal del viento y la **recuerda**, porque el
modelo de dispersion de los Mapas 2 y 3 no consulta el viento actual sino el de
hace ``r/u`` segundos (ver ``dispersion.py``, retardo advectivo).

Es funcion pura: no depende de ROS ni de Gazebo, y toda su aleatoriedad entra
por un ``numpy.random.Generator`` que el llamador obtiene del flujo ``'viento'``
de :mod:`tesis_sim.semillas`. Dos corridas con la misma semilla producen la
misma serie de viento, que es lo que exige la reproducibilidad del benchmark.

Modelo estocastico
------------------
Proceso de **Ornstein-Uhlenbeck** de reversion a la media, integrado con su
solucion exacta (no con Euler-Maruyama), de modo que la distribucion
estacionaria es correcta para cualquier ``dt``::

    X_{k+1} = m + (X_k - m) * exp(-dt/tau) + s * sqrt(1 - exp(-2*dt/tau)) * xi

La **direccion** usa esa forma tal cual: revierte a ``viento.direccion`` con
desviacion estandar estacionaria ``viento.sigma_direccion``. No tiene
restriccion de signo y con ``sigma_direccion <= 0.30 rad`` no llega a envolver.

La **magnitud** NO puede usarla: ``u`` aparece en el denominador de la
Ecuacion 7 y con ``u <= 0`` la concentracion diverge. Un OU aditivo es gaussiano
y por lo tanto asigna probabilidad no nula a ``u <= 0``; en el Mapa 3
(``u/sigma_u = 4``) eso ocurriria unas 100 veces a lo largo de las 1080 corridas
formales. En vez de recortar con un piso arbitrario, se aplica el OU a
``ln(u)``, que hace la positividad **estructural**. Los parametros del proceso
logaritmico se calibran para que la distribucion estacionaria de ``u`` tenga
exactamente la media ``viento.u`` y la desviacion ``viento.sigma_u`` declaradas
en el YAML::

    s = sqrt(ln(1 + (sigma_u/u)^2))        m = ln(u) - s^2/2

Magnitud y direccion se generan con ruidos **independientes**: no hay evidencia
en la propuesta que fije una correlacion entre rafaga y giro, y postular una
seria un parametro libre sin respaldo.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Optional

import numpy as np

from .config import Dominio, Viento

__all__ = [
    'VientoInstantaneo',
    'viento_nominal',
    'SerieViento',
    'horizonte_advectivo',
]


@dataclass(frozen=True)
class VientoInstantaneo:
    """Estado del viento en un instante: magnitud y direccion.

    El Mapa 1 usa viento uniforme, de modo que este estado es constante e igual
    al nominal del escenario. Los Mapas 2 y 3 lo hacen variar en el tiempo
    (rafagas / turbulencia); el modelo de dispersion no sabe *como* varia, solo
    recibe el valor instantaneo o el historial. Esa separacion mantiene el
    generador fuera de la funcion pura y permite testear ambos por separado.
    """

    u: float
    direccion: float

    def validar(self) -> None:
        if self.u <= 0:
            raise ValueError(
                'VientoInstantaneo.u debe ser > 0: aparece en el denominador '
                'de la Ecuacion 7 y con u=0 la concentracion diverge.')


def viento_nominal(viento: Viento) -> VientoInstantaneo:
    """Estado de viento constante del escenario (exacto para el Mapa 1)."""
    return VientoInstantaneo(u=viento.u, direccion=viento.direccion)


def horizonte_advectivo(dominio: Dominio, viento: Viento,
                        margen: float = 1.25) -> float:
    """Cuanta historia de viento hay que recordar, en segundos.

    El punto de medicion mas lejano que puede haber respecto de la fuente es la
    diagonal de Omega; la edad advectiva de la pluma alli es ``diagonal / u``.
    Recordar menos que eso obligaria a extrapolar y dejaria la cola de la pluma
    congelada en el valor mas viejo disponible. El ``margen`` cubre los tramos
    en que la magnitud instantanea cae por debajo de la nominal.
    """
    diagonal = math.hypot(dominio.Lx, dominio.Ly)
    return margen * diagonal / viento.u


class SerieViento:
    """Serie temporal del viento con historial consultable por edad.

    Mantiene un buffer circular de las ultimas ``horizonte`` segundos de viento
    muestreadas cada ``dt``. El buffer nace **ya lleno** con una realizacion
    estacionaria del proceso: si arrancara con el viento nominal constante, la
    pluma seria una recta perfecta durante los primeros ~20 s de cada corrida y
    el transitorio contaminaria las metricas de las corridas cortas.

    Args:
        viento: parametros del escenario (media, desviaciones, ``tau``).
        rng: generador del flujo ``'viento'`` de la corrida.
        dt: paso de muestreo de la serie, en segundos. El valor por defecto
            (0,1 s) da 20 muestras por ``tau`` en el caso mas exigente
            (Mapa 3, ``tau = 2 s``), suficiente para que la interpolacion lineal
            del historial no distorsione el proceso.
        horizonte: segundos de historia a recordar. Por defecto, el que exige el
            dominio via :func:`horizonte_advectivo`.
        dominio: solo se usa para calcular el horizonte por defecto.
    """

    def __init__(self,
                 viento: Viento,
                 rng: Optional['np.random.Generator'] = None,
                 *,
                 dt: float = 0.1,
                 horizonte: Optional[float] = None,
                 dominio: Optional[Dominio] = None):
        if dt <= 0:
            raise ValueError('SerieViento.dt debe ser > 0.')
        if horizonte is None:
            if dominio is None:
                raise ValueError(
                    'SerieViento necesita `horizonte` o `dominio` para saber '
                    'cuanta historia de viento recordar.')
            horizonte = horizonte_advectivo(dominio, viento)

        self.viento = viento
        self.dt = float(dt)
        self.horizonte = float(horizonte)
        self._rng = rng if rng is not None else np.random.default_rng(0)

        # Un proceso deterministico es el caso del Mapa 1: sin ruido no hace
        # falta ni buffer ni sorteos, pero la interfaz es la misma para que el
        # resto del codigo no tenga que ramificar por mapa.
        self.estacionario = (viento.sigma_u == 0.0
                             and viento.sigma_direccion == 0.0)

        # Calibracion del OU logaritmico de la magnitud (ver docstring del
        # modulo): media y desviacion de ln(u) que reproducen exactamente
        # E[u] = viento.u y std[u] = viento.sigma_u.
        cv = viento.sigma_u / viento.u
        self._s_ln = math.sqrt(math.log(1.0 + cv * cv))
        self._m_ln = math.log(viento.u) - 0.5 * self._s_ln ** 2

        tau = viento.tau_correlacion
        if self.estacionario:
            self._decaimiento = 0.0
            self._difusion = 0.0
        elif tau <= 0:
            # Sin tiempo de correlacion el OU degenera en ruido blanco y el
            # viento cambiaria por completo entre muestras consecutivas, lo que
            # ademas vuelve la serie dependiente de dt. Es un error de
            # configuracion, no un caso limite util.
            raise ValueError(
                'viento.tau_correlacion debe ser > 0 cuando hay turbulencia '
                f'(sigma_u={viento.sigma_u}, sigma_direccion='
                f'{viento.sigma_direccion}).')
        else:
            self._decaimiento = math.exp(-self.dt / tau)
            self._difusion = math.sqrt(1.0 - self._decaimiento ** 2)

        n = max(2, int(math.ceil(self.horizonte / self.dt)) + 1)
        self._n = n
        self._u = np.empty(n, dtype=float)
        self._dir = np.empty(n, dtype=float)
        self._pos = n - 1        # indice de la muestra mas reciente
        self.t = 0.0

        # Arranque en regimen: se sortea el estado inicial de la distribucion
        # estacionaria y se rellena el buffer hacia adelante. El ultimo valor
        # generado queda como "ahora"; los anteriores, como pasado.
        ln_u = self._m_ln
        direccion = viento.direccion
        if not self.estacionario:
            ln_u += self._s_ln * self._rng.standard_normal()
            direccion += viento.sigma_direccion * self._rng.standard_normal()
        for k in range(n):
            self._u[k] = math.exp(ln_u)
            self._dir[k] = direccion
            ln_u, direccion = self._paso(ln_u, direccion)

    # -- generacion ---------------------------------------------------------

    def _paso(self, ln_u: float, direccion: float):
        """Un paso exacto del OU sobre ``(ln u, direccion)``."""
        if self.estacionario:
            return ln_u, direccion
        ln_u = (self._m_ln + (ln_u - self._m_ln) * self._decaimiento
                + self._s_ln * self._difusion * self._rng.standard_normal())
        direccion = (self.viento.direccion
                     + (direccion - self.viento.direccion) * self._decaimiento
                     + self.viento.sigma_direccion * self._difusion
                     * self._rng.standard_normal())
        return ln_u, direccion

    def avanzar(self, pasos: int = 1) -> 'VientoInstantaneo':
        """Avanza la serie ``pasos * dt`` segundos y devuelve el estado nuevo."""
        for _ in range(max(0, pasos)):
            ln_u, direccion = self._paso(math.log(self._u[self._pos]),
                                         self._dir[self._pos])
            self._pos = (self._pos + 1) % self._n
            self._u[self._pos] = math.exp(ln_u)
            self._dir[self._pos] = direccion
            self.t += self.dt
        return self.actual()

    def avanzar_hasta(self, t: float) -> 'VientoInstantaneo':
        """Avanza hasta cubrir el instante ``t`` (redondeando hacia arriba)."""
        pasos = int(math.ceil((t - self.t) / self.dt - 1e-9))
        return self.avanzar(max(0, pasos))

    # -- consulta -----------------------------------------------------------

    @property
    def edad_maxima(self) -> float:
        """Edad de la muestra mas antigua del buffer, en segundos.

        Es >= ``horizonte``: el buffer se dimensiona redondeando hacia arriba,
        de modo que ``horizonte`` no cae en general sobre una muestra exacta.
        Consultar mas alla de esta edad satura en la muestra mas antigua.
        """
        return (self._n - 1) * self.dt

    def actual(self) -> VientoInstantaneo:
        """Viento en el instante presente (edad 0)."""
        return VientoInstantaneo(u=float(self._u[self._pos]),
                                 direccion=float(self._dir[self._pos]))

    def en_edad(self, edad):
        """Viento de hace ``edad`` segundos. Vectorizado sobre ``edad``.

        Devuelve ``(u, direccion)`` como arrays de la misma forma que ``edad``.
        Interpola linealmente entre muestras y **satura** en los extremos: una
        edad negativa se lee como el presente y una mayor que el horizonte, como
        la muestra mas antigua disponible. Saturar es preferible a extrapolar,
        que produciria magnitudes sin sentido fisico en la cola de la pluma.
        """
        edad = np.asarray(edad, dtype=float)
        # Posicion fraccionaria hacia atras desde la muestra mas reciente.
        atras = np.clip(edad / self.dt, 0.0, self._n - 1)
        k0 = np.floor(atras).astype(int)
        frac = atras - k0
        k1 = np.minimum(k0 + 1, self._n - 1)

        i0 = (self._pos - k0) % self._n
        i1 = (self._pos - k1) % self._n
        u = self._u[i0] * (1.0 - frac) + self._u[i1] * frac
        direccion = self._dir[i0] * (1.0 - frac) + self._dir[i1] * frac
        return u, direccion

    def muestras(self):
        """Historial completo ``(edades, u, direccion)``, de mas nuevo a mas viejo.

        Para diagnostico y figuras; no lo usa el modelo.
        """
        edades = np.arange(self._n) * self.dt
        u, direccion = self.en_edad(edades)
        return edades, u, direccion
