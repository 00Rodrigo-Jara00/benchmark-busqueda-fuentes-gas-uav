"""Sensor quimico virtual: ``z_t = f_dw * C(p_t) + eps_t``.

``f_dw`` es el factor de downwash; vale 1
salvo en las corridas que lo activan, de modo que por defecto el sensor es el
``z_t = C(p_t) + eps_t`` de la propuesta.

Subcomponente 3 de 3 del Modulo 1 (propuesta, seccion 4.5). Con este modulo el
Modulo 1 queda conceptualmente completo: hay un UAV, hay un campo de
concentracion y hay una forma de medirlo.

Es **funcion pura** y no depende de ROS ni de Gazebo, igual que
``dispersion.py``. El nodo ROS 2 que publique ``z_t`` a la tasa ``f_s`` sera un
envoltorio delgado sobre esta clase.

Que hace y que NO hace
----------------------
Hace: evaluar el campo en la posicion del UAV, agregar ruido gaussiano de la
escala declarada en el escenario, y opcionalmente truncar en cero.

**No** hace tres cosas, y las tres son deliberadas:

1. **No avanza el viento.** Recibe el estado del viento en cada medicion, igual
   que ``concentracion()``. El viento es estado del *escenario*, no del sensor,
   y tiene dos consumidores: este modulo y el empuje fisico sobre el X3 dentro
   de Gazebo (``viento.aplicar_a_uav``). Si el sensor avanzara su propia serie,
   los dos consumidores verian realizaciones distintas y el escenario dejaria
   de ser reproducible. Quien posee la ``SerieViento`` y la avanza una vez por
   paso de simulacion es el ejecutor del Modulo 3.
2. **No lleva el reloj.** ``f_s`` se expone como ``periodo_muestreo`` para que
   el llamador programe el muestreo, pero un temporizador implica un
   planificador, y eso pertenece al nodo ROS 2, no a una funcion pura.
3. **No decide la posicion del UAV.** Recibe ``p_t``.

El ruido
--------
``eps_t ~ N(0, sigma^2)`` con ``sigma`` **constante en todo el dominio**, no
proporcional a la concentracion local. En modo relativo::

    sigma = multiplicador * sensor.sigma_n * c_referencia

donde ``c_referencia`` es la concentracion en el eje de la pluma a
``punto_referencia_downwind`` metros de la fuente y a la altitud de vuelo (ver
``dispersion.concentracion_referencia``). Definir el ruido relativo a una escala
del escenario, y no en unidades absolutas, es lo que hace comparable la metrica
de robustez entre mapas: ``Q`` y ``u`` cambian de un mapa a otro, y un
``sigma_n`` absoluto significaria relaciones senal/ruido distintas por escenario.

El ``multiplicador`` implementa los niveles de ruido del protocolo
(``[1.0, 2.5, 5.0]``), que sostienen la metrica de robustez.

Truncamiento en cero
--------------------
``sensor.satura_en_cero`` recorta las lecturas negativas, porque un sensor
quimico real no reporta concentracion negativa. Eso introduce un sesgo
**sistematico** que quedo cuantificado y que este modulo expone
en forma cerrada (:func:`media_truncada`, :func:`sesgo_truncamiento`,
:func:`atenuacion_gradiente`) en vez de esconderlo:

* donde ``C = 0`` la lectura media no es 0 sino ``sigma/sqrt(2*pi) = 0,399
  sigma``, que es el **13,3 % del umbral de deteccion** ``3*sigma`` en los tres
  mapas;
* el sesgo se vuelve despreciable para ``C > 2*sigma`` (< 0,4 % de ``C``);
* **no** altera la cola superior, de modo que el umbral de deteccion y todo el
  analisis de fraccion detectable siguen valiendo;
* el gradiente aparente queda multiplicado por ``Phi(C/sigma)``, que vale entre
  0,5 y 1: comprime la magnitud pero **nunca invierte el signo**.

La consecuencia practica para el Modulo 2: un algoritmo que modele la
verosimilitud como ``z ~ N(C, sigma^2)`` esta mal especificado bajo
truncamiento. El modelo correcto es una **normal censurada por abajo en 0**, y
esa es la que deberia usar la familia bayesiana (KLD).
"""

from __future__ import annotations

import math
from typing import Optional, Sequence

import numpy as np

from .config import Dominio, Downwash, Escenario, Obstaculo
from .dispersion import EstadoViento, concentracion, concentracion_referencia
from .downwash import factor_downwash
from .viento import SerieViento, VientoInstantaneo, viento_nominal

__all__ = [
    'SensorQuimico',
    'phi',
    'Phi',
    'media_truncada',
    'sesgo_truncamiento',
    'atenuacion_gradiente',
]

_SQRT_2PI = math.sqrt(2.0 * math.pi)


# ---------------------------------------------------------------------------
# Formas cerradas del truncamiento
#
# Se implementan con math.erf en vez de scipy.stats para no agregarle a un
# paquete ROS 2 una dependencia pesada por dos funciones de dos lineas.
# ---------------------------------------------------------------------------

def phi(x):
    """Densidad de la normal estandar."""
    x = np.asarray(x, dtype=float)
    return np.exp(-0.5 * x * x) / _SQRT_2PI


def Phi(x):  # noqa: N802 - el nombre estandar de la funcion es con mayuscula
    """Funcion de distribucion acumulada de la normal estandar."""
    x = np.asarray(x, dtype=float)
    return 0.5 * (1.0 + np.vectorize(math.erf)(x / math.sqrt(2.0)))


def media_truncada(c, sigma):
    """``E[max(0, C + eps)]`` con ``eps ~ N(0, sigma^2)``.

    Es la lectura media que **realmente** produce el sensor con truncamiento,
    que no es ``C``. Forma cerrada de la normal censurada por abajo en 0.
    """
    c = np.asarray(c, dtype=float)
    if sigma <= 0:
        return np.maximum(c, 0.0)
    r = c / sigma
    return c * Phi(r) + sigma * phi(r)


def sesgo_truncamiento(c, sigma):
    """Cuanto se aparta de ``C`` la lectura media por truncar en cero.

    Vale ``sigma/sqrt(2*pi) = 0,399 sigma`` donde ``C = 0`` y decae rapido:
    por debajo del 0,4 % de ``C`` cuando ``C > 2*sigma``.
    """
    return media_truncada(c, sigma) - np.asarray(c, dtype=float)


def atenuacion_gradiente(c, sigma):
    """Factor por el que el truncamiento multiplica el gradiente aparente.

    ``d E[z] / d C = Phi(C/sigma)``, entre 0,5 (en ``C = 0``) y 1. Al ser
    **siempre positivo**, el truncamiento comprime la magnitud del gradiente
    pero nunca invierte su signo: no puede desviar a un algoritmo que sigue la
    direccion de crecimiento, solo achatarle el contraste.
    """
    c = np.asarray(c, dtype=float)
    if sigma <= 0:
        return np.ones_like(c)
    return Phi(c / sigma)


# ---------------------------------------------------------------------------
# El sensor
# ---------------------------------------------------------------------------

class SensorQuimico:
    """Sensor quimico virtual montado en el UAV.

    Args:
        escenario: escenario cargado (aporta ``sensor``, ``dispersion``,
            ``fuente.altura`` y los obstaculos).
        dominio: dominio comun (aporta la altitud de vuelo).
        fuente: posicion ``(x_s, y_s)`` de la fuente sorteada para esta corrida.
            La escala del ruido depende de ella, asi que el sensor se construye
            **despues** de sortear la fuente y vive una sola corrida.
        rng: generador del flujo ``'sensor'`` de la corrida (ver
            :mod:`tesis_sim.semillas`). Con ``None`` el sensor no tiene ruido y
            solo sirve para analisis del campo limpio.
        multiplicador_ruido: nivel de ruido del protocolo (1,0 / 2,5 / 5,0).
        aplicar_sombra: si ``False``, ignora los obstaculos aunque el escenario
            declare la sombra activa. Existe para poder aislar en el analisis el
            efecto de la sombra del de navegar entre obstaculos.
        downwash: parametros del downwash (``comun.uav.downwash``) si esta
            corrida lo aplica; ``None`` lo desactiva. Ver
            :mod:`tesis_sim.downwash`. Con downwash activo, ``medir`` EXIGE la
            velocidad del UAV.
    """

    def __init__(self,
                 escenario: Escenario,
                 dominio: Dominio,
                 *,
                 fuente: Sequence[float],
                 rng: Optional['np.random.Generator'] = None,
                 multiplicador_ruido: float = 1.0,
                 aplicar_sombra: bool = True,
                 downwash: Optional[Downwash] = None):
        if multiplicador_ruido < 0:
            raise ValueError('multiplicador_ruido no puede ser negativo.')

        self.escenario = escenario
        self.dominio = dominio
        self.fuente = (float(fuente[0]), float(fuente[1]))
        self._rng = rng
        self.multiplicador_ruido = float(multiplicador_ruido)
        self.downwash = downwash
        #: Velocidad inducida de los rotores; se calcula una vez.
        self.w_h = downwash.velocidad_inducida if downwash is not None else None

        cfg = escenario.sensor
        self.obstaculos: Sequence[Obstaculo] = (
            escenario.obstaculos if aplicar_sombra else ())

        # La escala del ruido se resuelve UNA vez, al construir: depende de la
        # posicion de la fuente, que es fija durante toda la corrida. Resolverla
        # en cada medicion seria gasto puro y, peor, abriria la puerta a que
        # cambiara a mitad de corrida.
        if cfg.modo_ruido == 'absoluto':
            self.c_referencia = None
            sigma_base = float(cfg.sigma_n)
        else:
            referencia = cfg.c_referencia
            if isinstance(referencia, (int, float)):
                self.c_referencia = float(referencia)
            else:
                self.c_referencia = concentracion_referencia(
                    escenario, dominio, fuente=self.fuente)
            if self.c_referencia <= 0.0:
                raise ValueError(
                    'la concentracion de referencia es 0 para la fuente '
                    f'{self.fuente}: el ruido relativo quedaria en 0 y el '
                    'escenario no tendria ruido sin que nada lo advirtiera. '
                    'Revisar sensor.punto_referencia_downwind.')
            sigma_base = float(cfg.sigma_n) * self.c_referencia

        self.sigma = self.multiplicador_ruido * sigma_base

    # -- propiedades derivadas ---------------------------------------------

    @property
    def periodo_muestreo(self) -> float:
        """``1/f_s`` en segundos. Lo usa el llamador; el sensor no lleva reloj."""
        return 1.0 / self.escenario.sensor.f_s

    def umbral_deteccion(self, k: float = 3.0) -> float:
        """``k*sigma``: por encima, una lectura no se explica por ruido solo.

        Con ``k = 3`` la probabilidad de superarlo por azar es ~0,13 %. Es el
        mismo criterio que usan ``scripts/calibracion_dispersion.py`` y el
        analisis de fraccion detectable, y **no lo altera
        el truncamiento**, que solo afecta la cola inferior.
        """
        return k * self.sigma

    # -- medicion -----------------------------------------------------------

    def concentracion_en(self, x, y, z=None, *, viento: Optional[EstadoViento] = None):
        """Campo limpio ``C`` en el punto, sin ruido ni truncamiento.

        Util para el analisis y para los tests; no es lo que el UAV observa.
        """
        if viento is None:
            viento = viento_nominal(self.escenario.viento)
        altura = self.dominio.altitud_vuelo if z is None else z
        return concentracion(x, y, altura,
                             fuente=self.fuente,
                             altura_fuente=self.escenario.fuente.altura,
                             dispersion=self.escenario.dispersion,
                             viento=viento,
                             obstaculos=self.obstaculos)

    def factor_downwash(self, velocidad_uav: Sequence[float],
                        viento: Optional[EstadoViento] = None) -> float:
        """``f_dw`` para el UAV volando a ``velocidad_uav`` (vx, vy) en m/s.

        Vale 1 si esta corrida no aplica downwash. El viento que importa es el
        ACTUAL en la posicion del UAV —la estela de los rotores la desvia el
        aire que pasa ahora—, no el retardado con que se evalua la pluma.
        """
        if self.downwash is None:
            return 1.0
        if viento is None:
            actual = viento_nominal(self.escenario.viento)
        elif isinstance(viento, SerieViento):
            actual = viento.actual()
        else:
            actual: VientoInstantaneo = viento
        viento_xy = (actual.u * math.cos(actual.direccion),
                     actual.u * math.sin(actual.direccion))
        return float(factor_downwash(viento_xy, tuple(velocidad_uav),
                                     alfa=self.downwash.alfa, w_h=self.w_h))

    def medir(self, x, y, z=None, *, viento: Optional[EstadoViento] = None,
              velocidad_uav: Optional[Sequence[float]] = None):
        """``z_t = f_dw * C(p_t) + eps_t``. Lo que el UAV realmente observa.

        Args:
            x, y: posicion del UAV en coordenadas de Gazebo. Escalares, o
                arrays para medir muchos puntos de una vez.
            z: cota. Por defecto, la altitud de vuelo.
            viento: estado del viento en el instante de la medicion. Con
                ``None`` usa el nominal del escenario, lo que solo es exacto
                para el Mapa 1. **En los Mapas 2 y 3 hay que pasar la
                ``SerieViento`` de la corrida**, o la medicion no correspondera
                al viento que sopla.
            velocidad_uav: ``(vx, vy)`` del UAV, en m/s. Solo se usa con
                downwash activo, y entonces es OBLIGATORIA.

        El downwash se aplica sobre la concentracion LIMPIA y antes del ruido:
        es una propiedad del portador (cuanto aire contaminado llega al
        sensor), no del instrumento. Por eso ``sigma`` no cambia y el
        invariante de que la escala del ruido no depende de la corrida se
        conserva.

        Returns:
            La lectura, del mismo tipo que la entrada.
        """
        c = self.concentracion_en(x, y, z, viento=viento)

        if self.downwash is not None:
            if velocidad_uav is None:
                raise ValueError(
                    'downwash activo: medir() necesita velocidad_uav. Medir '
                    'sin ella apagaria el efecto en silencio.')
            c = c * self.factor_downwash(velocidad_uav, viento)

        if self._rng is not None and self.sigma > 0.0:
            ruido = self._rng.normal(0.0, self.sigma, size=np.shape(c))
            lectura = c + ruido
        else:
            lectura = np.asarray(c, dtype=float)

        if self.escenario.sensor.satura_en_cero:
            lectura = np.maximum(lectura, 0.0)

        lectura = np.asarray(lectura, dtype=float)
        return lectura if lectura.ndim else float(lectura)

    # -- caracterizacion del truncamiento -----------------------------------

    def lectura_media_esperada(self, c):
        """``E[z]`` para una concentracion ``c`` dada, con este ``sigma``.

        Con truncamiento **no** vale ``c``. Es la forma cerrada que permite
        cuantificar el sesgo en el analisis en vez de estimarlo por Monte Carlo.
        """
        if not self.escenario.sensor.satura_en_cero:
            return np.asarray(c, dtype=float)
        return media_truncada(c, self.sigma)

    def sesgo_de_fondo(self) -> float:
        """Lectura media donde no hay senal (``C = 0``): ``sigma/sqrt(2*pi)``.

        Es un fondo **sistematico**: promediar mas lecturas no lo elimina, solo
        reduce su varianza. Vale 0 si el truncamiento esta desactivado.
        """
        if not self.escenario.sensor.satura_en_cero:
            return 0.0
        return self.sigma / _SQRT_2PI

    def desviacion_de_fondo(self) -> float:
        """Desviacion estandar de UNA lectura donde no hay senal (``C = 0``).

        Con truncamiento la lectura es ``max(0, eps)``, cuya varianza es
        ``sigma^2 (1/2 - 1/(2 pi))``: la desviacion baja a ``0,584 sigma``.
        Sin truncamiento es ``sigma``. Junto con :meth:`sesgo_de_fondo`
        permite poner un umbral sobre el PROMEDIO de n lecturas de fondo.
        """
        if not self.escenario.sensor.satura_en_cero:
            return self.sigma
        return self.sigma * math.sqrt(0.5 - 1.0 / (2.0 * math.pi))

    def como_registro(self) -> dict:
        """Fila con la caracterizacion del sensor, para el log de la corrida."""
        return {
            'modo_ruido': self.escenario.sensor.modo_ruido,
            'sigma_n': self.escenario.sensor.sigma_n,
            'multiplicador_ruido': self.multiplicador_ruido,
            'c_referencia': self.c_referencia,
            'sigma': self.sigma,
            'umbral_deteccion_3sigma': self.umbral_deteccion(),
            'satura_en_cero': self.escenario.sensor.satura_en_cero,
            'sesgo_de_fondo': self.sesgo_de_fondo(),
            'f_s': self.escenario.sensor.f_s,
            'downwash_alfa': (self.downwash.alfa
                              if self.downwash is not None else None),
            'downwash_w_h': self.w_h,
        }
