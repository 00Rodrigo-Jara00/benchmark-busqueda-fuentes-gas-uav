"""Modulo 2: la interfaz estandar que implementan las seis estrategias.

La propuesta (seccion 4.6) dice que cada algoritmo "recibe como entrada la
lectura del sensor quimico virtual z_t, la posicion actual del UAV p_t y, de
forma opcional, el historial H_t", y produce un comando de navegacion a_t. Este
modulo es ese contrato, escrito en codigo:

    reiniciar(mapa, rng)     al inicio de cada corrida
    decidir(observacion)     -> Accion
    estimar_fuente()         -> s-sombrero, o None si la estrategia no estima
    estado_modelo()          lo que constituye "el modelo" (metrica de memoria)

Las cuatro decisiones que lo definen
------------------------------------
1. **La estrategia conoce el MAPA, nunca la fuente.** Recibe la grilla 30x30 y
   que celdas ocupan los obstaculos bloqueantes (:class:`VistaMapa`). El
   lawnmower y el KLD necesitan el mapa para planificar, y la propuesta ya
   representa el ambiente como occupancy grid (seccion 4.2). La posicion de la
   fuente, el viento futuro y el ruido quedan fuera por construccion.

2. **Separacion garantizada entre grupos.** Las estrategias con
   ``usa_sensor = False`` reciben la lectura como NaN, sin muestras y sin
   viento (:func:`filtrar_observacion`). Asi es imposible que un baseline use
   la señal quimica por descuido: el piso del benchmark lo es de verdad.

3. **El historial H_t lo guarda cada estrategia.** El ejecutor no lo arma ni
   lo pasa. Es la opcion justa para la metrica de memoria: una estrategia que
   acumula historial paga por ello, y una que no lo necesita no carga con el.

4. **s-sombrero por defecto = posicion final.** Si ``estimar_fuente()``
   devuelve None, el ejecutor usa la posicion del UAV al terminar (decision
   del 2026-09-29). Mantiene comparable el error de localizacion (Ec. 6) entre
   familias; en las corridas exitosas queda acotado por delta.

5. **Las que usan el sensor conocen su FICHA TECNICA** (:class:`FichaSensor`:
   sigma, fondo esperado, f_s), decision del 2026-09-30. Es lo que trae la
   hoja de datos de un sensor real, y sin ella ningun algoritmo podria fijar
   un umbral de deteccion honesto. No filtra la fuente: sigma se define en
   espacio libre a una distancia fija de ella (``concentracion_referencia``),
   asi que es una constante del escenario y del nivel de ruido.
"""
from __future__ import annotations

import math
import pickle
from abc import ABC, abstractmethod
import heapq
from dataclasses import dataclass, replace
from typing import ClassVar, Dict, List, Optional, Tuple

import numpy as np

from .config import Dominio
from .entorno import Accion, Observacion

__all__ = [
    'Celda',
    'Estrategia',
    'FichaSensor',
    'VistaMapa',
    'filtrar_observacion',
]

Celda = Tuple[int, int]


@dataclass(frozen=True)
class FichaSensor:
    """La hoja de datos del sensor, tal como la conoceria un operador real.

    ``sigma`` ya incluye el multiplicador del nivel de ruido de la corrida.
    """

    #: Desviacion del ruido de una lectura.
    sigma: float
    #: Lectura media donde no hay senal (0,399 sigma con truncamiento en 0).
    sesgo_fondo: float
    #: Desviacion de UNA lectura de fondo (0,584 sigma con truncamiento).
    desv_fondo: float
    #: Frecuencia de muestreo, Hz.
    f_s: float

    @classmethod
    def de_sensor(cls, sensor) -> 'FichaSensor':
        return cls(sigma=float(sensor.sigma),
                   sesgo_fondo=float(sensor.sesgo_de_fondo()),
                   desv_fondo=float(sensor.desviacion_de_fondo()),
                   f_s=float(sensor.escenario.sensor.f_s))

    def umbral_promedio(self, n: int, k: float = 3.0) -> float:
        """Umbral para el PROMEDIO de ``n`` lecturas: fondo + k errores.

        OJO: La tasa de falsas detecciones NO es el 0,13 % de una normal: el
        promedio de lecturas truncadas en 0 tiene cola derecha pesada (el
        truncamiento vuelve la distribucion asimetrica). Medido por Monte
        Carlo con k = 3: 1,6 % con n = 1, 0,5 % con n = 10 y
        **0,4 % con n = 20** (el caso tipico, ~20 muestras por paso). Lo fija
        ``test_polilla.py``.
        """
        return self.sesgo_fondo + k * self.desv_fondo / math.sqrt(max(int(n), 1))


@dataclass(frozen=True)
class VistaMapa:
    """Lo que una estrategia sabe del escenario ANTES de empezar a volar.

    Geometria (dominio y ocupacion) y, si usa el sensor, su ficha tecnica.
    Nada de la fuente ni del viento.
    """

    dominio: Dominio
    #: ``ocupada[i, j]`` es True si la celda tiene un obstaculo BLOQUEANTE.
    #: Copia de solo lectura: una estrategia no puede alterar el entorno.
    ocupada: np.ndarray
    #: None para las que no usan el sensor, o si el entorno aun no se reinicio.
    sensor: Optional[FichaSensor] = None
    #: Id del mapa (1, 2, 3). Lo usa el DQN para cargar SU modelo (se entrena
    #: uno por mapa). No agrega informacion: la geometria ya
    #: identifica el mapa, y no dice nada de la fuente ni del viento.
    mapa_id: Optional[int] = None
    #: Presupuesto de tiempo de la corrida (t_max del protocolo, s). Lo usa el
    #: KLD para repartir el tiempo entre zonas y cambiar de fase:
    #: es la bateria, que un operador real conoce antes de despegar.
    t_max: Optional[float] = None

    @classmethod
    def de_entorno(cls, env, con_sensor: bool = True) -> 'VistaMapa':
        ocupada = np.array(env.ocupada, dtype=bool, copy=True)
        ocupada.setflags(write=False)
        ficha = None
        if con_sensor and getattr(env, 'sensor', None) is not None:
            ficha = FichaSensor.de_sensor(env.sensor)
        return cls(dominio=env.dominio, ocupada=ocupada, sensor=ficha,
                   mapa_id=int(env.escenario.id),
                   t_max=float(env.protocolo.t_max))

    @property
    def n_celdas(self) -> Tuple[int, int]:
        return self.dominio.n_celdas

    def celda_libre(self, celda: Celda) -> bool:
        i, j = celda
        return self.dominio.celda_valida(i, j) and not bool(self.ocupada[i, j])

    def accion_libre(self, celda: Celda, accion: Accion) -> bool:
        """True si ``UAVEnv`` ejecutaria la accion sin bloquearse.

        La MISMA regla que ``UAVEnv.step``: destino libre y, si es diagonal,
        sin cortar la esquina de un obstaculo (sus dos cardinales libres). Un
        test verifica que ambas coinciden en todas las celdas de los tres mapas.
        """
        i, j = celda
        di, dj = accion.desplazamiento
        if not self.celda_libre((i + di, j + dj)):
            return False
        if accion.es_diagonal:
            return self.celda_libre((i + di, j)) and self.celda_libre((i, j + dj))
        return True

    def vecinas_libres(self, celda: Celda) -> List[Accion]:
        """Acciones que llevan a una celda libre, en el orden de ``Accion``.

        Las OCHO: cardinales primero y diagonales despues, que es
        el orden del enum.
        """
        return [a for a in Accion if self.accion_libre(celda, a)]

    def ruta_mas_corta(self, origen: Celda, destino: Celda) -> List[Accion]:
        """Acciones de la ruta mas corta EN METROS de ``origen`` a ``destino``.

        Dijkstra con costo 1 por paso cardinal y sqrt(2) por diagonal. Con 8
        acciones un BFS (que cuenta pasos) ya no sirve: de (0,0) a (2,1) daria
        igual E-NE (1 + 1,41) que NE-NE-... y podria elegir la mas larga en
        metros. Esquiva los obstaculos bloqueantes sin cortar esquinas.
        Omega_free es conexo (lo exige config.py), asi que siempre hay ruta.

        OJO: Determinismo exacto: el costo se lleva como el par (cardinales,
        diagonales), no como float. Dos rutas del mismo largo tienen el mismo
        par y por lo tanto EMPATAN de verdad (con floats podrian diferir en el
        ultimo bit segun el orden de las sumas); el empate se resuelve por
        orden de llegada a la cola, que sigue el orden de ``Accion``.
        """
        if origen == destino:
            return []
        raiz2 = math.sqrt(2.0)

        def largo(costo: Tuple[int, int]) -> float:
            return round(costo[0] + costo[1] * raiz2, 9)

        mejor: Dict[Celda, Tuple[int, int]] = {origen: (0, 0)}
        previo: Dict[Celda, Tuple[Celda, Accion]] = {}
        cola = [(0.0, 0, origen)]
        orden = 1
        cerrados = set()
        while cola:
            _, _, actual = heapq.heappop(cola)
            if actual in cerrados:
                continue
            if actual == destino:
                ruta: List[Accion] = []
                celda = destino
                while celda != origen:
                    celda, a = previo[celda]
                    ruta.append(a)
                return ruta[::-1]
            cerrados.add(actual)
            c_act = mejor[actual]
            for accion in self.vecinas_libres(actual):
                di, dj = accion.desplazamiento
                siguiente = (actual[0] + di, actual[1] + dj)
                if siguiente in cerrados:
                    continue
                costo = ((c_act[0], c_act[1] + 1) if accion.es_diagonal
                         else (c_act[0] + 1, c_act[1]))
                previo_costo = mejor.get(siguiente)
                if previo_costo is not None and largo(costo) >= largo(previo_costo):
                    continue
                mejor[siguiente] = costo
                previo[siguiente] = (actual, accion)
                heapq.heappush(cola, (largo(costo), orden, siguiente))
                orden += 1
        raise ValueError(
            f'no hay ruta de {origen} a {destino}: una de las dos no es libre '
            'u Omega_free no es conexo (config.py deberia haberlo impedido).')


def filtrar_observacion(obs: Observacion, usa_sensor: bool) -> Observacion:
    """La observacion tal como la ve una estrategia.

    Las que no usan el sensor reciben la lectura como NaN y ni muestras ni
    viento. NaN y no 0.0 a proposito: un 0.0 es una lectura valida ("no hay
    contaminante aqui") que una estrategia podria usar sin darse cuenta; NaN
    contamina cualquier cuenta que la toque y el error salta a la vista.
    """
    if usa_sensor:
        return obs
    return replace(obs, lectura=math.nan, viento=None, muestras=())


class Estrategia(ABC):
    """Contrato del Modulo 2. Toda estrategia del benchmark lo implementa.

    Atributos de clase obligatorios:
        id: el mismo que en ``protocolo.yaml`` (se verifica por test).
        usa_sensor: si lee el sensor quimico. Debe coincidir con el YAML.
    """

    id: ClassVar[str]
    usa_sensor: ClassVar[bool]

    def reiniciar(self, mapa: VistaMapa, rng: np.random.Generator) -> None:
        """Prepara una corrida nueva.

        ``rng`` es el flujo ``politica`` de la semilla de ALGORITMO: toda la
        aleatoriedad interna de la estrategia debe salir de aqui, o la corrida
        deja de ser reproducible (y la medicion de memoria por reproduccion
        detecta la diferencia).
        """
        self.mapa = mapa
        self.rng = rng

    @abstractmethod
    def decidir(self, obs: Observacion) -> Accion:
        """Elige la siguiente accion a partir de la ultima observacion."""

    def estimar_fuente(self) -> Optional[Tuple[float, float]]:
        """s-sombrero actual, en coordenadas de Gazebo. None = no estima."""
        return None

    def estado_modelo(self) -> object:
        """Lo que constituye el modelo de la estrategia: pesos, plan, mapa de
        creencia. Base de la metrica de memoria DESCRIPTIVA."""
        return None

    def tamano_modelo(self) -> int:
        """Bytes del modelo serializado. Una cifra por algoritmo (no entra a
        los tests estadisticos: no varia entre corridas)."""
        estado = self.estado_modelo()
        if estado is None:
            return 0
        return len(pickle.dumps(estado, protocol=4))
