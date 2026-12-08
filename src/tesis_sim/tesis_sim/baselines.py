"""Grupo 1 del benchmark: las tres estrategias de busqueda tradicional.

La propuesta (seccion 5.2) las define como el **piso absoluto de comparacion**:
operan SIN la señal del sensor quimico, y con eso permiten medir cuanto aporta
realmente la señal a la navegacion. Ninguno de los 18 estudios de la RSL
reportaba una baseline comun; estas tres son esa baseline.

Las tres tienen ``usa_sensor = False``: reciben la lectura como NaN (ver
:func:`tesis_sim.estrategia.filtrar_observacion`), asi que no pueden usarla ni
por descuido. Tampoco estiman la fuente: su s-sombrero es la posicion final.

Decisiones (2026-09-29)
-----------------------
* **Lawnmower**: pasadas Norte-Sur separadas ``espaciado_celdas`` (3 celdas =
  6 m = 2*delta, de modo que un barrido completo pasa a <= delta de cualquier
  punto). Empieza por el costado de Omega mas cercano al punto de partida.
* **Trayectoria predefinida = espiral cuadrada** que se abre desde el punto de
  partida, con la misma separacion entre brazos. Patron clasico de busqueda y
  rescate; claramente distinto del barrido en lineas paralelas.
* **Random walk**: sortea uniformemente entre las celdas VECINAS LIBRES.
  Chocar contra un borde u obstaculo cuesta tiempo en ``UAVEnv``; sortear entre
  las cuatro acciones haria que parte de su desempeño midiera choques, que son
  un artefacto y no una estrategia.

Las dos primeras comparten el mecanismo (:class:`_SeguidorDeRuta`): un PLAN de
celdas fijado al comienzo, que se recorre esquivando obstaculos con la ruta mas
corta entre celda y celda. Si el plan se agota antes de t_max, se vuelve a
planificar desde donde este el UAV.
"""
from __future__ import annotations

from abc import abstractmethod
from typing import List, Optional

from .entorno import Accion, Observacion
from .estrategia import Celda, Estrategia, VistaMapa

__all__ = [
    'BASELINES',
    'EspiralCuadrada',
    'Lawnmower',
    'RandomWalk',
]


class _SeguidorDeRuta(Estrategia):
    """Recorre un plan de celdas fijo, esquivando obstaculos por BFS."""

    usa_sensor = False

    def __init__(self, espaciado_celdas: int = 3):
        if int(espaciado_celdas) < 1:
            raise ValueError(
                f'espaciado_celdas debe ser >= 1, se recibio {espaciado_celdas}')
        self.espaciado = int(espaciado_celdas)

    def reiniciar(self, mapa: VistaMapa, rng) -> None:
        super().reiniciar(mapa, rng)
        self._plan: List[Celda] = []
        self._idx = 0
        self._ruta: List[Accion] = []
        #: Celda donde deberia estar el UAV si la ultima accion se cumplio.
        #: Si no esta ahi (el paso no llego), se recalcula la ruta.
        self._esperada: Optional[Celda] = None
        self.replanificaciones = 0

    @abstractmethod
    def _planificar(self, inicio: Celda) -> List[Celda]:
        """Secuencia de celdas LIBRES a visitar, empezando desde ``inicio``."""

    def _siguiente_objetivo(self, celda: Celda) -> Celda:
        for _ in range(2):
            while (self._idx < len(self._plan)
                   and self._plan[self._idx] == celda):
                self._idx += 1
            if self._idx < len(self._plan):
                return self._plan[self._idx]
            # Plan agotado (o recien empezando): planificar desde aqui.
            if self._plan:
                self.replanificaciones += 1
            self._plan = self._planificar(celda)
            self._idx = 0
            self._ruta = []
        raise RuntimeError(
            f'{self.id}: el plan desde {celda} no tiene ninguna celda distinta '
            'de la actual.')

    def decidir(self, obs: Observacion) -> Accion:
        celda = obs.celda
        objetivo = self._siguiente_objetivo(celda)
        if not self._ruta or self._esperada != celda:
            self._ruta = self.mapa.ruta_mas_corta(celda, objetivo)
        accion = self._ruta.pop(0)
        di, dj = accion.desplazamiento
        self._esperada = (celda[0] + di, celda[1] + dj)
        return accion

    def estado_modelo(self) -> object:
        return tuple(self._plan)


class Lawnmower(_SeguidorDeRuta):
    """Cobertura sistematica: pasadas paralelas Norte-Sur (boustrophedon).

    Las pasadas se centran en la grilla: con 30 columnas y espaciado 3 caen en
    las columnas 1, 4, ..., 28, a una celda o menos de cualquier columna.
    """

    id = 'lawnmower'

    def _planificar(self, inicio: Celda) -> List[Celda]:
        nx, ny = self.mapa.n_celdas
        e = self.espaciado
        # Centrar las pasadas: el margen sobrante se reparte a ambos lados.
        n_pasadas = (nx - 1) // e + 1
        margen = (nx - 1 - (n_pasadas - 1) * e) // 2
        columnas = [margen + k * e for k in range(n_pasadas)]
        # Empezar por el costado mas cercano, y por el extremo mas cercano de
        # la primera pasada: sin eso, el barrido perderia la primera mitad del
        # presupuesto solo en llegar a su punto de partida.
        if inicio[0] > (nx - 1) / 2:
            columnas.reverse()
        hacia_el_norte = inicio[1] <= (ny - 1) / 2

        plan: List[Celda] = []
        for i in columnas:
            filas = range(ny) if hacia_el_norte else range(ny - 1, -1, -1)
            plan.extend((i, j) for j in filas if self.mapa.celda_libre((i, j)))
            hacia_el_norte = not hacia_el_norte
        return plan


class EspiralCuadrada(_SeguidorDeRuta):
    """Trayectoria predefinida: espiral cuadrada que se abre desde el inicio.

    Brazos E, N, O, S con largos e, e, 2e, 2e, 3e, 3e, ... (e = espaciado), de
    modo que dos vueltas consecutivas quedan a ``e`` celdas. Las celdas del
    trazado que caen fuera de Omega o en un obstaculo se omiten; el seguidor
    une los tramos validos por la ruta mas corta.
    """

    id = 'trayectoria_predefinida'

    _DIRECCIONES = (Accion.ESTE, Accion.NORTE, Accion.OESTE, Accion.SUR)

    def _planificar(self, inicio: Celda) -> List[Celda]:
        nx, ny = self.mapa.n_celdas
        e = self.espaciado
        # Hasta que un brazo mide mas que dos veces el dominio: a partir de ahi
        # la espiral ya no puede pasar por ninguna celda nueva.
        largo_max = 2 * max(nx, ny)
        i, j = inicio
        plan: List[Celda] = []
        k = 0
        while True:
            largo = e * (k // 2 + 1)
            if largo > largo_max:
                break
            di, dj = self._DIRECCIONES[k % 4].desplazamiento
            for _ in range(largo):
                i, j = i + di, j + dj
                if self.mapa.celda_libre((i, j)) and (not plan or plan[-1] != (i, j)):
                    plan.append((i, j))
            k += 1
        return plan


class RandomWalk(Estrategia):
    """Busqueda aleatoria: una vecina libre al azar en cada paso."""

    id = 'random_walk'
    usa_sensor = False

    def decidir(self, obs: Observacion) -> Accion:
        opciones = self.mapa.vecinas_libres(obs.celda)
        return opciones[int(self.rng.integers(len(opciones)))]


#: Registro por id, el mismo de ``protocolo.yaml``.
BASELINES = {c.id: c for c in (Lawnmower, EspiralCuadrada, RandomWalk)}
