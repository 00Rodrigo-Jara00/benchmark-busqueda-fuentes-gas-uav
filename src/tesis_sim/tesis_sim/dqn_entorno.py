"""Entorno de entrenamiento rapido del DQN.

Por que hace falta un entorno aparte
------------------------------------
El DQN de Byun y Nam (2022) aprende en 20 000 episodios de hasta 1000 pasos.
Sobre Gazebo real el lazo avanza ~6 pasos por segundo de reloj: entrenar ahi
llevaria meses. Este modulo ofrece el MISMO problema sin Gazebo: reutiliza
``UAVEnv`` completo (grilla, fuente, viento, pluma con retardo advectivo,
sombra quimica, sensor con ruido y muestreo a f_s) y solo cambia quien mueve al
UAV: el :class:`~tesis_sim.piloto.PilotoIdeal` en vez del X3 de Gazebo. Medido:
~1600 pasos/s en el Mapa 1 y ~500 en los Mapas 2-3.

OJO: La brecha que queda es la de la PLANTA, y va declarada: el piloto ideal
tarda ~1,1 s por paso contra ~1,5 s del X3 en Gazebo y es menos anisotropo
(Mapa 3: 1,45x contra 2,84x). Con el mismo t_max, el agente entrena con mas
pasos por episodio de los que tendra en la evaluacion. La pluma, el ruido y el
viento que ve son exactamente los del benchmark: lo que aprende sobre
concentraciones se transfiere; lo que aprende sobre tiempos, solo en parte.

Que es fiel al articulo y que se adapta
---------------------------------------
Fiel (Byun y Nam 2022, ec. 1-3 y Tabla 1):

* 8 acciones (ec. 2), movimiento determinista de una celda.
* Estado ``s = (M, P, C)``: mapa de obstaculos, posiciones y concentraciones
  de los **3** pasos mas recientes, como imagenes para una red convolucional.
* Recompensa (ec. 3): +10 al llegar; -1 + rho dentro de la pluma (rho > 0,1);
  -2 fuera; -5 en los casos A (choque), B (volver a una posicion reciente) y
  C (agotar el presupuesto).
* El episodio termina SOLO al llegar o al agotar el presupuesto: chocar cuesta
  -5 pero no lo termina (errata 1 del ``.md``, ver docs/referencias/README.md).

Adaptaciones declaradas:

1. **Sin region sospechosa A_s** (decision del autor): los demas algoritmos
   no reciben esa pista. El estado queda con 7 canales en vez de 8.
2. **Historia de 3 pasos**: el articulo dice 6 y 3 en el mismo parrafo; se usa
   3, como el ``.md``.
3. **Presupuesto por tiempo, no por pasos**: se trunca en t_max (el del
   protocolo) en vez de a los 1000 pasos, para entrenar con la misma regla con
   que se evalua.
4. **Llegada = radio delta del protocolo** (3 m = 1,5 celdas), que coincide
   con el "< 1,5" (celdas) del articulo.
5. **rho normalizado por el pico de la pluma**: rho = C / C_pico, con C_pico el
   maximo de C sobre el plano de vuelo en espacio libre y viento nominal. Es
   una constante del MAPA (la pluma libre es invariante a traslaciones), asi
   que no filtra donde esta la fuente.
6. **La recompensa usa la concentracion VERDADERA; el estado, la MEDIDA.** El
   articulo no modela ruido: su rho es el del modelo de dispersion. Aqui el
   estado lleva lo que el sensor midio (promedio de las muestras del paso,
   normalizado igual) y la recompensa el campo limpio. La recompensa no es
   entrada de la red, y ya usa informacion privilegiada (la posicion de la
   fuente, para el +10), asi que no le entrega nada que la politica pueda leer
   en la evaluacion.
7. **Caso B = volver a una de las dos posiciones anteriores de la historia**
   (el articulo solo dice "returns to the previous steps").
8. **Relleno inicial**: al empezar, las 3 posiciones y lecturas de la historia
   son la inicial repetida.
9. **Viento**: el articulo no lo tiene. No entra al estado (fiel); como la
   direccion media es fija en cada mapa, la red puede aprenderla implicita,
   y por eso se entrena **un modelo por mapa**, como el articulo entrena uno
   por entorno (Fig. 3).
10. **Diagonales**: ver ``Accion`` en :mod:`tesis_sim.entorno` (no cortan
    esquinas y cuestan sqrt(2) veces mas camino).

Version 2 de la recompensa
-----------------------------------------------------------------------------
Con la ec. 3 el DQN aprendio a ACAMPAR en el pico de la pluma, 17-46 m aguas
abajo de la fuente: ahi cada paso paga -1 + rho ~ 0, y
quedarse 200 pasos sale mas barato que cruzar el crater de la sombra quimica.
``recompensa_v2`` quita el +rho: dentro de la pluma, -1 fijo. Acampar pasa a
costar -1 por paso y llegar vuelve a ser lo optimo; la pluma sigue guiando
(-1 dentro contra -2 fuera). Se elige con ``recompensa`` (``'byun_nam'`` o
``'v2'``) para que el entrenamiento de la v1 siga siendo reproducible.

Version 3 de la recompensa
-------------------------------------------------------------------------------
La v2 TAMPOCO aprendio: siguio acampando (pluma 15 -> 80 % de los pasos). Quitar
el +rho no quito el atractor: -1 dentro contra -2 fuera sigue pagando +1 por
paso por estar en la pluma, y para llegar hay que cruzar el crater (sin senal,
-2 por paso). La ablacion 2x2 (bonus de pluma x k del potencial)
mostro que el factor que decide es ese bonus: con el, el agente acampa aunque
k = 2; sin el, no acampa con ningun k. ``recompensa_v3`` paga -2 dentro y fuera
de la pluma: la pluma deja de pagar y solo informa (por el estado). El unico
incentivo positivo es la llegada (+10) y, en el entrenador, el potencial, que
en la v3 va con k = 2 (variante op3, elegida por la regla fijada antes de las
ablaciones). El caso ``'pluma'`` se sigue reportando (para medir si acampa).

El termino de potencial (Phi = -k d(p, s*) / Delta) NO vive aqui sino en el
entrenador (:mod:`tesis_sim.dqn_red`), porque necesita gamma y saber si la
transicion tiene futuro. Este entorno solo expone la distancia a la fuente en
celdas (:attr:`EntornoDQN.distancia_celdas` e ``info['distancia_celdas']``),
FUERA del estado: la red no la ve, ni al entrenar ni al evaluar.

Este modulo NO importa PyTorch: es solo numpy, para que la estrategia de
evaluacion pueda reutilizar :class:`ConstructorEstado` sin pagar por la red.
"""
from __future__ import annotations

import math
from collections import deque
from dataclasses import dataclass, field
from typing import Deque, Dict, List, Optional, Tuple

import numpy as np

from .config import (
    Dominio,
    EntornoComun,
    Escenario,
    Protocolo,
    cargar_entorno_comun,
    cargar_escenario,
    cargar_protocolo,
)
from .dispersion import concentracion
from .entorno import Accion, Observacion, UAVEnv
from .piloto import PilotoIdeal
from .semillas import ClaveCorrida
from .viento import viento_nominal

__all__ = [
    'CASOS',
    'HISTORIA',
    'ID_ESTRATEGIA',
    'N_ACCIONES',
    'N_CANALES',
    'UMBRAL_PLUMA',
    'ConstructorEstado',
    'EntornoDQN',
    'PasoDQN',
    'RECOMPENSAS',
    'pico_de_concentracion',
    'recompensa_byun_nam',
    'recompensa_v2',
    'recompensa_v3',
    'rho_observada',
]

#: Id de la estrategia en ``protocolo.yaml``: las semillas del entrenamiento se
#: derivan con el, en la fase ``entrenamiento``.
ID_ESTRATEGIA = 'dqn'
#: Ec. 2 del articulo.
N_ACCIONES = 8
#: Pasos recientes en el estado (adaptacion 2).
HISTORIA = 3
#: Mapa de obstaculos + HISTORIA canales de posicion + HISTORIA de lectura.
N_CANALES = 1 + 2 * HISTORIA
#: Umbral de rho para "dentro de la pluma" (ec. 3).
UMBRAL_PLUMA = 0.1

#: Nombre de cada caso de la ec. 3, en el orden en que se evaluan.
CASOS = ('llegada', 'A', 'B', 'C', 'pluma', 'fuera')


def pico_de_concentracion(escenario: Escenario, dominio: Dominio) -> float:
    """Maximo de C sobre el plano de vuelo, en espacio libre y viento nominal.

    La pluma libre es invariante a traslaciones de la fuente, asi que el maximo
    esta sobre el eje y no depende de donde cayo la fuente: es una constante
    del mapa (adaptacion 5). Se busca sobre el eje con paso de 1 cm.
    """
    v = viento_nominal(escenario.viento)
    alcance = 1.5 * max(dominio.Lx, dominio.Ly)
    d = np.arange(0.01, alcance, 0.01)
    c = concentracion(d * np.cos(v.direccion), d * np.sin(v.direccion),
                      dominio.altitud_vuelo,
                      fuente=(0.0, 0.0),
                      altura_fuente=escenario.fuente.altura,
                      dispersion=escenario.dispersion,
                      viento=v)
    pico = float(np.max(c))
    if not pico > 0.0:
        raise ValueError(f'mapa {escenario.id}: la pluma no llega al plano de '
                         'vuelo (C_pico = 0); rho no se puede normalizar.')
    return pico


def rho_observada(obs: Observacion, c_pico: float) -> float:
    """Lectura del paso normalizada a [0, 1]: promedio de sus muestras / C_pico.

    El promedio es el mismo resumen del paso que usa la polilla.
    Sin muestras (la observacion del reset) usa la lectura puntual.
    """
    if obs.muestras:
        z = float(np.mean([m[1] for m in obs.muestras]))
    else:
        z = float(obs.lectura)
    return float(np.clip(z / c_pico, 0.0, 1.0))


def recompensa_byun_nam(*, llego: bool, choco: bool, volvio: bool,
                        agoto: bool, rho: float,
                        umbral: float = UMBRAL_PLUMA) -> Tuple[float, str]:
    """Ec. 3 del articulo. Devuelve ``(recompensa, caso)``.

    El orden de las preguntas resuelve los casos simultaneos: llegar gana a
    todo (el ultimo paso de un episodio exitoso no se castiga aunque agote el
    tiempo), y cualquiera de A, B o C da -5 aunque el UAV este en la pluma.
    """
    if llego:
        return 10.0, 'llegada'
    if choco:
        return -5.0, 'A'
    if volvio:
        return -5.0, 'B'
    if agoto:
        return -5.0, 'C'
    if rho > umbral:
        return -1.0 + rho, 'pluma'
    return -2.0, 'fuera'


def recompensa_v2(*, llego: bool, choco: bool, volvio: bool, agoto: bool,
                  rho: float, umbral: float = UMBRAL_PLUMA) -> Tuple[float, str]:
    """Ec. 3 sin el +rho: -1 fijo en la pluma.

    Todo lo demas, incluido el orden de los casos, es igual a
    :func:`recompensa_byun_nam`.
    """
    r, caso = recompensa_byun_nam(llego=llego, choco=choco, volvio=volvio,
                                  agoto=agoto, rho=rho, umbral=umbral)
    if caso == 'pluma':
        return -1.0, caso
    return r, caso


def recompensa_v3(*, llego: bool, choco: bool, volvio: bool, agoto: bool,
                  rho: float, umbral: float = UMBRAL_PLUMA) -> Tuple[float, str]:
    """Ec. 3 sin bonus de pluma: -2 dentro y fuera.

    Todo lo demas, incluido el orden de los casos, es igual a
    :func:`recompensa_byun_nam`; el caso ``'pluma'`` se sigue devolviendo.
    """
    r, caso = recompensa_byun_nam(llego=llego, choco=choco, volvio=volvio,
                                  agoto=agoto, rho=rho, umbral=umbral)
    if caso == 'pluma':
        return -2.0, caso
    return r, caso


#: Variantes de la recompensa, por el nombre que usa ``protocolo.yaml``.
RECOMPENSAS = {'byun_nam': recompensa_byun_nam, 'v2': recompensa_v2,
               'v3': recompensa_v3}


class ConstructorEstado:
    """Arma el estado ``(M, P, C)`` como tensor ``(N_CANALES, nx, ny)``.

    Canales::

        0              M: 1 donde hay obstaculo bloqueante
        1 .. H         P: 1 en la celda del UAV, del paso mas reciente al mas viejo
        H+1 .. 2H      C: rho observado en esa misma celda, 0 en el resto

    Lo usan TANTO el entorno de entrenamiento como la estrategia de evaluacion
    sobre Gazebo: si cada uno armara el estado a su manera, la red veria en la
    evaluacion algo distinto de lo que vio al entrenar, sin ningun error.
    """

    def __init__(self, ocupada: np.ndarray, c_pico: float,
                 historia: int = HISTORIA):
        self.forma = tuple(int(n) for n in np.shape(ocupada))
        self.mapa = np.asarray(ocupada, dtype=np.float32)
        self.c_pico = float(c_pico)
        self.historia = int(historia)
        #: Del mas reciente al mas viejo.
        self._celdas: Deque[Tuple[int, int]] = deque(maxlen=self.historia)
        self._rhos: Deque[float] = deque(maxlen=self.historia)

    @property
    def n_canales(self) -> int:
        return 1 + 2 * self.historia

    @property
    def celdas(self) -> List[Tuple[int, int]]:
        """Posiciones de la historia, de la mas reciente a la mas vieja."""
        return list(self._celdas)

    @property
    def rhos(self) -> List[float]:
        return list(self._rhos)

    def reiniciar(self, obs: Observacion) -> None:
        """Llena la historia con la observacion inicial (adaptacion 8)."""
        rho = rho_observada(obs, self.c_pico)
        self._celdas.clear()
        self._rhos.clear()
        for _ in range(self.historia):
            self._celdas.append(tuple(obs.celda))
            self._rhos.append(rho)

    def agregar(self, obs: Observacion) -> float:
        """Suma el paso nuevo a la historia. Devuelve su rho observado."""
        if not self._celdas:
            raise RuntimeError('hay que llamar a reiniciar() antes que a agregar().')
        rho = rho_observada(obs, self.c_pico)
        self._celdas.appendleft(tuple(obs.celda))
        self._rhos.appendleft(rho)
        return rho

    def tensor(self) -> np.ndarray:
        estado = np.zeros((self.n_canales,) + self.forma, dtype=np.float32)
        estado[0] = self.mapa
        for k, ((i, j), rho) in enumerate(zip(self._celdas, self._rhos)):
            estado[1 + k, i, j] = 1.0
            estado[1 + self.historia + k, i, j] = rho
        return estado


@dataclass
class PasoDQN:
    """Resultado de :meth:`EntornoDQN.step`. Forma tipo Gym, sin Gym."""

    estado: np.ndarray
    recompensa: float
    #: Llego a la fuente: estado terminal de verdad.
    terminado: bool
    #: Agoto t_max. OJO: Es un corte de presupuesto, no un estado terminal del
    #: problema: el entrenador decide si hace bootstrap o no.
    truncado: bool
    info: Dict[str, object] = field(default_factory=dict)


class EntornoDQN:
    """El problema del benchmark, con el piloto ideal y la interfaz del DQN.

    Args:
        mapa_id: 1, 2 o 3. Se entrena un modelo por mapa (adaptacion 9).
        nivel_ruido_idx: indice en ``protocolo.multiplicadores_ruido``. Se
            entrena en el nominal (0): la robustez ante ruido es una METRICA
            del benchmark, y entrenar con los niveles altos la contaminaria.
        aplicar_arrastre: el piloto ideal siente el arrastre del viento con el
            ``k_arrastre_uav`` del mapa, lo que acerca su anisotropia a la de
            Gazebo. Solo se apaga en tests.
        recompensa: ``'byun_nam'``, ``'v2'`` (sin +rho,
            la segunda version) o ``'v3'`` (sin bonus de pluma).
            Por defecto, la del bloque ``dqn`` de ``protocolo.yaml``.
    """

    def __init__(self, mapa_id: int, *,
                 comun: Optional[EntornoComun] = None,
                 protocolo: Optional[Protocolo] = None,
                 nivel_ruido_idx: int = 0,
                 aplicar_sombra: bool = True,
                 aplicar_arrastre: bool = True,
                 recompensa: Optional[str] = None):
        comun = comun or cargar_entorno_comun()
        protocolo = protocolo or cargar_protocolo('protocolo.yaml', comun)
        if recompensa is None:
            recompensa = str(
                protocolo.estrategia(ID_ESTRATEGIA).params['recompensa'])
        if recompensa not in RECOMPENSAS:
            raise ValueError(f'recompensa desconocida: {recompensa!r} '
                             f'(validas: {sorted(RECOMPENSAS)})')
        self.recompensa = recompensa
        self._recompensa = RECOMPENSAS[recompensa]
        escenario = cargar_escenario(f'mapa_{int(mapa_id)}.yaml', comun)
        self.mapa_id = int(mapa_id)
        self.nivel_ruido_idx = int(nivel_ruido_idx)
        k = escenario.viento.k_arrastre_uav if aplicar_arrastre else 0.0
        piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                             comun.uav.velocidad_max_vertical,
                             k_arrastre=k)
        self.env = UAVEnv(
            escenario, comun, protocolo, piloto,
            multiplicador_ruido=protocolo.multiplicadores_ruido[
                self.nivel_ruido_idx],
            aplicar_sombra=aplicar_sombra)
        self.c_pico = pico_de_concentracion(escenario, comun.dominio)
        self.constructor = ConstructorEstado(self.env.ocupada, self.c_pico)
        self.episodio: Optional[int] = None
        #: Distancia horizontal del UAV a la fuente, en celdas (d / Delta).
        #: Solo para el potencial del entrenador: NO entra al estado.
        self.distancia_celdas: Optional[float] = None

    @property
    def forma_estado(self) -> Tuple[int, int, int]:
        return (self.constructor.n_canales,) + self.constructor.forma

    def clave(self, episodio: int) -> ClaveCorrida:
        """Clave del episodio: fase ``entrenamiento``, disjunta de la evaluacion."""
        return ClaveCorrida(ID_ESTRATEGIA, self.mapa_id, self.nivel_ruido_idx,
                            int(episodio), fase='entrenamiento')

    def reset(self, episodio: int) -> np.ndarray:
        """Episodio nuevo: fuente, viento, ruido y despegue sorteados con la
        semilla del episodio. El mismo numero reproduce el mismo episodio."""
        self.episodio = int(episodio)
        obs = self.env.reset(self.clave(episodio))
        self.constructor.reiniciar(obs)
        self.distancia_celdas = self._distancia_celdas(obs)
        return self.constructor.tensor()

    def _distancia_celdas(self, obs: Observacion) -> float:
        return (math.dist(obs.posicion[:2], self.env.fuente)
                / self.env.dominio.delta)

    def rho_verdadera(self, obs: Observacion) -> float:
        """C limpio en la posicion del UAV, con el viento actual, / C_pico."""
        x, y, z = obs.posicion
        c = float(self.env.sensor.concentracion_en(
            x, y, z, viento=self.env.serie_viento))
        return float(np.clip(c / self.c_pico, 0.0, 1.0))

    def step(self, accion: int) -> PasoDQN:
        if self.episodio is None:
            raise RuntimeError('hay que llamar a reset() antes que a step().')
        # Caso B: las dos posiciones ANTERIORES a la actual (adaptacion 7).
        anteriores = self.constructor.celdas[1:]
        r = self.env.step(Accion(int(accion)))
        obs = r.observacion
        choco = bool(r.info['bloqueado'])
        volvio = (not choco) and tuple(obs.celda) in anteriores
        rho = self.rho_verdadera(obs)
        recompensa, caso = self._recompensa(
            llego=r.terminado, choco=choco, volvio=volvio,
            agoto=r.truncado, rho=rho)
        rho_obs = self.constructor.agregar(obs)
        self.distancia_celdas = self._distancia_celdas(obs)
        info = dict(r.info)
        info.update({'caso': caso, 'rho': rho, 'rho_observada': rho_obs,
                     'celda': tuple(obs.celda),
                     'distancia_celdas': self.distancia_celdas})
        return PasoDQN(self.constructor.tensor(), recompensa,
                       r.terminado, r.truncado, info)
