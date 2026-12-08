"""Matriz experimental de E6, enumerada a partir de protocolo.yaml (Modulo 3).

La propuesta (seccion 4.4) compromete que todos los parametros del protocolo
salgan de archivos de configuracion. Este modulo traduce el YAML en la lista
EXACTA de corridas de una fase, sin ningun numero escrito en el codigo:

    principal: estrategias x mapas x niveles de ruido x repeticiones
               (las tradicionales solo en el nivel nominal: no leen el sensor)
    downwash:  estrategias con sensor x mapas x niveles del sub-experimento
               x repeticiones

Con el YAML vigente: piloto 180 + 45, formal 1080 + 270 = 1575 corridas.

Cada corrida con downwash es GEMELA de una corrida de la matriz principal:
misma :class:`ClaveCorrida`, y por lo tanto misma semilla de escenario (fuente,
pose inicial, viento, ruido) y misma semilla de algoritmo. Lo unico que cambia
es que el sensor ve la atenuacion de los rotores, asi que la diferencia entre
ambas mide el efecto del downwash y nada mas (comparacion pareada).

Orden de la lista: la REPETICION va por fuera. Si E6 se interrumpe, lo ya
corrido son repeticiones completas de toda la matriz (todas las estrategias,
mapas y niveles con el mismo numero de repeticiones), y un analisis parcial
sigue siendo pareado y balanceado. Con el orden contrario (estrategia por
fuera) una interrupcion dejaria estrategias enteras sin datos. El costo es el
mismo en ambos casos porque cada corrida levanta un Gazebo nuevo.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

from tesis_sim.config import (
    EntornoComun,
    Protocolo,
    cargar_entorno_comun,
    cargar_escenario,
)
from tesis_sim.semillas import FASES, ClaveCorrida

__all__ = ['Corrida', 'enumerar', 'reps_de_fase']

#: Fases que forman parte de E6. ``entrenamiento`` es solo del DQN.
FASES_E6: Tuple[str, ...] = ('piloto', 'formal')


@dataclass(frozen=True)
class Corrida:
    """Una celda de la matriz: que correr y con que condiciones."""

    clave: ClaveCorrida
    #: Archivo del mapa (p. ej. ``mapa_2.yaml``), tal como figura en el YAML.
    mapa_yaml: str
    #: Multiplicador sobre el sigma_n del mapa (1.0 = nominal).
    multiplicador_ruido: float
    #: Sub-experimento de downwash (gemela de la corrida sin el).
    downwash: bool = False

    @property
    def identificador(self) -> str:
        """Nombre unico de la corrida, usable como nombre de archivo.

        La gemela con downwash comparte la clave (y las semillas) con la
        corrida principal: el sufijo es lo unico que las distingue.
        """
        sufijo = '__downwash' if self.downwash else ''
        return self.clave.identificador + sufijo

    @property
    def subexperimento(self) -> str:
        return 'downwash' if self.downwash else 'principal'


def reps_de_fase(protocolo: Protocolo, fase: str) -> int:
    if fase not in FASES_E6:
        raise ValueError(f'fase invalida para E6: {fase!r} (esperado {FASES_E6})')
    return protocolo.reps_formal if fase == 'formal' else protocolo.reps_piloto


def _ids_de_mapas(protocolo: Protocolo,
                  entorno: Optional[EntornoComun]) -> Tuple[Tuple[str, int], ...]:
    """(archivo, id) de cada mapa del protocolo; el id sale del propio YAML."""
    entorno = entorno or cargar_entorno_comun()
    return tuple((m, cargar_escenario(m, entorno).id) for m in protocolo.mapas)


def enumerar(protocolo: Protocolo, fase: str,
             entorno: Optional[EntornoComun] = None,
             incluir_downwash: bool = True) -> Tuple[Corrida, ...]:
    """Todas las corridas de una fase de E6, en el orden en que se ejecutan."""
    assert set(FASES_E6) <= set(FASES)
    reps = reps_de_fase(protocolo, fase)
    mapas = _ids_de_mapas(protocolo, entorno)
    multiplicadores = protocolo.multiplicadores_ruido
    niveles_dw = tuple(multiplicadores.index(m) for m in protocolo.downwash_niveles)

    corridas = []
    for rep in range(reps):
        for mapa_yaml, mapa_id in mapas:
            for estrategia in protocolo.estrategias:
                for nivel in protocolo.niveles_para(estrategia):
                    corridas.append(Corrida(
                        clave=ClaveCorrida(estrategia.id, mapa_id, nivel, rep, fase),
                        mapa_yaml=mapa_yaml,
                        multiplicador_ruido=multiplicadores[nivel]))
            if not incluir_downwash:
                continue
            for estrategia in protocolo.estrategias:
                if protocolo.downwash_solo_con_sensor and not estrategia.usa_sensor:
                    continue
                for nivel in niveles_dw:
                    corridas.append(Corrida(
                        clave=ClaveCorrida(estrategia.id, mapa_id, nivel, rep, fase),
                        mapa_yaml=mapa_yaml,
                        multiplicador_ruido=multiplicadores[nivel],
                        downwash=True))
    return tuple(corridas)
