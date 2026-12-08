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

from dataclasses import dataclass, replace
from typing import Optional, Tuple

from tesis_sim.config import (
    EntornoComun,
    Protocolo,
    cargar_entorno_comun,
    cargar_escenario,
)
from tesis_sim.semillas import FASES, ClaveCorrida

__all__ = ['Corrida', 'enumerar', 'enumerar_downwash_niveles', 'enumerar_sin_corte',
           'reps_de_fase']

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
    #: Experimento adicional SIN CORTE: gemela de una corrida
    #: principal en que el entorno no corta al entrar en delta.
    sin_corte: bool = False

    @property
    def identificador(self) -> str:
        """Nombre unico de la corrida, usable como nombre de archivo.

        La gemela con downwash comparte la clave (y las semillas) con la
        corrida principal: el sufijo es lo unico que las distingue.
        """
        sufijo = ('__downwash' if self.downwash else '') \
            + ('__sin_corte' if self.sin_corte else '')
        return self.clave.identificador + sufijo

    @property
    def subexperimento(self) -> str:
        if self.sin_corte:
            return 'sin_corte'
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


def enumerar_sin_corte(protocolo: Protocolo, fase: str,
                       entorno: Optional[EntornoComun] = None) -> Tuple[Corrida, ...]:
    """Experimento adicional sin corte: una gemela por cada
    corrida PRINCIPAL de la fase (sin las de downwash), con la MISMA clave y
    por lo tanto las mismas semillas. Hasta el primer ingreso en delta la
    trayectoria debe ser identica bit a bit a la de la principal; eso se
    verifica en el analisis (``scripts/analizar_sin_corte.py``)."""
    return tuple(replace(c, sin_corte=True)
                 for c in enumerar(protocolo, fase, entorno, incluir_downwash=False))


def enumerar_downwash_niveles(protocolo: Protocolo, fase: str,
                              entorno: Optional[EntornoComun] = None
                              ) -> Tuple[Corrida, ...]:
    """Experimento adicional: gemelas con downwash en los
    niveles de ruido que el sub-experimento del protocolo NO cubre (hoy ×2,5 y
    ×5). Cada una comparte clave y semillas con su corrida PRINCIPAL del mismo
    nivel, que ya esta en la formal: misma instancia, solo cambia el downwash.
    Las estrategias, las mismas que el sub-experimento (solo con sensor)."""
    multiplicadores = protocolo.multiplicadores_ruido
    ya_cubiertos = {multiplicadores.index(m) for m in protocolo.downwash_niveles}
    con_sensor = {e.id for e in protocolo.estrategias
                  if e.usa_sensor or not protocolo.downwash_solo_con_sensor}
    return tuple(replace(c, downwash=True)
                 for c in enumerar(protocolo, fase, entorno, incluir_downwash=False)
                 if c.clave.estrategia in con_sensor
                 and c.clave.nivel_ruido_idx not in ya_cubiertos)
