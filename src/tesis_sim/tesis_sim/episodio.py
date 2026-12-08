"""Una corrida completa: estrategia + ``UAVEnv``, y sus metricas por corrida.

Es el nucleo del ejecutor del Modulo 3. Por ahora corre UNA corrida; recorrer
la matriz experimental, guardar a disco y reanudar corridas fallidas es trabajo
de E5.

Que mide y como
---------------
Por corrida (entran a los tests estadisticos del Modulo 4):

=====================  ==========================================================
exito                  el UAV entro en el radio delta antes de t_max
t_loc                  tiempo de SIMULACION hasta entrar en delta (NaN si no)
e_loc (Ec. 6)          ||s-sombrero - s*|| AL CONVERGER, solo en corridas
                       exitosas (NaN si no), como define la propuesta.
                       s-sombrero = posicion final si la estrategia no estima
                       (decision del 2026-09-29)
longitud (Ec. 5)       suma de ||p_i+1 - p_i|| sobre la trayectoria FISICA
cobertura (Ec. 8)      celdas libres visitadas / |C_free|
ms/paso                mediana del tiempo de ``decidir()``, en ms
memoria pico           RSS pico del proceso que la ejecuta, en bytes (abajo)
=====================  ==========================================================

La robustez ante ruido no es de una corrida: se calcula entre niveles de ruido
en el Modulo 4. El tamaño del modelo es una cifra por algoritmo
(``Estrategia.tamano_modelo``).

OJO: La memoria se mide en una SEGUNDA PASADA, en un proceso aparte
---------------------------------------------------------------------
Metodo unico para las seis estrategias (decision del autor, 2026-09-29):
la corrida graba observaciones y acciones; despues se REPRODUCE la estrategia,
con la misma semilla y sin Gazebo, en un proceso Python NUEVO, y se toma su
RSS pico (``VmHWM``: la memoria fisica que el sistema operativo le llego a
asignar; ver :mod:`tesis_sim.medidor_memoria` por que no ``ru_maxrss``). La RSS ve todo: Python, NumPy y PyTorch por igual.

* **Se cuentan las librerias** que la estrategia importa (PyTorch incluido):
  la metrica mide el costo de desplegar el algoritmo, no solo sus datos. Por
  eso cada estrategia se importa bajo demanda (``REGISTRO`` guarda rutas, no
  clases): si se importaran todas juntas, el random walk pagaria por PyTorch.
* **Todas se evaluan en CPU.** En la GPU los pesos del DQN vivirian en la
  memoria de video, invisible para la RSS (y su ms/paso no seria comparable).
* **Por que en otra pasada.** Medir durante la corrida real mezclaria la
  memoria de la estrategia con la del ejecutor, el entorno y el puente ROS.
* **Por que en un programa aparte** (``python -m tesis_sim.medidor_memoria``,
  no ``multiprocessing``): un proceso bifurcado heredaria la memoria del padre,
  y uno ``spawn`` re-importaria el programa que lo llamo (con ROS 2, si es un
  script sobre Gazebo: 61 MB en vez de 35 para todas). La cifra tiene que
  depender solo de la estrategia.
* La base comun (interprete + NumPy + ``tesis_sim``, unos ~50-70 MB) la pagan
  todas por igual; las diferencias entre estrategias estan por encima de ella.

Subproducto: si la reproduccion no toma exactamente las mismas decisiones, la
estrategia no es reproducible y se lanza :class:`ErrorDeReproduccion`.
"""
from __future__ import annotations

import importlib
import json
import math
import pickle
import statistics
import subprocess
import sys
import time
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Sequence, Tuple

from .config import EstrategiaCfg
from .entorno import Accion, Observacion, UAVEnv
from .estrategia import Estrategia, VistaMapa, filtrar_observacion
from .semillas import ClaveCorrida, derivar

__all__ = [
    'Episodio',
    'ErrorDeReproduccion',
    'REGISTRO',
    'correr_episodio',
    'crear_estrategia',
    'medir_memoria',
    'reproducir',
]

#: Todas las estrategias implementadas: id de ``protocolo.yaml`` ->
#: ``'modulo:Clase'``. Rutas y no clases A PROPOSITO: cada estrategia se importa
#: recien cuando se la pide, de modo que el proceso que mide su memoria cargue
#: solo SUS librerias. Las inteligentes se agregan aqui a medida que se
#: implementen (E4).
REGISTRO: Dict[str, str] = {
    'lawnmower': 'tesis_sim.baselines:Lawnmower',
    'trayectoria_predefinida': 'tesis_sim.baselines:EspiralCuadrada',
    'random_walk': 'tesis_sim.baselines:RandomWalk',
    'polilla': 'tesis_sim.polilla:Polilla',
    # Variante B de la polilla: fuera de la matriz de protocolo.yaml; se
    # registra para poder medir su memoria igual que las demas.
    'polilla_surge': 'tesis_sim.polilla:PolillaSurge',
    # Necesita el modelo entrenado de cada mapa en
    # resultados/dqn/mapa_N/modelo_final.pt (scripts/entrenar_dqn.py).
    'dqn': 'tesis_sim.dqn_estrategia:EstrategiaDQN',
    'kld_clustering': 'tesis_sim.kld:KLDClustering',
}


class ErrorDeReproduccion(RuntimeError):
    """La estrategia no repitio sus decisiones con la misma semilla."""


def crear_estrategia(cfg: EstrategiaCfg) -> Estrategia:
    """Instancia una estrategia con los ``parametros`` de su bloque del YAML."""
    try:
        ruta = REGISTRO[cfg.id]
    except KeyError:
        raise KeyError(
            f'la estrategia {cfg.id!r} esta en protocolo.yaml pero no '
            f'implementada. Implementadas: {sorted(REGISTRO)}') from None
    modulo, nombre = ruta.split(':')
    clase = getattr(importlib.import_module(modulo), nombre)
    if clase.usa_sensor != cfg.usa_sensor:
        raise ValueError(
            f'{cfg.id}: usa_sensor={clase.usa_sensor} en el codigo pero '
            f'{cfg.usa_sensor} en protocolo.yaml.')
    return clase(**cfg.params)


@dataclass
class Episodio:
    """Todo lo que deja una corrida."""

    clave: ClaveCorrida
    fuente: Tuple[float, float]
    #: Las observaciones TAL COMO LAS VIO la estrategia (ya filtradas), una
    #: por decision. Son las que usa la reproduccion para medir memoria.
    observaciones: List[Observacion] = field(default_factory=list)
    acciones: List[int] = field(default_factory=list)
    ns_por_decision: List[int] = field(default_factory=list)
    ns_reinicio: int = 0
    exito: bool = False
    truncado: bool = False
    t_loc: float = math.nan
    t_final: float = 0.0
    estimacion: Optional[Tuple[float, float]] = None
    #: True si ``estimacion`` la dio la estrategia; False si es la posicion
    #: final por defecto.
    estimacion_propia: bool = False
    e_loc: float = math.nan
    #: ||s-sombrero - s*|| al terminar, exista o no convergencia. No es la
    #: Ec. 6 (que solo vale en las exitosas); se guarda para diagnostico.
    distancia_final: float = math.nan
    longitud: float = 0.0
    cobertura: float = 0.0
    memoria_pico: Optional[int] = None
    #: Salud de la planta, no metricas del algoritmo: pasos en que el UAV no
    #: alcanzo la celda destino dentro del limite (falla del entorno, no de la
    #: decision) y pasos bloqueados por borde u obstaculo.
    pasos_sin_llegar: int = 0
    pasos_bloqueados: int = 0
    #: Falla de PLANTA que invalida la corrida como medida del algoritmo
    #:: '' si no hubo; 'reset' si el UAV no quedo estable antes
    #: de empezar; 'geocerca' si se escapo a mas de UAVEnv.GEOCERCA m de Omega.
    falla_planta: str = ''
    #: Posicion (x, y) al final del ultimo paso. Con la inicial y las de
    #: ``observaciones`` completa los puntos donde se evaluo el exito (fin de
    #: cada paso): la sensibilidad a delta los necesita todos.
    posicion_final: Optional[Tuple[float, float]] = None
    registro_entorno: Dict[str, object] = field(default_factory=dict)

    @property
    def pasos(self) -> int:
        return len(self.acciones)

    @property
    def ms_por_paso(self) -> float:
        """Mediana del tiempo de decision. Mediana y no media: una sola pausa
        del recolector de basura o del planificador del SO no debe mover la
        metrica de toda la corrida."""
        if not self.ns_por_decision:
            return math.nan
        return statistics.median(self.ns_por_decision) / 1e6

    def metricas(self) -> Dict[str, object]:
        """Fila plana de metricas de la corrida."""
        return {
            'identificador': self.clave.identificador,
            'estrategia': self.clave.estrategia,
            'mapa_id': self.clave.mapa_id,
            'nivel_ruido_idx': self.clave.nivel_ruido_idx,
            'repeticion': self.clave.repeticion,
            'exito': self.exito,
            't_loc': self.t_loc,
            'e_loc': self.e_loc,
            'distancia_final': self.distancia_final,
            'estimacion_propia': self.estimacion_propia,
            'longitud': self.longitud,
            'cobertura': self.cobertura,
            'ms_por_paso': self.ms_por_paso,
            'memoria_pico_bytes': self.memoria_pico,
            'pasos': self.pasos,
            't_final': self.t_final,
            'pasos_sin_llegar': self.pasos_sin_llegar,
            'pasos_bloqueados': self.pasos_bloqueados,
            'falla_planta': self.falla_planta,
        }


def correr_episodio(env: UAVEnv, estrategia: Estrategia,
                    clave: ClaveCorrida) -> Episodio:
    """Corre una corrida completa hasta el exito o hasta agotar t_max."""
    if clave.estrategia != estrategia.id:
        raise ValueError(
            f'la clave es de {clave.estrategia!r} pero la estrategia es '
            f'{estrategia.id!r}: la semilla de algoritmo seria la de otra.')

    obs = env.reset(clave)
    mapa = VistaMapa.de_entorno(env, con_sensor=estrategia.usa_sensor)
    ep = Episodio(clave=clave, fuente=env.fuente)
    if not getattr(env, 'ultimo_reset_estable', True):
        ep.falla_planta = 'reset'

    t0 = time.perf_counter_ns()
    estrategia.reiniciar(mapa, env.semillas.rng('politica'))
    ep.ns_reinicio = time.perf_counter_ns() - t0

    # La restriccion (ii) de la propuesta es "existe t <= T_max con
    # d(p_t, s*) <= delta": t = 0 cuenta. Ocurre si el UAV nace dentro del
    # radio; se registra como exito sin pasos, igual para todas las
    # estrategias (la instancia no depende de la estrategia).
    terminado = (env.protocolo.corte_al_llegar
                 and math.dist(obs.posicion[:2], env.fuente) <= env.protocolo.delta)
    truncado = False
    while not (terminado or truncado):
        vista = filtrar_observacion(obs, estrategia.usa_sensor)
        t0 = time.perf_counter_ns()
        accion = Accion(estrategia.decidir(vista))
        ep.ns_por_decision.append(time.perf_counter_ns() - t0)
        ep.observaciones.append(vista)
        ep.acciones.append(int(accion))

        resultado = env.step(accion)
        obs = resultado.observacion
        if resultado.info.get('bloqueado'):
            ep.pasos_bloqueados += 1
        elif resultado.info.get('llego') is False:
            ep.pasos_sin_llegar += 1
        if resultado.info.get('falla_planta'):
            ep.falla_planta = str(resultado.info['falla_planta'])
        terminado, truncado = resultado.terminado, resultado.truncado

    ep.exito = terminado
    ep.truncado = truncado
    ep.t_final = obs.t
    ep.t_loc = obs.t if terminado else math.nan
    ep.posicion_final = tuple(obs.posicion[:2])

    propia = estrategia.estimar_fuente()
    ep.estimacion_propia = propia is not None
    ep.estimacion = tuple(propia) if propia is not None else obs.posicion[:2]
    ep.distancia_final = math.dist(ep.estimacion, env.fuente)
    ep.e_loc = ep.distancia_final if terminado else math.nan

    trayectoria = [_xy_inicial(ep, env)] + [(x, y) for _, x, y, _ in env.trayectoria]
    ep.longitud = sum(math.dist(a, b) for a, b in zip(trayectoria, trayectoria[1:]))
    ep.cobertura = cobertura(trayectoria, mapa)
    ep.registro_entorno = env.como_registro()
    return ep


def _xy_inicial(ep: Episodio, env: UAVEnv) -> Tuple[float, float]:
    """Posicion al comenzar la corrida (antes del primer paso)."""
    if ep.observaciones:
        return tuple(ep.observaciones[0].posicion[:2])
    return tuple(env.piloto.pose()[:2])


def cobertura(trayectoria: List[Tuple[float, float]], mapa: VistaMapa) -> float:
    """Ec. 8: fraccion de celdas LIBRES por las que paso la trayectoria.

    Se cuenta sobre la trayectoria fisica (muestreada en cada periodo de
    control, ~0,2 m entre puntos a 2 m/s), no sobre las celdas de destino: un
    UAV que cruza una celda la muestrea aunque no se detenga en ella.
    """
    libres = int((~mapa.ocupada).sum())
    visitadas = set()
    for p in trayectoria:
        if mapa.dominio.contiene(p):
            celda = mapa.dominio.celda_de(p)
            if mapa.celda_libre(celda):
                visitadas.add(celda)
    return len(visitadas) / libres


def reproducir(estrategia: Estrategia, clave: ClaveCorrida,
               observaciones: Sequence[Observacion], acciones: Sequence[int],
               mapa: VistaMapa, semilla_maestra: int) -> None:
    """Repite la corrida con la misma semilla y exige las mismas decisiones.

    Lanza :class:`ErrorDeReproduccion` si alguna difiere: la estrategia usa
    aleatoriedad fuera de su ``rng`` o depende de estado global.
    """
    estrategia.reiniciar(mapa, derivar(semilla_maestra, clave).rng('politica'))
    for k, (obs, accion) in enumerate(zip(observaciones, acciones)):
        repetida = int(estrategia.decidir(obs))
        if repetida != accion:
            raise ErrorDeReproduccion(
                f'{clave.identificador}: en la decision {k} la reproduccion '
                f'eligio {Accion(repetida).name} y la corrida original '
                f'{Accion(accion).name}. La estrategia usa aleatoriedad fuera '
                'de su rng o depende de estado global.')


def medir_memoria(cfg: EstrategiaCfg, ep: Episodio, mapa: VistaMapa,
                  semilla_maestra: int, *, espera_max: float = 600.0) -> int:
    """RSS pico (bytes) de la estrategia, reproducida en un proceso nuevo.

    El hijo es ``python -m tesis_sim.medidor_memoria``, un programa aparte que
    recibe los datos por la entrada estandar: asi la cifra no depende de que
    haya importado quien llama (ver ese modulo). Devuelve los bytes y ademas
    los deja en ``ep.memoria_pico``.
    """
    datos = pickle.dumps((cfg, ep.clave, list(ep.observaciones),
                          list(ep.acciones), mapa, semilla_maestra), protocol=4)
    try:
        hijo = subprocess.run(
            [sys.executable, '-m', 'tesis_sim.medidor_memoria'],
            input=datos, capture_output=True, timeout=espera_max)
    except subprocess.TimeoutExpired:
        raise RuntimeError(
            f'la medicion de memoria de {cfg.id} supero {espera_max} s.') from None
    lineas = hijo.stdout.decode().strip().splitlines()
    if hijo.returncode != 0 or not lineas:
        raise RuntimeError(
            f'el proceso que mide la memoria de {cfg.id} fallo (codigo '
            f'{hijo.returncode}): {hijo.stderr.decode()[-500:]}')
    respuesta = json.loads(lineas[-1])
    if respuesta['tipo'] == 'reproduccion':
        raise ErrorDeReproduccion(respuesta['mensaje'])
    if respuesta['tipo'] != 'ok':
        raise RuntimeError(
            f'la medicion de memoria de {cfg.id} fallo: {respuesta["mensaje"]}')
    ep.memoria_pico = int(respuesta['rss'])
    return ep.memoria_pico
