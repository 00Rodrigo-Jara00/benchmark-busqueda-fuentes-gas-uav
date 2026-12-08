"""Tamano del modelo de cada estrategia (plan de E7, decision 8b + enmienda 2).

La tabla de E6 no guarda el tamano del modelo, asi que se calcula aparte, sin
usar ningun resultado de E6, con la definicion del Modulo 2:
``Estrategia.tamano_modelo()`` = bytes de ``pickle.dumps(estado_modelo())``.

* DQN: pesos de la red cargada (fijos; ademas se informa el tamano del archivo
  ``modelo_final.pt``, elegido como referencia).
* KLD: su modelo (mapa + muestras) CRECE durante la corrida. Se informa una
  COTA: el estado tras integrar ``muestras_max`` lecturas en el centro del
  mapa, donde cada lectura toca el maximo de celdas (disco completo de r_co).
* Polilla y baselines: el estado al FINAL de una corrida de prueba (fase
  piloto, nivel 0, repeticion 0, PilotoIdeal, sin Gazebo): el plan de ruta se
  arma en la primera decision, asi que medirlo tras ``reiniciar`` daria un
  plan vacio. Varia poco entre corridas; declarado.
"""

from __future__ import annotations

import dataclasses
import os
from typing import Dict

import numpy as np

from tesis_sim.config import Protocolo, cargar_escenario
from tesis_sim.entorno import UAVEnv
from tesis_sim.episodio import correr_episodio, crear_estrategia
from tesis_sim.estrategia import VistaMapa
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.semillas import ClaveCorrida


def _cfg_absoluta(cfg, raiz: str):
    params = dict(cfg.parametros)
    d = params.get('directorio_modelos')
    if d is not None and not os.path.isabs(str(d)):
        params['directorio_modelos'] = os.path.join(raiz, str(d))
        return dataclasses.replace(cfg, parametros=tuple(params.items()))
    return cfg


def entorno_ideal(nombre_mapa: str, comun, protocolo: Protocolo) -> UAVEnv:
    escenario = cargar_escenario(nombre_mapa, comun)
    piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                         comun.uav.velocidad_max_vertical)
    return UAVEnv(escenario, comun, protocolo, piloto)


def vista_de_mapa(nombre_mapa: str, comun, protocolo: Protocolo) -> VistaMapa:
    env = entorno_ideal(nombre_mapa, comun, protocolo)
    escenario = env.escenario
    # Fase 'piloto': solo se necesita la geometria del mapa (es la misma en
    # todas las instancias); no se toca ninguna instancia de la formal.
    env.reset(ClaveCorrida('lawnmower', int(escenario.id), 0, 0, 'piloto'))
    return VistaMapa.de_entorno(env)


def llenar_kld_hasta_la_cota(estrategia, muestras: int) -> None:
    """Integra `muestras` lecturas en el centro del mapa (cota superior)."""
    k = estrategia.kernel
    nx, ny = k.forma
    x, y = float(k.cx[nx // 2, ny // 2]), float(k.cy[nx // 2, ny // 2])
    for i in range(muestras):
        k.agregar(x, y, r=float(i % 7))


def tamanos_modelo(protocolo: Protocolo, comun, raiz: str) -> Dict[str, Dict[str, object]]:
    """{estrategia: {'por_mapa': {mapa_id: bytes}, 'tipo': ..., ...}}."""
    salida: Dict[str, Dict[str, object]] = {}
    vistas = {}
    nombres = {}
    for nombre in protocolo.mapas:
        v = vista_de_mapa(nombre, comun, protocolo)
        vistas[v.mapa_id] = v
        nombres[v.mapa_id] = nombre
    for cfg in protocolo.estrategias:
        cfg = _cfg_absoluta(cfg, raiz)
        por_mapa = {}
        archivo = {}
        for mapa_id, vista in vistas.items():
            e = crear_estrategia(cfg)
            if cfg.id in ('dqn', 'kld_clustering'):
                e.reiniciar(vista, np.random.default_rng(0))
                if cfg.id == 'kld_clustering':
                    llenar_kld_hasta_la_cota(e, protocolo.muestras_max)
            else:
                env = entorno_ideal(nombres[mapa_id], comun, protocolo)
                correr_episodio(env, e, ClaveCorrida(cfg.id, mapa_id, 0, 0, 'piloto'))
            por_mapa[mapa_id] = int(e.tamano_modelo())
            if cfg.id == 'dqn':
                ruta = os.path.join(dict(cfg.parametros)['directorio_modelos'],
                                    f'mapa_{mapa_id}', 'modelo_final.pt')
                archivo[mapa_id] = os.path.getsize(ruta)
        tipo = {'dqn': 'pesos de la red', 'kld_clustering': 'cota (muestras_max en el centro)'}
        salida[cfg.id] = {'por_mapa': por_mapa,
                          'tipo': tipo.get(cfg.id, 'final de una corrida de prueba (piloto, ideal)'),
                          **({'archivo_pt': archivo} if archivo else {})}
    return salida
