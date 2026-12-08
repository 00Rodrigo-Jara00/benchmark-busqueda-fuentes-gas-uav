"""Tablas SINTETICAS con la estructura exacta de la formal de E6 (decision 12e).

Sirven para probar el analisis de punta a punta SIN mirar los datos reales:
mismas corridas (los identificadores salen de la matriz del protocolo), mismas
columnas, y una "verdad" plantada que el analisis debe recuperar.

Modelo: cada instancia (mapa, nivel, rep) tiene una dificultad latente g; el
exito de la estrategia e es  Phi(rho*g + sqrt(1-rho^2)*eps) < p_e,nivel , con
eps propio de cada corrida. rho controla cuanto se parecen los algoritmos en
la misma instancia (pareo). Las fallidas duran t_max + algo, como en la real.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.stats import norm

from tesis_sim.config import Protocolo
from tesis_sim.matriz import enumerar, enumerar_sin_corte


@dataclass
class Verdad:
    """Probabilidad de exito por (estrategia, nivel de ruido); faltantes = 0,3."""
    exito: Dict[Tuple[str, int], float] = field(default_factory=dict)
    #: Probabilidad de que la gemela con downwash cambie su exito.
    efecto_downwash: Dict[str, float] = field(default_factory=dict)
    rho: float = 0.5
    #: Fraccion de las exitosas con 3 m que tambien llegan a 2 m (sin corte).
    llegan_a_2m: float = 0.7
    #: Cambios del downwash en AMBOS sentidos con efecto neto cero: con tasa r,
    #: exito -> fallo con prob. q (1 - r) y fallo -> exito con prob. q r.
    downwash_simetrico: Dict[str, float] = field(default_factory=dict)

    def p(self, estrategia: str, nivel: int) -> float:
        return self.exito.get((estrategia, nivel), 0.3)


MS = {'dqn': 1.0, 'kld_clustering': 2.3}
#: Estrategias con estimador propio de la fuente (las demas: s^ = posicion final).
ESTIMAN = {'kld_clustering'}
MEM_MB = {'dqn': 397.0, 'kld_clustering': 40.0}


def _semilla_escenario(mapa: int, nivel: int, rep: int) -> str:
    return hashlib.md5(f'{mapa}-{nivel}-{rep}'.encode()).hexdigest()


def generar(protocolo: Protocolo, entorno, verdad: Verdad, semilla: int = 0,
            fase: str = 'formal', sin_corte: bool = False) -> List[Dict[str, object]]:
    """Filas (ya convertidas, como las de :func:`analisis_e7.leer_tabla`).

    Con la misma semilla, la tabla sin corte es la gemela exacta de la formal:
    mismo exito con 3 m, y d_min <= 2 en una fraccion de las exitosas.
    """
    rng = np.random.default_rng(semilla)
    # Generador aparte para e_loc: no altera la secuencia del principal.
    rng_eloc = np.random.default_rng(semilla + 7919)
    corridas = enumerar(protocolo, fase, entorno)
    t_max = protocolo.t_max
    latente: Dict[Tuple[int, int, int], float] = {}
    filas = []
    principales: Dict[Tuple, Dict[str, object]] = {}
    for c in corridas:
        k = c.clave
        mapa, nivel = k.mapa_id, k.nivel_ruido_idx
        inst = (mapa, nivel, k.repeticion)
        if inst not in latente:
            latente[inst] = rng.standard_normal()
        e = k.estrategia
        z = verdad.rho * latente[inst] + math.sqrt(1 - verdad.rho ** 2) * rng.standard_normal()
        exito = bool(norm.cdf(z) < verdad.p(e, nivel))
        if c.downwash:
            base = principales[(mapa, nivel, k.repeticion, e)]
            exito = base['exito']
            if rng.random() < verdad.efecto_downwash.get(e, 0.0):
                exito = not exito
            q = verdad.downwash_simetrico.get(e, 0.0)
            if q > 0:
                r = verdad.p(e, nivel)
                if rng.random() < (q * (1 - r) if exito else q * r):
                    exito = not exito
        t_loc = float(rng.integers(15, int(t_max) + 1)) if exito else math.nan
        d_min = float(rng.uniform(0.5, 3.0)) if exito else float(rng.uniform(3.01, 30.0))
        fila = {
            'identificador': c.identificador, 'estrategia': e, 'mapa_id': mapa,
            'nivel_ruido_idx': nivel, 'repeticion': k.repeticion, 'exito': exito,
            't_loc': t_loc, 'fase': fase,
            'subexperimento': 'downwash' if c.downwash else 'principal',
            'downwash': c.downwash, 'multiplicador_ruido': c.multiplicador_ruido,
            'delta': protocolo.delta, 't_max': t_max,
            't_final': t_loc if exito else t_max + float(rng.uniform(0, 9)),
            'semilla_escenario': _semilla_escenario(*inst), 'falla_planta': '',
            'reset_estable': True, 'esperas_agotadas': 0,
            'ms_por_paso': MS.get(e, 0.05) * float(rng.uniform(0.9, 1.1)),
            'memoria_pico_bytes': int(MEM_MB.get(e, 31.3) * 2 ** 20 * rng.uniform(0.995, 1.005)),
            'exito_4m': exito or bool(rng.random() < 0.1),
            'exito_5m': exito or bool(rng.random() < 0.2),
            # Las exitosas se cortan antes: mas cortas (la trampa del plan, A6).
            'longitud': float(rng.uniform(100, 500)) * (0.6 if exito else 1.0),
            'cobertura': float(rng.uniform(0, 0.3)),
            'd_min': d_min,
            'estimacion_propia': e in ESTIMAN,
            # e_loc solo en las exitosas; sin estimador = posicion final (<= delta).
            'e_loc': ((float(rng_eloc.uniform(0.5, 40.0)) if e in ESTIMAN else d_min)
                      if exito else math.nan),
        }
        fila['exito_5m'] = fila['exito_5m'] or fila['exito_4m']
        if not c.downwash:
            principales[(mapa, nivel, k.repeticion, e)] = fila
        filas.append((c.clave, fila))
    if not sin_corte:
        return [f for _, f in filas]
    # Gemela sin corte de la matriz principal (misma semilla => mismo exito a 3 m).
    ids_sc = {c.clave: c.identificador for c in enumerar_sin_corte(protocolo, fase, entorno)}
    salida = []
    for clave, f in filas:
        if f['downwash']:
            continue
        g = dict(f)
        g['identificador'] = ids_sc[clave]
        g['subexperimento'] = 'sin_corte'
        if f['exito']:
            g['d_min'] = (float(rng.uniform(0.3, 2.0)) if rng.random() < verdad.llegan_a_2m
                          else float(rng.uniform(2.01, 3.0)))
        g['t_final'] = t_max + float(rng.uniform(0, 9))
        salida.append(g)
    return salida
