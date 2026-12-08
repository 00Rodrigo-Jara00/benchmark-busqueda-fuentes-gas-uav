"""Simulaciones del plan de E7: cobertura y error tipo I (decision 12d).

Despues servira tambien para la potencia (decision 13). Sin datos reales.

Parte A — Tango, EXACTO. p, IC y TOST dependen solo de (b, c, n); con n pares,
(b, c, resto) es multinomial(n; p10, p01, 1 - p10 - p01). Sumando sobre las
(n+1)(n+2)/2 tablas se obtiene la probabilidad exacta de cualquier evento: no
hay error de simulacion.

Parte B — bootstrap percentil de la robustez, SIMULADO con la estructura de la
formal (2 niveles independientes, 3 algoritmos pareados por instancia, 3 mapas
x 30). El remuestreo esta vectorizado: remuestrear las filas de un estrato con
reposicion equivale a sortear, con una multinomial, cuantas veces sale cada
PATRON de fila distinto (a lo sumo 2^A). Misma distribucion que
:func:`analisis.bootstrap_estratificado`, cientos de veces mas rapido.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Dict, List, Sequence, Tuple

import numpy as np
from scipy.special import gammaln, xlogy
from scipy.stats import norm

from tesis_sim import analisis as st


# --------------------------------------------------------------------------
# Parte A: Tango exacto
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class TablasTango:
    """Resultados de Tango para TODAS las tablas con n pares."""
    n: int
    b: np.ndarray
    c: np.ndarray
    lo95: np.ndarray
    hi95: np.ndarray
    p: np.ndarray          # Tango en d = 0 (= McNemar asintotico)
    p_tost: np.ndarray     # max de los unilaterales en -margen y +margen
    p_exacto: np.ndarray   # McNemar exacto
    margen: float


def tablas_tango(n: int = 90, margen: float = 0.15) -> TablasTango:
    bs, cs, lo, hi, p, pt, pe = [], [], [], [], [], [], []
    for b in range(n + 1):
        for c in range(n + 1 - b):
            ic = st.tango_ic(b, c, n, 0.95)
            bs.append(b)
            cs.append(c)
            lo.append(ic[0])
            hi.append(ic[1])
            p.append(st.tango_p(b, c, n))
            pt.append(st.tango_tost(b, c, n, margen))
            pe.append(st.mcnemar_exacto(b, c))
    a = np.asarray
    return TablasTango(n, a(bs), a(cs), a(lo), a(hi), a(p), a(pt), a(pe), margen)


def prob_tablas(t: TablasTango, p10: float, p01: float) -> np.ndarray:
    """P(b, c) para cada tabla de `t` (multinomial; admite p01 = 0 o p10 = 0)."""
    if p10 < 0 or p01 < 0 or p10 + p01 > 1 + 1e-12:
        raise ValueError('probabilidades de celda imposibles')
    resto = max(0.0, 1.0 - p10 - p01)
    k = t.n - t.b - t.c
    logp = (gammaln(t.n + 1) - gammaln(t.b + 1) - gammaln(t.c + 1) - gammaln(k + 1)
            + xlogy(t.b, p10) + xlogy(t.c, p01) + xlogy(k, resto))
    return np.exp(logp)


def _celdas(psi: float, delta: float) -> Tuple[float, float]:
    if abs(delta) > psi + 1e-12:
        raise ValueError('|delta| no puede superar a psi')
    return max(0.0, (psi + delta) / 2.0), max(0.0, (psi - delta) / 2.0)


def cobertura_tango(t: TablasTango, psi: float, delta: float) -> float:
    """P(lo95 <= delta <= hi95) con p10 + p01 = psi y p10 - p01 = delta."""
    pr = prob_tablas(t, *_celdas(psi, delta))
    dentro = (t.lo95 <= delta + 1e-12) & (delta - 1e-12 <= t.hi95)
    return float(np.sum(pr[dentro]))


def prob_rechazo(t: TablasTango, psi: float, delta: float, cual: str,
                 alfa: float = 0.05) -> float:
    """P(p < alfa) para 'tango', 'exacto' o 'tost'."""
    p = {'tango': t.p, 'exacto': t.p_exacto, 'tost': t.p_tost}[cual]
    return float(np.sum(prob_tablas(t, *_celdas(psi, delta))[p < alfa]))


def rejilla_tango(t: TablasTango, psi_min: float = 0.02, psi_max: float = 0.80,
                  paso_psi: float = 0.02, delta_max: float = 0.40,
                  paso_delta: float = 0.01, region_psi: float = 0.10) -> List[Dict]:
    """Filas (psi, delta, cobertura, region) de la rejilla registrada."""
    filas = []
    for i in range(int(round((psi_max - psi_min) / paso_psi)) + 1):
        psi = round(psi_min + i * paso_psi, 10)
        tope = min(psi, delta_max)
        m = int(math.floor(tope / paso_delta + 1e-9))
        for j in range(-m, m + 1):
            delta = round(j * paso_delta, 10)
            filas.append({'psi': psi, 'delta': delta,
                          'cobertura': cobertura_tango(t, psi, delta),
                          'confirmatoria': psi >= region_psi - 1e-12})
    return filas


# --------------------------------------------------------------------------
# Parte B: bootstrap de la robustez
# --------------------------------------------------------------------------


EFECTO_MAPA = (-0.10, 0.0, 0.10)


def tasas_por_mapa(p_medias: Sequence[float], efectos=EFECTO_MAPA,
                   tope=(0.02, 0.98)) -> np.ndarray:
    """(mapas x algoritmos): tasa media + efecto del mapa, con tope."""
    p = np.asarray(p_medias, dtype=float)[None, :] + np.asarray(efectos)[:, None]
    return np.clip(p, *tope)


def generar_nivel(rng: np.random.Generator, p_mapa: np.ndarray, rho: float,
                  n_por_mapa: int = 30) -> Tuple[np.ndarray, np.ndarray]:
    """(instancias x algoritmos) de 0/1 y el estrato de cada fila.

    Exito_a = Phi(rho g + sqrt(1 - rho^2) e_a) < p_a: marginal exacta p_a, con
    g comun a los algoritmos de la instancia (el pareo).
    """
    n_mapas, n_alg = p_mapa.shape
    filas, estr = [], []
    for m in range(n_mapas):
        g = rng.standard_normal((n_por_mapa, 1))
        z = rho * g + math.sqrt(1 - rho ** 2) * rng.standard_normal((n_por_mapa, n_alg))
        filas.append((norm.cdf(z) < p_mapa[m][None, :]).astype(np.int8))
        estr.append(np.full(n_por_mapa, m + 1))
    return np.vstack(filas), np.concatenate(estr)


def tasas_bootstrap(grupos: Sequence[st.Grupo], n_remuestreos: int,
                    rng: np.random.Generator) -> List[np.ndarray]:
    """Por grupo, (B x algoritmos) de tasas de exito remuestreadas.

    Igual en distribucion a remuestrear filas dentro de cada estrato.
    """
    salida = []
    for g in grupos:
        datos = np.asarray(g.datos)
        estr = np.asarray(g.estratos)
        exitos = np.zeros((n_remuestreos, datos.shape[1]))
        for e in np.unique(estr):
            bloque = datos[estr == e]
            patrones, cuenta = np.unique(bloque, axis=0, return_counts=True)
            n_s = bloque.shape[0]
            veces = rng.multinomial(n_s, cuenta / n_s, size=n_remuestreos)
            exitos += veces @ patrones
        salida.append(exitos / datos.shape[0])
    return salida


def caidas_desde_tasas(p1: np.ndarray, pk: np.ndarray) -> np.ndarray:
    """Version vectorizada (filas = remuestreos) de :func:`analisis.caidas`:
    columnas [absoluta (A), relativa (A), dif. absoluta (pares), dif. relativa
    (pares)], el mismo orden que usa analisis_e7."""
    p1 = np.atleast_2d(p1).astype(float)
    pk = np.atleast_2d(pk).astype(float)
    absoluta = p1 - pk
    with np.errstate(divide='ignore', invalid='ignore'):
        relativa = np.where(p1 > 0, absoluta / np.where(p1 > 0, p1, 1.0), np.nan)
    pares = list(combinations(range(p1.shape[1]), 2))
    da = np.stack([absoluta[:, i] - absoluta[:, j] for i, j in pares], axis=1)
    dr = np.stack([relativa[:, i] - relativa[:, j] for i, j in pares], axis=1)
    return np.hstack([absoluta, relativa, da, dr])


def nombres_caidas(algoritmos: Sequence[str]) -> List[str]:
    pares = [f'{a}-{b}' for a, b in combinations(algoritmos, 2)]
    return ([f'absoluta {a}' for a in algoritmos] + [f'relativa {a}' for a in algoritmos]
            + [f'dif_absoluta {p}' for p in pares] + [f'dif_relativa {p}' for p in pares])


@dataclass(frozen=True)
class EscenarioRobustez:
    nombre: str
    p_nominal: Tuple[float, ...]
    caida: Tuple[float, ...]
    rho: float

    def tasas(self) -> Tuple[np.ndarray, np.ndarray]:
        p1 = tasas_por_mapa(self.p_nominal)
        pk = tasas_por_mapa(np.asarray(self.p_nominal) - np.asarray(self.caida))
        return p1, pk

    def verdad(self) -> np.ndarray:
        """Caidas verdaderas con las tasas medias sobre los mapas (pesos iguales)."""
        p1, pk = self.tasas()
        return caidas_desde_tasas(p1.mean(axis=0), pk.mean(axis=0))[0]


#: Escenarios registrados ANTES de correr.
ESCENARIOS_ROBUSTEZ = (
    EscenarioRobustez('S1 nulo', (0.30, 0.30, 0.30), (0.0, 0.0, 0.0), 0.5),
    EscenarioRobustez('S2 mixto', (0.50, 0.30, 0.15), (0.20, 0.0, 0.05), 0.5),
    EscenarioRobustez('S3 mixto, pareo alto', (0.50, 0.30, 0.15), (0.20, 0.0, 0.05), 0.8),
    EscenarioRobustez('S4 tasas bajas', (0.15, 0.10, 0.20), (0.10, 0.05, 0.0), 0.3),
    EscenarioRobustez('S5 tasas altas', (0.70, 0.60, 0.50), (0.30, 0.10, 0.0), 0.5),
)


def cobertura_bootstrap(esc: EscenarioRobustez, n_replicas: int, n_remuestreos: int,
                        semilla: int, confianza: float = 0.95) -> Dict[str, np.ndarray]:
    """Fraccion de replicas cuyo IC percentil contiene la caida verdadera.

    Devuelve 'cobertura' (por cantidad), 'verdad', 'replicas_con_nan' (replicas
    en que algun remuestreo dio p1 = 0) y 'replicas_validas' por cantidad.
    """
    rng = np.random.default_rng(semilla)
    p1_mapa, pk_mapa = esc.tasas()
    verdad = esc.verdad()
    aciertos = np.zeros(verdad.size)
    validas = np.zeros(verdad.size)
    con_nan = 0
    for _ in range(n_replicas):
        d1, estr1 = generar_nivel(rng, p1_mapa, esc.rho)
        dk, estrk = generar_nivel(rng, pk_mapa, esc.rho)
        t1, tk = tasas_bootstrap([st.Grupo(d1, estr1), st.Grupo(dk, estrk)],
                                 n_remuestreos, rng)
        boot = caidas_desde_tasas(t1, tk)
        hubo_nan = False
        for j in range(verdad.size):
            col = boot[:, j]
            if np.isnan(col).any():
                hubo_nan = True
            if np.isnan(col).all():
                continue
            lo, hi = st.ic_percentil(col, confianza)
            validas[j] += 1
            aciertos[j] += (lo - 1e-12 <= verdad[j] <= hi + 1e-12)
        con_nan += hubo_nan
    return {'cobertura': aciertos / np.maximum(validas, 1), 'verdad': verdad,
            'replicas_con_nan': con_nan, 'replicas_validas': validas}


# --------------------------------------------------------------------------
# Potencia
# --------------------------------------------------------------------------


def p_bootstrap_columnas(boot: np.ndarray, nulo: float = 0.0) -> np.ndarray:
    """:func:`analisis.p_bootstrap` aplicado a cada columna (ignora NaN)."""
    b = np.asarray(boot, dtype=float)
    validos = (~np.isnan(b)).sum(axis=0)
    menor = np.sum(b <= nulo, axis=0)
    mayor = np.sum(b >= nulo, axis=0)
    with np.errstate(divide='ignore', invalid='ignore'):
        return np.minimum(1.0, 2.0 * np.minimum(menor, mayor) / validos)


def dmd(deltas: Sequence[float], potencias: Sequence[float], objetivo: float = 0.80):
    """Diferencia minima detectable: el menor delta con potencia >= objetivo
    (None si ninguno lo alcanza)."""
    for d, p in zip(deltas, potencias):
        if p >= objetivo - 1e-12:
            return float(d)
    return None


def curva_tango(t: TablasTango, psi: float, alfa: float, cual: str = 'tango',
                delta_max: float = 0.40, paso: float = 0.01) -> Tuple[List[float], List[float]]:
    """Potencia exacta P(p < alfa) para delta = 0, paso, ..., min(psi, delta_max)."""
    m = int(math.floor(min(psi, delta_max) / paso + 1e-9))
    deltas = [round(j * paso, 10) for j in range(m + 1)]
    return deltas, [prob_rechazo(t, psi, d, cual, alfa) for d in deltas]


def potencia_robustez(p1_media: float, caida: float, rho: float, n_replicas: int,
                      n_remuestreos: int, semilla, alfas: Sequence[float]) -> Dict[str, object]:
    """Dos algoritmos con la misma tasa x1; A cae `caida` (nominal), B no cae.

    Devuelve la caida verdadera de A, la diferencia verdadera A - B y la
    fraccion de replicas con p bootstrap < alfa para (a) la caida de A y (b) la
    diferencia de caidas, para cada alfa.
    """
    esc = EscenarioRobustez('potencia', (p1_media, p1_media), (caida, 0.0), rho)
    p1_mapa, pk_mapa = esc.tasas()
    verdad = esc.verdad()           # [abs A, abs B, rel A, rel B, dif_abs, dif_rel]
    rng = np.random.default_rng(semilla)
    alfas = np.asarray(alfas, dtype=float)
    rech_a = np.zeros(alfas.size)
    rech_b = np.zeros(alfas.size)
    for _ in range(n_replicas):
        d1, e1 = generar_nivel(rng, p1_mapa, rho)
        dk, ek = generar_nivel(rng, pk_mapa, rho)
        t1, tk = tasas_bootstrap([st.Grupo(d1, e1), st.Grupo(dk, ek)], n_remuestreos, rng)
        boot = caidas_desde_tasas(t1, tk)
        p = p_bootstrap_columnas(boot[:, [0, 4]])
        rech_a += p[0] < alfas
        rech_b += p[1] < alfas
    return {'verdad_a': float(verdad[0]), 'verdad_b': float(verdad[4]),
            'potencia_a': (rech_a / n_replicas).tolist(),
            'potencia_b': (rech_b / n_replicas).tolist(), 'alfas': alfas.tolist()}
