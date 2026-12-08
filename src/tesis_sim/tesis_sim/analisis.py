"""Nucleo estadistico del analisis de E7 (Modulo 4).

Implementa, como funciones puras sin E/S, los metodos que fija el plan
registrado `docs/plan_analisis_e7.md`. Cada funcion
cita la decision del plan que la sostiene.

Convenciones
------------
* Exito pareado de dos algoritmos A y B sobre las mismas n instancias:
      b = instancias donde A acierta y B falla
      c = instancias donde A falla y B acierta
  La diferencia de tasas es  d = p_A - p_B = (b - c) / n.  Las instancias
  concordantes solo entran a traves de n.
* Todo valor p es bilateral salvo los unilaterales de la equivalencia (TOST).
* Nada aqui lee archivos ni conoce el protocolo: eso lo hace el script del
  analisis. Asi cada funcion se verifica aislada (decision 12).
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from itertools import combinations
from typing import Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
from scipy.optimize import brentq
from scipy.stats import binomtest, chi2, norm

# --------------------------------------------------------------------------
# Tablas pareadas
# --------------------------------------------------------------------------


def discordantes(exito_a: Sequence[bool], exito_b: Sequence[bool]) -> Tuple[int, int, int]:
    """(b, c, n) de dos vectores de exito pareados por instancia."""
    a = np.asarray(exito_a, dtype=bool)
    b_ = np.asarray(exito_b, dtype=bool)
    if a.shape != b_.shape or a.ndim != 1:
        raise ValueError('los vectores deben ser 1D y del mismo largo (pareados)')
    return int(np.sum(a & ~b_)), int(np.sum(~a & b_)), int(a.size)


# --------------------------------------------------------------------------
# McNemar exacto (decision 2: solo como verificacion en el anexo)
# --------------------------------------------------------------------------


def mcnemar_exacto(b: int, c: int) -> float:
    """p bilateral exacto (binomial con p = 1/2 sobre los b + c discordantes)."""
    if b + c == 0:
        return 1.0
    return float(binomtest(min(b, c), b + c, 0.5).pvalue)


# --------------------------------------------------------------------------
# Tango (1998): score pareado (decision 2)
# --------------------------------------------------------------------------


def _q_restringido(b: int, c: int, n: int, d: float) -> float:
    """Estimador de maxima verosimilitud de p_21 (prob. de 'A falla, B acierta')
    restringido a p_A - p_B = d. Forma cerrada de Tango (1998)."""
    A = 2.0 * n
    B = -b - c + (2.0 * n - b + c) * d
    C = -c * d * (1.0 - d)
    disc = max(B * B - 4.0 * A * C, 0.0)
    return (-B + math.sqrt(disc)) / (2.0 * A)


def tango_z(b: int, c: int, n: int, d: float) -> float:
    """Estadistico score de Tango para H0: p_A - p_B = d.

    En d = 0 coincide exactamente con el McNemar asintotico sin correccion de
    continuidad: (b - c) / sqrt(b + c). Es decreciente en d, lo que permite
    invertirlo para el intervalo y usarlo en la equivalencia.
    """
    if n <= 0:
        raise ValueError('n debe ser positivo')
    if not 0 <= b + c <= n:
        raise ValueError('b + c debe estar entre 0 y n')
    q = _q_restringido(b, c, n, d)
    var = n * (2.0 * q + d * (1.0 - d))
    num = b - c - n * d
    if var <= 0.0:
        # Solo ocurre con b = c = 0 y d = 0 (sin discordantes): sin evidencia.
        if num == 0:
            return 0.0
        return math.copysign(math.inf, num)
    return num / math.sqrt(var)


def tango_p(b: int, c: int, n: int) -> float:
    """p bilateral de H0: p_A = p_B. Sin discordantes, p = 1 (decision 11d)."""
    if b + c == 0:
        return 1.0
    return float(2.0 * norm.sf(abs(tango_z(b, c, n, 0.0))))


_EPS_BORDE = 1e-12


def tango_ic(b: int, c: int, n: int, confianza: float = 0.95) -> Tuple[float, float]:
    """Intervalo de p_A - p_B por inversion del score de Tango.

    Contiene exactamente las diferencias d que la prueba bilateral al nivel
    1 - confianza NO rechaza, de modo que (salvo la tolerancia numerica)
    tango_p < 1 - confianza  <=>  el intervalo excluye el 0.
    """
    z = norm.ppf(0.5 + confianza / 2.0)
    est = (b - c) / n
    f = lambda d: tango_z(b, c, n, d)  # noqa: E731
    izq, der = -1.0 + _EPS_BORDE, 1.0 - _EPS_BORDE
    if f(izq) <= z:
        lo = -1.0
    else:
        lo = brentq(lambda d: f(d) - z, izq, est, xtol=1e-13, rtol=1e-13)
    if f(der) >= -z:
        hi = 1.0
    else:
        hi = brentq(lambda d: f(d) + z, est, der, xtol=1e-13, rtol=1e-13)
    return float(lo), float(hi)


def tango_tost(b: int, c: int, n: int, margen: float = 0.15) -> float:
    """p de equivalencia (TOST) con margen +-margen: el MAYOR de los dos
    unilaterales. p < alfa  <=>  el IC al (1 - 2 alfa) cae dentro de +-margen."""
    p_inf = norm.sf(tango_z(b, c, n, -margen))    # H0: d <= -margen
    p_sup = norm.cdf(tango_z(b, c, n, margen))    # H0: d >= +margen
    return float(max(p_inf, p_sup))


# --------------------------------------------------------------------------
# Cochran Q (decision 1)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoCochran:
    q: float
    gl: int
    p: float
    n_concordantes: int   # instancias donde todos aciertan o todos fallan


def cochran_q(exitos: np.ndarray) -> ResultadoCochran:
    """Cochran Q sobre una matriz (instancias x algoritmos) de 0/1.

    Las filas concordantes no aportan (por definicion de la prueba); se
    informan aparte (decision 11d). Si todas lo son, Q no esta definida y se
    devuelve p = 1.
    """
    x = np.asarray(exitos, dtype=float)
    if x.ndim != 2 or x.shape[1] < 2:
        raise ValueError('se espera una matriz instancias x algoritmos (>= 2)')
    k = x.shape[1]
    filas = x.sum(axis=1)
    cols = x.sum(axis=0)
    total = filas.sum()
    concordantes = int(np.sum((filas == 0) | (filas == k)))
    den = k * total - np.sum(filas ** 2)
    if den == 0:
        return ResultadoCochran(0.0, k - 1, 1.0, concordantes)
    q = (k - 1) * (k * np.sum(cols ** 2) - total ** 2) / den
    return ResultadoCochran(float(q), k - 1, float(chi2.sf(q, k - 1)), concordantes)


# --------------------------------------------------------------------------
# Wilcoxon de rangos con signo, metodo de Pratt (decisiones 4b y 11a-b)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class ResultadoWilcoxon:
    z: float      # positivo  <=>  x tiende a ser MAYOR que y
    p: float
    r: float      # z / sqrt(N), N = total de pares, empates incluidos
    n_pares: int
    n_ceros: int


def _rangos_promedio(v: np.ndarray) -> np.ndarray:
    """Rangos 1..n con empates promediados (implementacion propia)."""
    orden = np.argsort(v, kind='mergesort')
    ordenados = v[orden]
    rangos = np.empty(v.size, dtype=float)
    i = 0
    while i < v.size:
        j = i
        while j + 1 < v.size and ordenados[j + 1] == ordenados[i]:
            j += 1
        rangos[orden[i:j + 1]] = (i + j) / 2.0 + 1.0
        i = j + 1
    return rangos


def wilcoxon_pratt(x: Sequence[float], y: Sequence[float]) -> ResultadoWilcoxon:
    """Wilcoxon pareado con el metodo de Pratt y aproximacion normal SIN
    correccion de continuidad.

    Pratt: las diferencias cero participan en la asignacion de rangos y luego
    no aportan signo. La varianza es la condicional exacta bajo H0 (cada
    diferencia no nula tiene signo + o - con prob. 1/2):
        W+ = sum r_i [d_i > 0],  E = sum r_i / 2,  Var = sum r_i^2 / 4
    sumando sobre las diferencias NO nulas; maneja empates sin formulas aparte.
    """
    xa = np.asarray(x, dtype=float)
    ya = np.asarray(y, dtype=float)
    if xa.shape != ya.shape or xa.ndim != 1:
        raise ValueError('x e y deben ser 1D y del mismo largo (pareados)')
    d = xa - ya
    n = d.size
    rangos = _rangos_promedio(np.abs(d))
    no_nulas = d != 0
    r_nn = rangos[no_nulas]
    var = np.sum(r_nn ** 2) / 4.0
    n_ceros = int(n - np.sum(no_nulas))
    if var == 0.0:
        return ResultadoWilcoxon(0.0, 1.0, 0.0, n, n_ceros)
    w_mas = np.sum(rangos[d > 0])
    z = (w_mas - np.sum(r_nn) / 2.0) / math.sqrt(var)
    return ResultadoWilcoxon(float(z), float(2.0 * norm.sf(abs(z))),
                             float(z / math.sqrt(n)), n, n_ceros)


# --------------------------------------------------------------------------
# Holm (decision 3)
# --------------------------------------------------------------------------


def holm(pvalores: Sequence[float]) -> np.ndarray:
    """p ajustados de Holm, en el orden de entrada.

    p_adj(i) = max_{j <= i} min(1, (m - j + 1) p_(j)) sobre los p ordenados.
    Rechazar con p_adj < alfa equivale al procedimiento por pasos.
    """
    p = np.asarray(pvalores, dtype=float)
    m = p.size
    if m == 0:
        return p.copy()
    orden = np.argsort(p, kind='mergesort')
    ajust = np.minimum(1.0, (m - np.arange(m)) * p[orden])
    ajust = np.maximum.accumulate(ajust)
    salida = np.empty(m)
    salida[orden] = ajust
    return salida


# --------------------------------------------------------------------------
# Grupos de desempeno con letras compartidas (decision 10)
# --------------------------------------------------------------------------


def letras_grupos(algoritmos_por_exito: Sequence[str],
                  pares_distintos: Sequence[Tuple[str, str]]) -> Dict[str, str]:
    """Letras compartidas a partir de los pares significativos tras Holm.

    `algoritmos_por_exito` va de MAYOR a menor exito observado. Un grupo es un
    conjunto MAXIMO de algoritmos en que ningun par es distinto. Las letras se
    asignan por el mejor ubicado de cada grupo ('a' = el grupo del de mayor
    exito). Dos algoritmos sin letra en comun son distintos.
    """
    nombres = list(algoritmos_por_exito)
    k = len(nombres)
    if len(set(nombres)) != k:
        raise ValueError('algoritmos repetidos')
    if k > 12:
        raise ValueError('mas de 12 algoritmos: usar un algoritmo de cliques')
    idx = {a: i for i, a in enumerate(nombres)}
    distinto = [[False] * k for _ in range(k)]
    for a, b in pares_distintos:
        i, j = idx[a], idx[b]
        distinto[i][j] = distinto[j][i] = True
    # Todos los subconjuntos sin pares distintos, y luego los maximos.
    compatibles = []
    for mascara in range(1, 1 << k):
        miembros = [i for i in range(k) if mascara >> i & 1]
        if all(not distinto[i][j] for i, j in combinations(miembros, 2)):
            compatibles.append(mascara)
    maximos = [m for m in compatibles
               if not any(o != m and (o & m) == m for o in compatibles)]
    maximos.sort(key=lambda m: [i for i in range(k) if m >> i & 1])
    letras = {a: '' for a in nombres}
    for num, m in enumerate(maximos):
        letra = chr(ord('a') + num)
        for i in range(k):
            if m >> i & 1:
                letras[nombres[i]] += letra
    return letras


# --------------------------------------------------------------------------
# Bootstrap estratificado (decisiones 5b y 11c)
# --------------------------------------------------------------------------


@dataclass(frozen=True)
class Grupo:
    """Un nivel de ruido: matriz instancias x algoritmos y el estrato (mapa)
    de cada instancia. Se remuestrean FILAS completas dentro de cada estrato,
    asi cada instancia lleva juntos los resultados de sus algoritmos."""
    datos: np.ndarray
    estratos: np.ndarray


def bootstrap_estratificado(grupos: Sequence[Grupo],
                            estadistico: Callable[[List[np.ndarray]], np.ndarray],
                            n_remuestreos: int, semilla: int) -> np.ndarray:
    """Distribucion bootstrap de `estadistico` (n_remuestreos x dim).

    Cada grupo (nivel) se remuestrea por separado (niveles independientes);
    dentro de un grupo, con reposicion dentro de cada estrato (cada mapa sigue
    aportando su numero de instancias).
    """
    rng = np.random.default_rng(semilla)
    indices_estrato = []
    for g in grupos:
        datos = np.asarray(g.datos)
        estr = np.asarray(g.estratos)
        if datos.shape[0] != estr.shape[0]:
            raise ValueError('cada fila debe tener su estrato')
        indices_estrato.append([np.flatnonzero(estr == e) for e in np.unique(estr)])
    salida = []
    for _ in range(n_remuestreos):
        muestra = []
        for g, por_estrato in zip(grupos, indices_estrato):
            elegidos = np.concatenate([rng.choice(ix, size=ix.size, replace=True)
                                       for ix in por_estrato])
            muestra.append(np.asarray(g.datos)[elegidos])
        salida.append(np.atleast_1d(estadistico(muestra)))
    return np.vstack(salida)


def _k_cola(n_remuestreos: int, alfa: float) -> int:
    # Redondeo previo: 1 - 0,95 = 0,050000000000000044 en punto flotante, y sin
    # el round ceil(25,000000000000004) = 26 rompia la identidad con p_bootstrap
    # (lo encontro test_identidad_p_bootstrap_e_intervalo_percentil).
    return math.ceil(round(alfa * n_remuestreos / 2.0, 9))


def ic_percentil(boot: np.ndarray, confianza: float = 0.95) -> Tuple[float, float]:
    """IC percentil por estadisticos de orden, definido para que coincida
    EXACTAMENTE con p_bootstrap: p < 1 - confianza  <=>  el IC excluye el 0."""
    s = np.sort(np.asarray(boot, dtype=float).ravel())
    s = s[~np.isnan(s)]
    B = s.size
    k = _k_cola(B, 1.0 - confianza)
    if k < 1:
        raise ValueError('muy pocos remuestreos para esa confianza')
    return float(s[k - 1]), float(s[B - k])


def p_bootstrap(boot: np.ndarray, nulo: float = 0.0) -> float:
    """p bilateral: 2 min(#(s <= nulo), #(s >= nulo)) / B, tope 1."""
    s = np.asarray(boot, dtype=float).ravel()
    s = s[~np.isnan(s)]
    return float(min(1.0, 2.0 * min(np.sum(s <= nulo), np.sum(s >= nulo)) / s.size))


def requiere_ampliar(p: float, banda: Tuple[float, float] = (0.045, 0.055)) -> bool:
    """Regla 11c: si el p bootstrap cae en la banda, repetir con 100 000."""
    return banda[0] <= p <= banda[1]


# --------------------------------------------------------------------------
# Robustez ante el ruido (decision 5a)
# --------------------------------------------------------------------------


def caidas(exito_nominal: np.ndarray, exito_ruido: np.ndarray) -> Dict[str, np.ndarray]:
    """Caidas absoluta (p1 - pk, en proporcion) y relativa ((p1 - pk)/p1) por
    algoritmo, y la diferencia de caidas para cada par i < j (caida_i -
    caida_j). Columnas = algoritmos. Con p1 = 0 la relativa es NaN (se cuenta
    aparte, decision 5b)."""
    p1 = np.asarray(exito_nominal, dtype=float).mean(axis=0)
    pk = np.asarray(exito_ruido, dtype=float).mean(axis=0)
    absoluta = p1 - pk
    with np.errstate(divide='ignore', invalid='ignore'):
        relativa = np.where(p1 > 0, absoluta / np.where(p1 > 0, p1, 1.0), np.nan)
    pares = list(combinations(range(p1.size), 2))
    return {
        'absoluta': absoluta,
        'relativa': relativa,
        'dif_absoluta': np.array([absoluta[i] - absoluta[j] for i, j in pares]),
        'dif_relativa': np.array([relativa[i] - relativa[j] for i, j in pares]),
    }


# --------------------------------------------------------------------------
# Tiempo (decision 4)
# --------------------------------------------------------------------------


def tiempo_restringido(exito: Sequence[bool], t_loc: Sequence[float],
                       t_max: float) -> np.ndarray:
    """t_loc si la corrida tuvo exito, t_max si no (conocido en todas)."""
    e = np.asarray(exito, dtype=bool)
    t = np.asarray(t_loc, dtype=float)
    if np.any(e & ~np.isfinite(t)):
        raise ValueError('una corrida exitosa sin t_loc')
    if np.any(e & (t > t_max)):
        raise ValueError('t_loc mayor que t_max en una exitosa')
    return np.where(e, t, t_max)


def exito_acumulado(exito: Sequence[bool], t_loc: Sequence[float],
                    tiempos: Sequence[float]) -> np.ndarray:
    """Fraccion de corridas que localizo en un instante <= t, para cada t."""
    e = np.asarray(exito, dtype=bool)
    t = np.where(e, np.asarray(t_loc, dtype=float), np.inf)
    return np.array([np.mean(t <= tt) for tt in tiempos])


# --------------------------------------------------------------------------
# Veredicto de un par (decision 2)
# --------------------------------------------------------------------------


def veredicto(p_dif_holm: float, p_equiv_holm: float, alfa: float = 0.05) -> str:
    """Uno de los cuatro veredictos posibles a partir de los p ya ajustados."""
    distinto = p_dif_holm < alfa
    equivalente = p_equiv_holm < alfa
    if distinto and equivalente:
        return 'distintos dentro del margen'
    if distinto:
        return 'distintos'
    if equivalente:
        return 'equivalentes'
    return 'no concluyente'
