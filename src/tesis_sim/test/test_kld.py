"""Tests del KLD con clustering.

Fijan el mapa Kernel DM+V/W de Reggente y Lilienthal (2010) en su version 2D,
la propiedad que Ercolani et al. (2022) atribuyen a la KLD (muestras
dispersas -> KLD alta), K-Means y el TSP de camino abierto, y la estrategia de
dos fases del ``.md`` (version modificada) sobre el camino real del benchmark.
"""
import itertools
import math

import numpy as np
import pytest

from tesis_sim.config import EstrategiaCfg, cargar_entorno_comun, cargar_protocolo
from tesis_sim.dqn_entorno import EntornoDQN
from tesis_sim.episodio import correr_episodio, crear_estrategia, medir_memoria, reproducir
from tesis_sim.estrategia import VistaMapa
from tesis_sim.kld import (
    EXPLOTAR,
    KLDClustering,
    KernelDMVW,
    kld_y_entropia,
    kmeans_celdas,
    tsp_camino_abierto,
)
from tesis_sim.semillas import ClaveCorrida


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


def _grilla(n=10, delta=2.0):
    x = (np.arange(n) + 0.5) * delta
    return np.meshgrid(x, x, indexing='ij')


def _clave(mapa, rep=0):
    return ClaveCorrida('kld_clustering', mapa, 0, rep, fase='piloto')


# ---------------------------------------------------------------------------
# Kernel DM+V/W
# ---------------------------------------------------------------------------

def test_sin_viento_el_kernel_es_circular_con_pico_1_y_corte_en_rco():
    cx, cy = _grilla()
    k = KernelDMVW(cx, cy, sigma0=2.0, rco=6.0, gamma=0.5)
    celdas, w = k.pesos(cx[5, 5], cy[5, 5])
    peso = dict(zip(celdas.tolist(), w.tolist()))
    assert peso[5 * 10 + 5] == 1.0
    assert peso[5 * 10 + 6] == pytest.approx(peso[6 * 10 + 5])
    assert peso[5 * 10 + 6] == pytest.approx(math.exp(-0.5 * (2 / 2) ** 2))
    assert 5 * 10 + 8 in peso            # a 6 m: dentro
    assert 5 * 10 + 9 not in peso        # a 8 m: fuera de r_co


def test_el_viento_estira_el_kernel_conservando_el_area():
    """Ec. 10 y la version 2D de la ec. 11: a = s0 + g|v|, a*b = s0^2."""
    cx, cy = _grilla()
    k = KernelDMVW(cx, cy, sigma0=2.0, rco=6.0, gamma=0.5)
    a, b = k.semiejes(4.0, 0.0)
    assert a == pytest.approx(2.0 + 0.5 * 4.0)
    assert a * b == pytest.approx(2.0 ** 2)
    celdas, w = k.pesos(cx[5, 5], cy[5, 5], 4.0, 0.0)     # viento en +x
    peso = dict(zip(celdas.tolist(), w.tolist()))
    assert peso[7 * 10 + 5] > peso[5 * 10 + 7]           # a lo largo > transversal
    # El kernel es simetrico respecto del eje: el signo del viento no importa.
    celdas2, w2 = k.pesos(cx[5, 5], cy[5, 5], -4.0, 0.0)
    assert np.allclose(sorted(w), sorted(w2))


def test_la_media_tiende_a_la_lectura_y_lejos_vale_la_media_global():
    """Ec. 7: con mucha confianza la celda vale R/Omega; sin muestras, r-barra."""
    cx, cy = _grilla()
    k = KernelDMVW(cx, cy, sigma0=2.0, rco=6.0, gamma=0.0)
    for _ in range(40):
        k.agregar(cx[2, 2], cy[2, 2], 8.0)
    for _ in range(40):
        k.agregar(cx[8, 8], cy[8, 8], 2.0)
    media = k.media()
    assert media[2, 2] == pytest.approx(8.0, abs=1e-6)
    assert media[8, 8] == pytest.approx(2.0, abs=1e-6)
    assert not k.actualizadas_plana()[0 * 10 + 9]
    assert media[0, 9] == pytest.approx(5.0)              # r-barra


# ---------------------------------------------------------------------------
# KLD (Ercolani ec. 4)
# ---------------------------------------------------------------------------

def test_muestras_dispersas_dan_mas_kld_que_homogeneas():
    """La propiedad que el articulo usa para elegir destino: "the larger the
    KLD, the more P and Q differ, indicating that the samples taken so far
    are not homogeneous". Y una celda sin muestras es la mas interesante."""
    cx, cy = _grilla()
    k = KernelDMVW(cx, cy, sigma0=2.0, rco=0.5, gamma=0.0)  # cada muestra, su celda
    rng = np.random.default_rng(0)
    for _ in range(10):
        k.agregar(cx[2, 2], cy[2, 2], 5.0)
    for v in rng.uniform(0, 10, 10):
        k.agregar(cx[7, 7], cy[7, 7], float(v))
    kld, entropia = kld_y_entropia(k)
    homog, dispersa, vacia = kld[22], kld[77], kld[50]
    assert homog < dispersa < vacia
    assert entropia[22] < entropia[77] < entropia[50]
    assert entropia[50] == pytest.approx(math.log2(10))     # uniforme


# ---------------------------------------------------------------------------
# K-Means y TSP
# ---------------------------------------------------------------------------

def test_kmeans_es_reproducible_y_sus_centroides_son_las_medias():
    pts = np.random.default_rng(1).uniform(0, 60, (300, 2))
    e1, c1 = kmeans_celdas(pts, 15, np.random.default_rng(7))
    e2, c2 = kmeans_celdas(pts, 15, np.random.default_rng(7))
    assert np.array_equal(e1, e2) and np.array_equal(c1, c2)
    for z in range(15):
        assert np.allclose(c1[z], pts[e1 == z].mean(axis=0))
    # Cada punto queda en su centroide mas cercano (convergio).
    d = ((pts[:, None] - c1[None]) ** 2).sum(axis=2)
    assert np.array_equal(np.argmin(d, axis=1), e1)


@pytest.mark.parametrize('semilla', range(5))
def test_el_tsp_abierto_es_optimo_contra_fuerza_bruta(semilla):
    pts = np.random.default_rng(semilla).uniform(0, 60, (7, 2))
    d = np.linalg.norm(pts[:, None] - pts[None], axis=2)
    inicio = semilla % 7
    orden = tsp_camino_abierto(d, inicio)
    assert orden[0] == inicio and sorted(orden) == list(range(7))

    def largo(o):
        return sum(d[a, b] for a, b in zip(o, o[1:]))
    resto = [n for n in range(7) if n != inicio]
    mejor = min(largo((inicio,) + p) for p in itertools.permutations(resto))
    assert largo(orden) == pytest.approx(mejor)


# ---------------------------------------------------------------------------
# La estrategia
# ---------------------------------------------------------------------------

def test_esta_registrada_con_los_parametros_del_yaml(protocolo):
    e = crear_estrategia(protocolo.estrategia('kld_clustering'))
    assert isinstance(e, KLDClustering)
    assert e.n_clusters == 15
    assert (e.sigma0_celdas, e.rco_celdas) == (1.0, 3.0)
    assert e.fraccion_exploracion == 0.6 and e.fraccion_salida == 0.8


def test_la_vista_del_mapa_lleva_t_max(comun, protocolo):
    env = EntornoDQN(1, comun=comun, protocolo=protocolo).env
    env.reset(_clave(1))
    assert VistaMapa.de_entorno(env).t_max == protocolo.t_max


@pytest.mark.parametrize('mapa', [1, 2, 3])
def test_corrida_completa_por_el_camino_del_benchmark(comun, protocolo, mapa):
    """Recorre las zonas en el orden del TSP empezando por la del despegue,
    cambia de fase como maximo a 0,6 t_max y s-sombrero es siempre libre."""
    for rep in range(3):
        env = EntornoDQN(mapa, comun=comun, protocolo=protocolo).env
        e = crear_estrategia(protocolo.estrategia('kld_clustering'))
        ep = correr_episodio(env, e, _clave(mapa, rep))
        inicio = ep.observaciones[0].celda
        assert e.zona_de[tuple(inicio)] == e.centroides_orden[0]
        if e.cambio_de_fase_t is not None:
            assert e.cambio_de_fase_t <= e.t_explorar + 5.0
            assert e.fase == EXPLOTAR
        s = e.celda_estimada()
        assert s is not None and e.mapa.celda_libre(s)
        if ep.estimacion_propia:
            assert ep.estimacion == e.estimar_fuente()


def test_las_muestras_se_ubican_a_lo_largo_del_tramo(comun, protocolo):
    """Adaptacion 10: entre la posicion anterior y la actual, no todas en la
    llegada."""
    env = EntornoDQN(1, comun=comun, protocolo=protocolo).env
    obs = env.reset(_clave(1))
    e = crear_estrategia(protocolo.estrategia('kld_clustering'))
    e.reiniciar(VistaMapa.de_entorno(env), np.random.default_rng(0))
    p0 = np.array(obs.posicion[:2])
    obs2 = env.step(e.decidir(obs)).observacion
    n_antes = e.kernel.n
    e._integrar(obs2)
    p1 = np.array(obs2.posicion[:2])
    assert e.kernel.n - n_antes == len(obs2.muestras) > 3
    # La celda de cada muestra recorre el tramo: la primera cerca de p0.
    primeras = [e.kernel.celda_plana(*(p0 + f * (p1 - p0))) for f in (0.0, 1.0)]
    celdas_muestras = {int(c[np.argmax(w)]) for c, w in
                       zip(e.kernel._celdas[n_antes:], e.kernel._pesos[n_antes:])}
    assert primeras[0] in celdas_muestras and primeras[1] in celdas_muestras


def test_se_reproduce_y_se_mide_su_memoria(comun, protocolo):
    cfg = protocolo.estrategia('kld_clustering')
    env = EntornoDQN(2, comun=comun, protocolo=protocolo).env
    ep = correr_episodio(env, crear_estrategia(cfg), _clave(2, rep=1))
    mapa = VistaMapa.de_entorno(env)
    reproducir(crear_estrategia(cfg), ep.clave, ep.observaciones, ep.acciones,
               mapa, protocolo.semilla_maestra)
    assert medir_memoria(cfg, ep, mapa, protocolo.semilla_maestra) > 0


def test_sale_antes_de_una_zona_sin_gas_y_no_de_una_con_gas(comun, protocolo):
    """Ercolani §II-C: pasado 0,8 T_c se abandona la zona si no tiene gas
    (adaptacion 8: ninguna celda actualizada sobre el umbral); con gas se
    queda hasta T_c."""
    env = EntornoDQN(1, comun=comun, protocolo=protocolo).env
    obs = env.reset(_clave(1))
    e = crear_estrategia(protocolo.estrategia('kld_clustering'))
    e.reiniciar(VistaMapa.de_entorno(env), np.random.default_rng(0))
    e.decidir(obs)
    z, t0, T = e.zona, e.t_ini_zona, e.T_zona
    assert not e._debe_salir_de_zona(t0 + 0.7 * T)
    sin_gas = e._debe_salir_de_zona(t0 + 0.85 * T)
    # Gas en una celda de la zona, muy por encima del umbral.
    c = e.celdas_zona[z][0]
    for _ in range(20):
        e.kernel.agregar(e.cx[c], e.cy[c], 100 * e.umbral_gas + 1.0)
    assert e._zona_tiene_gas(z)
    assert sin_gas and not e._debe_salir_de_zona(t0 + 0.85 * T)
    assert e._debe_salir_de_zona(t0 + T)
