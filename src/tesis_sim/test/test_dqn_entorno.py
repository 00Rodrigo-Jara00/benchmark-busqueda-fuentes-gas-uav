"""Tests del entorno de entrenamiento rapido del DQN.

Fijan lo que hace al entorno fiel a Byun y Nam (2022) y las adaptaciones
declaradas en la cabecera de :mod:`tesis_sim.dqn_entorno`: la forma del
estado, la ec. 3 caso por caso, que chocar no termina el episodio, que las
semillas del entrenamiento son disjuntas de las de evaluacion y que el estado
solo lleva lo que el sensor midio. Con la recompensa v2 (sin
+rho) y la distancia a la fuente que usa el potencial, fuera del estado.
"""
import math

import numpy as np
import pytest

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.dqn_entorno import (
    HISTORIA,
    N_ACCIONES,
    N_CANALES,
    UMBRAL_PLUMA,
    ConstructorEstado,
    EntornoDQN,
    pico_de_concentracion,
    recompensa_byun_nam,
    recompensa_v2,
    recompensa_v3,
    rho_observada,
)
from tesis_sim.dispersion import concentracion
from tesis_sim.entorno import Accion, Observacion, UAVEnv
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.semillas import ClaveCorrida
from tesis_sim.viento import viento_nominal


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


@pytest.fixture(scope='module')
def entornos(comun, protocolo):
    return {m: EntornoDQN(m, comun=comun, protocolo=protocolo)
            for m in (1, 2, 3)}


def _al_centro(e: EntornoDQN, i: int, j: int):
    dom = e.env.dominio
    x, y = dom.centro_celda(i, j)
    e.env.piloto.teletransportar(x, y, dom.altitud_vuelo)


# ---------------------------------------------------------------------------
# Constantes y normalizacion
# ---------------------------------------------------------------------------

def test_constantes_del_articulo():
    assert N_ACCIONES == len(Accion) == 8
    assert HISTORIA == 3
    assert N_CANALES == 7          # sin A_s (adaptacion 1)
    assert UMBRAL_PLUMA == 0.1


@pytest.mark.parametrize('mapa', [1, 2, 3])
def test_el_pico_no_depende_de_la_fuente(mapa, entornos):
    """C_pico es una constante del MAPA: el maximo de la pluma libre no cambia
    al trasladar la fuente, asi que normalizar por el no filtra su posicion."""
    e = entornos[mapa]
    esc, dom = e.env.escenario, e.env.dominio
    v = viento_nominal(esc.viento)
    d = np.arange(0.01, 90.0, 0.01)
    for fx, fy in ((-20.0, 5.0), (-10.0, -12.0)):
        c = concentracion(fx + d * math.cos(v.direccion),
                          fy + d * math.sin(v.direccion), dom.altitud_vuelo,
                          fuente=(fx, fy), altura_fuente=esc.fuente.altura,
                          dispersion=esc.dispersion, viento=v)
        assert float(np.max(c)) == pytest.approx(e.c_pico, rel=1e-9)
    assert pico_de_concentracion(esc, dom) == e.c_pico


def test_el_pico_en_unidades_de_ruido_coincide_con_el_analisis_previo(entornos):
    """51 / 12 / ~4-5 sigma (test_sensor fija el promedio con obstaculos)."""
    razones = []
    for m in (1, 2, 3):
        e = entornos[m]
        e.reset(0)
        razones.append(e.c_pico / e.env.sensor.sigma)
    assert razones[0] == pytest.approx(51.0, rel=0.05)
    assert 10.0 < razones[1] < 15.0
    assert 3.5 < razones[2] < 6.0


def test_rho_observada_promedia_las_muestras_y_satura():
    obs = Observacion(posicion=(0, 0, 10), celda=(0, 0), lectura=99.0,
                      viento=None, t=1.0,
                      muestras=((0.1, 1.0), (0.2, 3.0)))
    assert rho_observada(obs, 4.0) == pytest.approx(0.5)
    assert rho_observada(obs, 1.0) == 1.0                  # satura arriba
    sin = Observacion(posicion=(0, 0, 10), celda=(0, 0), lectura=-2.0,
                      viento=None, t=0.0)
    assert rho_observada(sin, 4.0) == 0.0                  # y abajo


# ---------------------------------------------------------------------------
# Ec. 3
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('kwargs, esperado', [
    (dict(llego=True, choco=False, volvio=False, agoto=False, rho=0.9), (10.0, 'llegada')),
    (dict(llego=True, choco=False, volvio=False, agoto=True, rho=0.0), (10.0, 'llegada')),
    (dict(llego=False, choco=True, volvio=False, agoto=False, rho=0.9), (-5.0, 'A')),
    (dict(llego=False, choco=False, volvio=True, agoto=False, rho=0.9), (-5.0, 'B')),
    (dict(llego=False, choco=False, volvio=False, agoto=True, rho=0.9), (-5.0, 'C')),
    (dict(llego=False, choco=False, volvio=False, agoto=False, rho=0.6), (-0.4, 'pluma')),
    (dict(llego=False, choco=False, volvio=False, agoto=False, rho=0.1), (-2.0, 'fuera')),
    (dict(llego=False, choco=False, volvio=False, agoto=False, rho=0.0), (-2.0, 'fuera')),
])
def test_la_recompensa_sigue_la_ecuacion_3(kwargs, esperado):
    r, caso = recompensa_byun_nam(**kwargs)
    assert caso == esperado[1]
    assert r == pytest.approx(esperado[0])


def test_dentro_de_la_pluma_siempre_es_mejor_que_fuera():
    """La rampa -1 + rho queda entre -0,9 y 0: siempre mejor que -2 y siempre
    negativa, asi que la unica forma de ganar puntos netos es llegar."""
    for rho in np.linspace(UMBRAL_PLUMA + 1e-6, 1.0, 50):
        r, _ = recompensa_byun_nam(llego=False, choco=False, volvio=False,
                                   agoto=False, rho=float(rho))
        assert -2.0 < r <= 0.0


# ---------------------------------------------------------------------------
# Recompensa v2
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('rho', [0.11, 0.5, 0.95, 1.0])
def test_la_recompensa_v2_paga_menos_uno_fijo_en_la_pluma(rho):
    """Sin el +rho, el pico de la pluma deja de ser un lugar donde acampar:
    cada paso ahi cuesta lo mismo que en el borde."""
    r, caso = recompensa_v2(llego=False, choco=False, volvio=False,
                            agoto=False, rho=rho)
    assert (r, caso) == (-1.0, 'pluma')


@pytest.mark.parametrize('kwargs', [
    dict(llego=True, choco=False, volvio=False, agoto=True, rho=0.9),
    dict(llego=False, choco=True, volvio=False, agoto=False, rho=0.9),
    dict(llego=False, choco=False, volvio=True, agoto=False, rho=0.9),
    dict(llego=False, choco=False, volvio=False, agoto=True, rho=0.9),
    dict(llego=False, choco=False, volvio=False, agoto=False, rho=0.1),
])
def test_fuera_de_la_pluma_la_v2_es_la_ecuacion_3(kwargs):
    assert recompensa_v2(**kwargs) == recompensa_byun_nam(**kwargs)


# ---------------------------------------------------------------------------
# Recompensa v3
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('rho', [0.11, 0.5, 0.95, 1.0])
def test_la_recompensa_v3_paga_en_la_pluma_lo_mismo_que_fuera(rho):
    """Sin bonus de pluma: estar en el pico no paga mas que estar en el
    crater, asi que acampar deja de ser una opcion barata. El caso se sigue
    reportando como 'pluma' (es lo que mide si el agente acampa)."""
    dentro = recompensa_v3(llego=False, choco=False, volvio=False,
                           agoto=False, rho=rho)
    fuera = recompensa_v3(llego=False, choco=False, volvio=False,
                          agoto=False, rho=0.0)
    assert dentro == (-2.0, 'pluma')
    assert fuera == (-2.0, 'fuera')


@pytest.mark.parametrize('kwargs', [
    dict(llego=True, choco=False, volvio=False, agoto=True, rho=0.9),
    dict(llego=False, choco=True, volvio=False, agoto=False, rho=0.9),
    dict(llego=False, choco=False, volvio=True, agoto=False, rho=0.9),
    dict(llego=False, choco=False, volvio=False, agoto=True, rho=0.9),
    dict(llego=False, choco=False, volvio=False, agoto=False, rho=0.1),
])
def test_fuera_de_la_pluma_la_v3_es_la_ecuacion_3(kwargs):
    assert recompensa_v3(**kwargs) == recompensa_byun_nam(**kwargs)


def test_el_entorno_elige_la_recompensa(comun, protocolo):
    """Mismo episodio y mismas acciones con las tres recompensas: en la pluma
    la v2 paga -1 y la v3 -2; en todo lo demas las tres son la ec. 3."""
    a = EntornoDQN(1, comun=comun, protocolo=protocolo, recompensa='byun_nam')
    b = EntornoDQN(1, comun=comun, protocolo=protocolo, recompensa='v2')
    c = EntornoDQN(1, comun=comun, protocolo=protocolo, recompensa='v3')
    a.reset(4)
    b.reset(4)
    c.reset(4)
    rng = np.random.default_rng(1)
    en_pluma = 0
    for _ in range(150):
        accion = int(rng.integers(0, N_ACCIONES))
        pa, pb, pc = a.step(accion), b.step(accion), c.step(accion)
        assert pa.info['caso'] == pb.info['caso'] == pc.info['caso']
        if pa.info['caso'] == 'pluma':
            en_pluma += 1
            assert pc.recompensa == -2.0 < pb.recompensa == -1.0 < pa.recompensa
        else:
            assert pc.recompensa == pb.recompensa == pa.recompensa
        if pa.terminado or pa.truncado:
            break
    assert en_pluma > 0, 'el episodio no paso por la pluma: test hueco'


def test_una_recompensa_desconocida_se_rechaza(comun, protocolo):
    with pytest.raises(ValueError):
        EntornoDQN(1, comun=comun, protocolo=protocolo, recompensa='inventada')


def test_la_distancia_a_la_fuente_va_en_celdas_y_fuera_del_estado(entornos):
    e = entornos[2]
    estado = e.reset(1)
    delta = e.env.dominio.delta
    # Al despegar esta a >= 15 m de la fuente (inicio.distancia_minima_fuente).
    assert e.distancia_celdas >= 15.0 / delta - 0.5
    p = e.step(int(Accion.NORTE))
    assert p.info['distancia_celdas'] == e.distancia_celdas
    assert p.info['distancia_celdas'] == pytest.approx(
        p.info['distancia_a_la_fuente'] / delta)
    # El estado no cambio de forma: la distancia no entra a la red.
    assert p.estado.shape == estado.shape == (N_CANALES, 30, 30)


# ---------------------------------------------------------------------------
# Estado
# ---------------------------------------------------------------------------

def test_el_estado_tiene_la_forma_y_los_canales_declarados(entornos):
    e = entornos[2]
    s = e.reset(0)
    assert s.shape == (N_CANALES, 30, 30) == e.forma_estado
    assert s.dtype == np.float32
    np.testing.assert_array_equal(s[0], e.env.ocupada.astype(np.float32))
    for k in range(HISTORIA):
        assert s[1 + k].sum() == 1.0                 # un 1 por canal de posicion
    # Relleno inicial: las tres posiciones son la de despegue.
    i, j = e.constructor.celdas[0]
    for k in range(HISTORIA):
        assert s[1 + k, i, j] == 1.0


def test_la_historia_se_desplaza_un_paso(entornos):
    e = entornos[1]
    s0 = e.reset(3)
    p = e.step(int(Accion.NORTE))
    s1 = p.estado
    # Lo que era el paso mas reciente pasa a ser el segundo, y asi.
    np.testing.assert_array_equal(s1[2], s0[1])
    np.testing.assert_array_equal(s1[3], s0[2])
    np.testing.assert_array_equal(s1[5], s0[4])
    np.testing.assert_array_equal(s1[6], s0[5])
    i, j = p.info['celda']
    assert s1[1, i, j] == 1.0
    assert s1[4, i, j] == pytest.approx(p.info['rho_observada'])


def test_el_estado_lleva_la_lectura_medida_no_la_verdadera(comun, protocolo):
    """Adaptacion 6: la red ve lo que el sensor midio. Con ruido x5 la lectura
    medida y la verdadera difieren; el canal C debe tener la medida."""
    e = EntornoDQN(3, comun=comun, protocolo=protocolo, nivel_ruido_idx=2)
    e.reset(0)
    difieren = 0
    for _ in range(30):
        p = e.step(int(Accion.OESTE))
        i, j = p.info['celda']
        assert p.estado[1 + HISTORIA, i, j] == pytest.approx(
            p.info['rho_observada'])
        difieren += p.info['rho_observada'] != p.info['rho']
        if p.terminado or p.truncado:
            break
    assert difieren > 0


def test_el_constructor_exige_reiniciar():
    c = ConstructorEstado(np.zeros((30, 30), dtype=bool), 1.0)
    obs = Observacion(posicion=(0, 0, 10), celda=(0, 0), lectura=0.0,
                      viento=None, t=0.0)
    with pytest.raises(RuntimeError):
        c.agregar(obs)


# ---------------------------------------------------------------------------
# Dinamica del episodio
# ---------------------------------------------------------------------------

def test_chocar_cuesta_5_y_no_termina_el_episodio(entornos):
    """Errata 1 del .md: en el articulo el choque (caso A) no termina."""
    e = entornos[1]
    e.reset(0)
    _al_centro(e, 0, 0)
    e.constructor.reiniciar(e.env._observar(registrar=False))
    p = e.step(int(Accion.SUROESTE))
    assert p.info['bloqueado'] and p.info['caso'] == 'A'
    assert p.recompensa == -5.0
    assert not p.terminado and not p.truncado


def test_volver_a_una_posicion_reciente_es_el_caso_b(entornos):
    e = entornos[1]
    e.reset(1)
    _al_centro(e, 15, 15)
    e.constructor.reiniciar(e.env._observar(registrar=False))
    p1 = e.step(int(Accion.NORTE))
    p2 = e.step(int(Accion.ESTE))
    assert p1.info['caso'] != 'B' and p2.info['caso'] != 'B'
    p3 = e.step(int(Accion.SUROESTE))            # vuelve a (15, 15)
    assert p3.info['celda'] == (15, 15)
    assert p3.info['caso'] == 'B' and p3.recompensa == -5.0
    # Tambien volver a la inmediatamente anterior (ir y volver).
    p4 = e.step(int(Accion.ESTE))                 # (16, 15)
    p5 = e.step(int(Accion.OESTE))                # vuelve a (15, 15), t-1
    assert p4.info['caso'] != 'B'
    assert p5.info['celda'] == (15, 15) and p5.info['caso'] == 'B'


def test_llegar_a_la_fuente_da_10_y_termina(entornos):
    e = entornos[1]
    e.reset(2)
    dom = e.env.dominio
    fi, fj = dom.celda_de(e.env.fuente)
    # Dos celdas al oeste de la fuente y un paso al este: queda a <= delta.
    _al_centro(e, fi - 2, fj)
    e.constructor.reiniciar(e.env._observar(registrar=False))
    for _ in range(3):
        p = e.step(int(Accion.ESTE))
        if p.terminado:
            break
    assert p.terminado and p.info['caso'] == 'llegada' and p.recompensa == 10.0


def test_agotar_el_tiempo_es_el_caso_c(comun, protocolo):
    """Con un t_max corto, el paso que lo agota vale -5 y trunca."""
    import dataclasses
    corto = dataclasses.replace(protocolo, t_max=5.0)
    e = EntornoDQN(1, comun=comun, protocolo=corto)
    e.reset(0)
    acciones = [Accion.NORTE, Accion.ESTE, Accion.SUR, Accion.OESTE]
    for k in range(50):
        p = e.step(int(acciones[k % 4]))
        if p.terminado or p.truncado:
            break
    assert p.truncado and not p.terminado
    assert p.info['caso'] == 'C' and p.recompensa == -5.0


# ---------------------------------------------------------------------------
# Semillas y reproducibilidad
# ---------------------------------------------------------------------------

def test_los_episodios_no_repiten_instancias_de_evaluacion(entornos, comun,
                                                           protocolo):
    """El episodio k de entrenamiento y la repeticion k de evaluacion (piloto
    y formal) tienen fuentes distintas: la red no se evalua sobre algo que
    vio al entrenar."""
    e = entornos[2]
    eva = UAVEnv(e.env.escenario, comun, protocolo,
                 PilotoIdeal(comun.uav.velocidad_max_horizontal,
                             comun.uav.velocidad_max_vertical))
    for k in range(10):
        e.reset(k)
        fuente_entrenamiento = e.env.fuente
        for fase in ('piloto', 'formal'):
            eva.reset(ClaveCorrida('dqn', 2, 0, k, fase))
            assert eva.fuente != fuente_entrenamiento


def test_el_mismo_episodio_se_reproduce(comun, protocolo):
    trazas = []
    for _ in range(2):
        e = EntornoDQN(3, comun=comun, protocolo=protocolo)
        rng = np.random.default_rng(7)
        s = e.reset(11)
        traza = [s.copy()]
        for _ in range(40):
            p = e.step(int(rng.integers(N_ACCIONES)))
            traza.append((p.estado.copy(), p.recompensa, p.info['caso']))
            if p.terminado or p.truncado:
                break
        trazas.append(traza)
    np.testing.assert_array_equal(trazas[0][0], trazas[1][0])
    for a, b in zip(trazas[0][1:], trazas[1][1:]):
        np.testing.assert_array_equal(a[0], b[0])
        assert a[1:] == b[1:]


def test_el_modulo_no_importa_pytorch():
    """Lo reutiliza la estrategia de evaluacion: no debe cargar la red."""
    import subprocess
    import sys
    codigo = ('import sys, tesis_sim.dqn_entorno; '
              'sys.exit(1 if "torch" in sys.modules else 0)')
    assert subprocess.run([sys.executable, '-c', codigo]).returncode == 0


# ---------------------------------------------------------------------------
# Independencia entre episodios
# ---------------------------------------------------------------------------

def _jugar(e: EntornoDQN, episodio: int, semilla: int = 3):
    rng = np.random.default_rng(semilla)
    e.reset(episodio)
    filas = []
    while True:
        p = e.step(int(rng.integers(0, N_ACCIONES)))
        filas.append((p.recompensa, p.info['rho_observada'], p.info['t_sim'],
                      p.info['celda'], p.estado.tobytes()))
        if p.terminado or p.truncado:
            return filas


@pytest.mark.parametrize('mapa', [1, 2])
def test_un_episodio_no_depende_de_los_anteriores(comun, protocolo, mapa):
    """El episodio 1 en un entorno nuevo y despues de jugar el 0 es identico
    bit a bit. Sin esto, reanudar un entrenamiento no reproduce el original.
    Mutacion verificada: sin reiniciar el reloj de PilotoIdeal en
    ``preparar()``, falla en ambos mapas."""
    nuevo = EntornoDQN(mapa, comun=comun, protocolo=protocolo)
    usado = EntornoDQN(mapa, comun=comun, protocolo=protocolo)
    _jugar(usado, 0)
    assert _jugar(nuevo, 1) == _jugar(usado, 1)
    # Y el registro del viento publicado no se acumula entre episodios.
    assert (usado.env.piloto.viento_publicado
            == nuevo.env.piloto.viento_publicado)
