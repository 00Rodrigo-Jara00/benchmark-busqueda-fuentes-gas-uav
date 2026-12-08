"""Tests del downwash: ``z_t = f_dw * C(p_t) + eps_t``.

Fijan las propiedades que hacen interpretable el sub-experimento:

* el factor esta acotado en ``[1 - alfa, 1]`` y depende SOLO de la velocidad
  relativa del aire respecto del UAV;
* es maximo con viento suave (Mapa 1) y minimo con viento fuerte (Mapa 3);
* se aplica ANTES del ruido: no cambia ``sigma`` ni la realizacion del ruido,
  de modo que una corrida con y otra sin downwash son comparables por pares;
* desactivado (el caso por defecto), el sensor es exactamente el de antes;
* no toca la planta: la trayectoria no cambia, solo las lecturas.
"""

import math

import numpy as np
import pytest

from tesis_sim.config import (cargar_entorno_comun, cargar_escenario,
                              cargar_protocolo)
from tesis_sim.downwash import factor_downwash, velocidad_inducida
from tesis_sim.entorno import Accion, UAVEnv
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.semillas import ClaveCorrida
from tesis_sim.sensor import SensorQuimico
from tesis_sim.viento import viento_nominal


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def dw(comun):
    return comun.uav.downwash


# ---------------------------------------------------------------------------
# El modelo
# ---------------------------------------------------------------------------

def test_velocidad_inducida_del_x3(dw):
    """w_h = sqrt(m g / (2 rho A)) con 1,52 kg y 4 rotores de 0,1 m."""
    esperado = math.sqrt(1.52 * 9.81 / (2 * 1.225 * 4 * math.pi * 0.1 ** 2))
    assert dw.velocidad_inducida == pytest.approx(esperado)
    assert dw.velocidad_inducida == pytest.approx(6.96, abs=0.01)
    assert velocidad_inducida(1.52, 0.1, 4, 1.225) == pytest.approx(esperado)


def test_factor_acotado_y_con_los_valores_de_referencia(dw):
    """Sin flujo cruzado: 1 - alfa. Con U_rel = w_h: 1 - alfa/2. Muy lejos: 1."""
    w = dw.velocidad_inducida
    f = lambda v: factor_downwash((v, 0.0), (0.0, 0.0), alfa=dw.alfa, w_h=w)
    assert f(0.0) == pytest.approx(1.0 - dw.alfa)
    assert f(w) == pytest.approx(1.0 - dw.alfa / 2)
    assert f(1e4) == pytest.approx(1.0, abs=1e-6)
    for v in np.linspace(0.0, 30.0, 61):
        assert 1.0 - dw.alfa - 1e-12 <= f(v) <= 1.0


def test_depende_solo_de_la_velocidad_RELATIVA(dw):
    """Volar a favor del viento a su misma velocidad es, para la estela, lo
    mismo que estar quieto sin viento: el aire no cruza al UAV."""
    kw = dict(alfa=dw.alfa, w_h=dw.velocidad_inducida)
    a_favor_igualado = factor_downwash((3.0, 0.0), (3.0, 0.0), **kw)
    quieto_sin_viento = factor_downwash((0.0, 0.0), (0.0, 0.0), **kw)
    assert a_favor_igualado == pytest.approx(quieto_sin_viento)
    # Y contra el viento el aire cruza MAS rapido que quieto: menos atenuacion.
    quieto = factor_downwash((3.0, 0.0), (0.0, 0.0), **kw)
    en_contra = factor_downwash((3.0, 0.0), (-2.0, 0.0), **kw)
    assert en_contra > quieto


def test_es_maximo_en_el_mapa_1_y_minimo_en_el_mapa_3(comun, dw):
    """Con viento suave la estela cae de lleno sobre el sensor. Anticipado en
    la decision del 2026-09-05: puede invertir el orden de dificultad."""
    kw = dict(alfa=dw.alfa, w_h=dw.velocidad_inducida)
    f = [factor_downwash((cargar_escenario(f'mapa_{m}.yaml', comun).viento.u, 0.0),
                         (0.0, 0.0), **kw) for m in (1, 2, 3)]
    assert f[0] < f[1] < f[2]


def test_alfa_fuera_de_rango_se_rechaza():
    with pytest.raises(ValueError):
        factor_downwash((1.0, 0.0), (0.0, 0.0), alfa=1.5, w_h=7.0)


# ---------------------------------------------------------------------------
# Integracion con el sensor
# ---------------------------------------------------------------------------

def _sensores(comun, semilla=11):
    esc = cargar_escenario('mapa_1.yaml', comun)
    fuente = (-15.0, 0.0)
    sin = SensorQuimico(esc, comun.dominio, fuente=fuente,
                        rng=np.random.default_rng(semilla))
    con = SensorQuimico(esc, comun.dominio, fuente=fuente,
                        rng=np.random.default_rng(semilla),
                        downwash=comun.uav.downwash)
    return esc, sin, con


def test_desactivado_el_sensor_es_exactamente_el_de_antes(comun):
    """Por defecto no hay downwash y la velocidad del UAV se ignora."""
    esc, sin, _ = _sensores(comun)
    otro = SensorQuimico(esc, comun.dominio, fuente=(-15.0, 0.0),
                         rng=np.random.default_rng(11))
    for x in (-5.0, 0.0, 10.0):
        assert sin.medir(x, 0.0, velocidad_uav=(1.0, 0.0)) == otro.medir(x, 0.0)
    assert sin.factor_downwash((0.0, 0.0)) == 1.0


def test_activo_exige_la_velocidad_del_uav(comun):
    _, _, con = _sensores(comun)
    with pytest.raises(ValueError, match='velocidad_uav'):
        con.medir(0.0, 0.0)


def test_se_aplica_ANTES_del_ruido(comun):
    """Con la misma semilla, el ruido de las dos lecturas es el MISMO: la
    diferencia es exactamente (f - 1) * C. Si el factor se aplicara despues
    del ruido, tambien atenuaria el ruido y el pareo con/sin se romperia.

    Se mide sobre el eje de la pluma, donde C >> sigma y el truncamiento en
    cero no interviene.
    """
    esc, sin, con = _sensores(comun)
    assert con.sigma == sin.sigma
    v_uav = (0.5, 0.0)
    f = con.factor_downwash(v_uav, viento_nominal(esc.viento))
    assert f < 1.0
    for x in (5.0, 10.0, 15.0):
        c = sin.concentracion_en(x, 0.0)
        assert c > 5 * sin.sigma
        z_sin = sin.medir(x, 0.0)
        z_con = con.medir(x, 0.0, velocidad_uav=v_uav)
        assert z_con - z_sin == pytest.approx((f - 1.0) * c, rel=1e-9)


# ---------------------------------------------------------------------------
# Integracion con UAVEnv
# ---------------------------------------------------------------------------

def _env(comun, **kw):
    esc = cargar_escenario('mapa_1.yaml', comun)
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                         comun.uav.velocidad_max_vertical,
                         k_arrastre=0.3, seguimiento=0.9)
    return UAVEnv(esc, comun, protocolo, piloto, **kw)


def test_el_downwash_no_toca_la_planta_solo_las_lecturas(comun):
    """Misma clave, mismas acciones: trayectoria identica, mismas cantidades
    de muestras, y lecturas mas bajas en promedio con downwash. Es lo que hace
    valida la comparacion pareada del sub-experimento."""
    clave = ClaveCorrida(estrategia='prueba', mapa_id=1, nivel_ruido_idx=0,
                         repeticion=3, fase='piloto')
    acciones = [Accion.OESTE] * 6 + [Accion.NORTE] * 3

    corridas = {}
    for aplicar in (False, True):
        env = _env(comun, aplicar_downwash=aplicar)
        env.reset(clave)
        for a in acciones:
            env.step(a)
        corridas[aplicar] = env

    sin, con = corridas[False], corridas[True]
    assert con.como_registro()['downwash'] is True
    assert sin.como_registro()['downwash'] is False
    assert np.array_equal(np.array(sin.trayectoria), np.array(con.trayectoria))
    assert len(sin.mediciones) == len(con.mediciones)
    z_sin = np.array([m[1] for m in sin.mediciones])
    z_con = np.array([m[1] for m in con.mediciones])
    assert np.all(z_con <= z_sin + 1e-12)


def test_downwash_sin_configuracion_se_rechaza(comun):
    import dataclasses
    uav = dataclasses.replace(comun.uav, downwash=None)
    sin_dw = dataclasses.replace(comun, uav=uav)
    with pytest.raises(ValueError, match='downwash'):
        _env(sin_dw, aplicar_downwash=True)
