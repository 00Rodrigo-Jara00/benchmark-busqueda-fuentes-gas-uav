"""Tests del runner de E6 (tesis_sim/runner.py). Corren SIN Gazebo.

Protegen: que el nivel de ruido y el downwash de la matriz lleguen de verdad
al sensor (hasta E4 el script de baterias los ignoraba), que la sensibilidad
a delta use la misma regla que el exito, y que el registro en disco permita
reanudar sin repetir, perder ni mezclar corridas.
"""

import csv
import dataclasses
import json
import math

import numpy as np
import pytest

from tesis_sim.config import ErrorDeConfiguracion, cargar_entorno_comun, cargar_protocolo
from tesis_sim.entorno import Observacion
from tesis_sim.episodio import Episodio
from tesis_sim.matriz import enumerar, enumerar_sin_corte
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.runner import (
    ErrorDeManifiesto,
    Registro,
    crear_entorno,
    ejecutar,
    fila,
    manifiesto,
    sensibilidad_delta,
    series,
)
from tesis_sim.semillas import ClaveCorrida


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


@pytest.fixture(scope='module')
def piloto_matriz(protocolo, comun):
    return {c.identificador: c for c in enumerar(protocolo, 'piloto', comun)}


def piloto(comun):
    return PilotoIdeal(comun.uav.velocidad_max_horizontal,
                       comun.uav.velocidad_max_vertical)


def correr(identificador, piloto_matriz, comun, protocolo):
    corrida = piloto_matriz[identificador]
    env = crear_entorno(corrida, comun, protocolo, piloto(comun))
    ep, estrategia = ejecutar(corrida, env, protocolo)
    return corrida, env, ep, estrategia


@pytest.fixture(scope='module')
def polilla_principal(piloto_matriz, comun, protocolo):
    return correr('piloto__mapa1__ruido0__polilla__rep000',
                  piloto_matriz, comun, protocolo)


@pytest.fixture(scope='module')
def polilla_downwash(piloto_matriz, comun, protocolo):
    return correr('piloto__mapa1__ruido0__polilla__rep000__downwash',
                  piloto_matriz, comun, protocolo)


# -- ruido y downwash llegan al sensor ----------------------------------------

def test_el_multiplicador_de_ruido_llega_al_sensor(piloto_matriz, comun, protocolo):
    for nivel, mult in enumerate(protocolo.multiplicadores_ruido):
        corrida = piloto_matriz[f'piloto__mapa2__ruido{nivel}__kld_clustering__rep001']
        env = crear_entorno(corrida, comun, protocolo, piloto(comun))
        env.reset(corrida.clave)
        assert env.sensor.multiplicador_ruido == mult
        assert env.sensor.downwash is None


def test_la_gemela_lleva_downwash_y_la_principal_no(polilla_principal, polilla_downwash):
    assert polilla_principal[1].sensor.downwash is None
    assert polilla_downwash[1].sensor.downwash is not None


def test_la_gemela_enfrenta_la_misma_instancia_y_ve_otra_senal(
        polilla_principal, polilla_downwash):
    """Misma fuente y mismo despegue; el downwash cambia las lecturas."""
    _, env_p, ep_p, _ = polilla_principal
    _, env_d, ep_d, _ = polilla_downwash
    assert ep_p.fuente == ep_d.fuente
    assert ep_p.observaciones[0].posicion == ep_d.observaciones[0].posicion
    n = min(len(env_p.mediciones), len(env_d.mediciones))
    assert any(a[1] != b[1] for a, b in zip(env_p.mediciones[:n], env_d.mediciones[:n]))


def test_entorno_equivocado_se_rechaza(piloto_matriz, comun, protocolo):
    principal = piloto_matriz['piloto__mapa1__ruido0__polilla__rep000']
    gemela = piloto_matriz['piloto__mapa1__ruido0__polilla__rep000__downwash']
    env = crear_entorno(principal, comun, protocolo, piloto(comun))
    with pytest.raises(ValueError):
        ejecutar(gemela, env, protocolo)


# -- experimento adicional sin corte --------------------------------------

@pytest.fixture(scope='module')
def sin_corte_matriz(protocolo, comun):
    return {c.identificador: c for c in enumerar_sin_corte(protocolo, 'piloto', comun)}


@pytest.mark.parametrize('identificador', [
    'piloto__mapa1__ruido0__lawnmower__rep001',
    'piloto__mapa2__ruido0__random_walk__rep000',
])
def test_sin_corte_es_la_principal_hasta_llegar_y_sigue_hasta_t_max(
        identificador, piloto_matriz, sin_corte_matriz, comun, protocolo):
    """La gemela sin corte vuela lo MISMO que la principal hasta el primer
    ingreso en delta (mismas semillas, mismo codigo) y despues sigue hasta
    t_max. El alcance se recupera a posteriori con d_min <= delta."""
    _, env_p, ep_p, _ = correr(identificador, piloto_matriz, comun, protocolo)
    _, env_s, ep_s, _ = correr(identificador + '__sin_corte',
                               sin_corte_matriz, comun, protocolo)
    assert env_p.protocolo.corte_al_llegar and not env_s.protocolo.corte_al_llegar
    assert not ep_s.exito and ep_s.truncado
    assert ep_s.t_final >= protocolo.t_max
    n = len(ep_p.acciones)
    assert ep_s.acciones[:n] == ep_p.acciones
    assert env_s.trayectoria[:len(env_p.trayectoria)] == env_p.trayectoria
    s = sensibilidad_delta(ep_s, (protocolo.delta,), env_s.trayectoria)
    assert s['exito_3m'] == ep_p.exito
    if ep_p.exito:
        assert s['t_3m'] == ep_p.t_loc
        assert len(ep_s.acciones) > n


def test_sin_corte_entorno_con_corte_se_rechaza(piloto_matriz, sin_corte_matriz,
                                                 comun, protocolo):
    principal = piloto_matriz['piloto__mapa1__ruido0__polilla__rep000']
    gemela = sin_corte_matriz['piloto__mapa1__ruido0__polilla__rep000__sin_corte']
    env = crear_entorno(principal, comun, protocolo, piloto(comun))
    with pytest.raises(ValueError):
        ejecutar(gemela, env, protocolo)
    env = crear_entorno(gemela, comun, protocolo, piloto(comun))
    with pytest.raises(ValueError):
        ejecutar(principal, env, protocolo)


# -- sensibilidad a delta -----------------------------------------------------

def _obs(t, x, y):
    return Observacion(posicion=(x, y, 10.0), celda=(0, 0), lectura=0.0,
                       viento=None, t=t)


def test_sensibilidad_con_puntos_conocidos():
    ep = Episodio(clave=ClaveCorrida('lawnmower', 1, 0, 0, 'piloto'), fuente=(0.0, 0.0))
    ep.observaciones = [_obs(0.0, 10.0, 0.0), _obs(2.0, 4.5, 0.0), _obs(4.0, 3.5, 0.0)]
    ep.t_final, ep.posicion_final = 6.0, (6.0, 0.0)
    # La trayectoria fisica pasa a 2 m entre dos fines de paso: NO cuenta.
    trayectoria = [(3.0, 2.0, 0.0, 10.0)]
    s = sensibilidad_delta(ep, (4.0, 5.0), trayectoria)
    assert s['d_min'] == 3.5
    assert s['d_min_trayectoria'] == 2.0
    assert s['exito_4m'] and s['t_4m'] == 4.0
    assert s['exito_5m'] and s['t_5m'] == 2.0
    s = sensibilidad_delta(ep, (3.0,))
    assert not s['exito_3m'] and math.isnan(s['t_3m'])


def test_sensibilidad_en_el_borde_cuenta_como_exito():
    """d = r exacto es exito, como en UAVEnv (``<=``)."""
    ep = Episodio(clave=ClaveCorrida('lawnmower', 1, 0, 0, 'piloto'), fuente=(0.0, 0.0))
    ep.observaciones = [_obs(0.0, 10.0, 0.0), _obs(2.0, 4.0, 0.0)]
    ep.t_final, ep.posicion_final = 4.0, (6.0, 0.0)
    s = sensibilidad_delta(ep, (4.0,))
    assert s['exito_4m'] and s['t_4m'] == 2.0


def test_sensibilidad_coincide_con_el_exito_del_entorno(
        polilla_principal, polilla_downwash, piloto_matriz, comun, protocolo):
    """Con r = delta, la regla a posteriori reproduce el exito de UAVEnv."""
    corridas = [polilla_principal, polilla_downwash,
                correr('piloto__mapa1__ruido0__lawnmower__rep001',
                       piloto_matriz, comun, protocolo),
                correr('piloto__mapa2__ruido0__random_walk__rep000',
                       piloto_matriz, comun, protocolo)]
    assert any(ep.exito for _, _, ep, _ in corridas)
    assert not all(ep.exito for _, _, ep, _ in corridas)
    for _, env, ep, _ in corridas:
        s = sensibilidad_delta(ep, (protocolo.delta, 4.0, 5.0), env.trayectoria)
        assert s['exito_3m'] == ep.exito
        assert (s['d_min'] <= protocolo.delta) == ep.exito
        if ep.exito:
            assert s['t_3m'] == ep.t_loc
            assert s['exito_4m'] and s['t_4m'] <= ep.t_loc
            assert s['exito_5m'] and s['t_5m'] <= s['t_4m']


def test_delta_sensibilidad_del_yaml(protocolo):
    assert protocolo.delta_sensibilidad == (4.0, 5.0)


@pytest.mark.parametrize('radios', [(3.0,), (2.0, 4.0), (5.0, 4.0), (4.0, 4.0)])
def test_delta_sensibilidad_invalido(protocolo, comun, radios):
    malo = dataclasses.replace(protocolo, delta_sensibilidad=radios)
    with pytest.raises(ErrorDeConfiguracion):
        malo.validar(comun.dominio)


# -- fila y series --------------------------------------------------------------

def test_columnas_fijas_para_todas_las_estrategias(
        polilla_principal, polilla_downwash, piloto_matriz, comun, protocolo):
    """La tabla se agrega linea a linea: el encabezado no puede variar."""
    otra = correr('piloto__mapa1__ruido0__lawnmower__rep001', piloto_matriz, comun, protocolo)
    filas = [fila(c, ep, env, protocolo, e)
             for c, env, ep, e in (polilla_principal, polilla_downwash, otra)]
    assert list(filas[0]) == list(filas[1]) == list(filas[2])
    assert filas[1]['identificador'].endswith('__downwash')
    assert filas[0]['semilla_escenario'] == filas[1]['semilla_escenario']
    assert filas[0]['semilla_algoritmo'] == filas[1]['semilla_algoritmo']
    assert 'pasos_' in filas[0]['diagnostico']          # modos de la polilla
    assert json.loads(filas[2]['diagnostico']) == {}


def test_series_completas(polilla_principal):
    _, env, ep, _ = polilla_principal
    s = series(ep, env)
    assert s['trayectoria'].shape == (len(env.trayectoria), 4)
    assert s['mediciones'].shape == (len(env.mediciones), 2)
    assert s['pasos'].shape == (ep.pasos + 1, 3)
    assert list(s['acciones']) == ep.acciones


# -- registro y reanudacion ---------------------------------------------------

def test_registro_guarda_y_reanuda(tmp_path, polilla_principal, polilla_downwash, protocolo):
    reg = Registro(tmp_path, 'piloto')
    assert reg.hechas() == set()
    for c, env, ep, e in (polilla_principal, polilla_downwash):
        reg.guardar(fila(c, ep, env, protocolo, e), series(ep, env))
    # Un registro NUEVO sobre la misma carpeta (= el proceso se reinicio).
    otro = Registro(tmp_path, 'piloto')
    assert otro.hechas() == {polilla_principal[0].identificador,
                             polilla_downwash[0].identificador}
    with open(otro.ruta_tabla) as f:
        assert len(list(csv.DictReader(f))) == 2
    c, env, ep, _ = polilla_principal
    with np.load(otro.dir_series / f'{c.identificador}.npz') as npz:
        assert np.array_equal(npz['trayectoria'], series(ep, env)['trayectoria'])
    assert not list(otro.dir_series.glob('*.tmp.npz'))


def test_registro_no_duplica(tmp_path, polilla_principal, protocolo):
    reg = Registro(tmp_path, 'piloto')
    c, env, ep, e = polilla_principal
    reg.guardar(fila(c, ep, env, protocolo, e), series(ep, env))
    with pytest.raises(ValueError, match='ya esta'):
        reg.guardar(fila(c, ep, env, protocolo, e), series(ep, env))


def test_registro_rechaza_otras_columnas(tmp_path, polilla_principal, protocolo):
    reg = Registro(tmp_path, 'piloto')
    c, env, ep, e = polilla_principal
    f = fila(c, ep, env, protocolo, e)
    reg.guardar(f, series(ep, env))
    g = dict(f, identificador='otra', columna_nueva=1)
    with pytest.raises(ValueError, match='columnas'):
        reg.guardar(g, series(ep, env))


def test_manifiesto_bloquea_reanudar_con_otra_configuracion(tmp_path, protocolo):
    base = {'git_commit': 'a', 'git_sucio': False, 'configuracion_sha256': {'p': '1'},
            'modelos_dqn': 'm', 'modelos_dqn_sha256': {'m1': 'x'}, 'semilla_maestra': 1}
    reg = Registro(tmp_path, 'piloto')
    reg.abrir(base)
    reg.abrir(dict(base, git_commit='b'))            # otro commit: se permite
    for campo, valor in (('configuracion_sha256', {'p': '2'}),
                         ('modelos_dqn_sha256', {'m1': 'y'}),
                         ('semilla_maestra', 2)):
        with pytest.raises(ErrorDeManifiesto):
            reg.abrir(dict(base, **{campo: valor}))
    reg.abrir(dict(base, semilla_maestra=2), forzar=True)
    datos = json.loads(reg.ruta_manifiesto.read_text())
    assert [h['git_commit'] for h in datos['historial']] == ['a', 'b', 'a']
    assert datos['historial'][-1]['forzado'] == ['semilla_maestra']


def test_manifiesto_real(tmp_path, protocolo):
    from pathlib import Path
    repo = Path(__file__).resolve().parents[3]
    m = manifiesto(protocolo, repo, tmp_path)
    assert 'protocolo.yaml' in m['configuracion_sha256']
    assert m['semilla_maestra'] == protocolo.semilla_maestra
    assert m['modelos_dqn_sha256'] == {}
