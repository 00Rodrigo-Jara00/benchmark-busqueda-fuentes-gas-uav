"""Tests de la estrategia DQN de evaluacion.

Lo central: que el agente decida en la evaluacion EXACTAMENTE como lo haria la
red del entrenamiento con el estado del entrenamiento (mismo ConstructorEstado,
mismo C_pico, misma historia, greedy). Ademas: un modelo por mapa, rechazo de
modelos equivocados, reproduccion y memoria por el camino real del benchmark.
Se usan modelos de 1 episodio (sin entrenar de verdad): lo que se prueba es la
tuberia, no la calidad del agente.
"""
import dataclasses

import numpy as np
import pytest
import torch

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.dqn_entorno import ConstructorEstado, EntornoDQN, pico_de_concentracion
from tesis_sim.dqn_estrategia import EstrategiaDQN, ruta_modelo
from tesis_sim.dqn_red import Entrenador, HiperparametrosDQN
from tesis_sim.episodio import correr_episodio, crear_estrategia, medir_memoria, reproducir
from tesis_sim.estrategia import VistaMapa
from tesis_sim.semillas import ClaveCorrida


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


def _volver_sensible(red, semilla):
    """Pesos grandes y sesgos en cero. Con un episodio de entrenamiento la red
    responde casi solo con sus sesgos (el estado es casi todo ceros) y elige
    siempre la misma accion: un test de equivalencia pasaria aunque la
    evaluacion olvidara la historia o normalizara mal rho (se comprobo por
    mutacion). Asi la decision depende de verdad del estado."""
    g = torch.Generator().manual_seed(semilla)
    with torch.no_grad():
        for nombre, p in red.named_parameters():
            if nombre.endswith('bias'):
                p.zero_()
            else:
                p.copy_(torch.randn(p.shape, generator=g) * 0.5)
        # El canal de obstaculos es constante en la corrida y, con muchos
        # unos (Mapa 2), tapa a los demas: se lo apaga en la red de PRUEBA.
        red.convs[0].weight[:, 0] = 0.0


@pytest.fixture(scope='module')
def modelos(comun, protocolo, tmp_path_factory):
    """Directorio con mapa_1/ y mapa_2/modelo_final.pt, y sus entrenadores."""
    raiz = tmp_path_factory.mktemp('dqn')
    hp = HiperparametrosDQN.desde_protocolo(protocolo, capacidad_buffer=5000)
    entrenadores = {}
    for m in (1, 2):
        ent = Entrenador(EntornoDQN(m, comun=comun, protocolo=protocolo), hp,
                         protocolo.semilla_maestra)
        ent.entrenar(1)
        _volver_sensible(ent.red, semilla=m)
        ruta = ruta_modelo(str(raiz), m)
        ruta.parent.mkdir(parents=True)
        ent.guardar_modelo(str(ruta))
        entrenadores[m] = ent
    return raiz, entrenadores


def _cfg(protocolo, directorio):
    base = protocolo.estrategia('dqn')
    params = {**base.params, 'directorio_modelos': str(directorio)}
    return dataclasses.replace(base, parametros=tuple(sorted(params.items())))


def _clave(mapa, rep=0):
    return ClaveCorrida('dqn', mapa, 0, rep, fase='piloto')


def test_esta_registrada_y_coincide_con_el_yaml(protocolo, modelos):
    estrategia = crear_estrategia(_cfg(protocolo, modelos[0]))
    assert isinstance(estrategia, EstrategiaDQN)
    assert estrategia.usa_sensor is True


def test_la_vista_del_mapa_lleva_su_id(comun, protocolo):
    for m in (1, 2, 3):
        env = EntornoDQN(m, comun=comun, protocolo=protocolo).env
        env.reset(_clave(m))
        assert VistaMapa.de_entorno(env).mapa_id == m


@pytest.mark.parametrize('mapa', [1, 2])
def test_decide_igual_que_la_red_del_entrenamiento(comun, protocolo, modelos,
                                                   mapa):
    """Corrida completa por el camino del benchmark (correr_episodio, UAVEnv,
    observaciones filtradas) y, aparte, las mismas observaciones pasadas por
    un ConstructorEstado armado como en el entrenamiento (C_pico recalculado)
    y por la red del Entrenador: las acciones deben coincidir todas."""
    raiz, entrenadores = modelos
    env = EntornoDQN(mapa, comun=comun, protocolo=protocolo).env
    ep = correr_episodio(env, crear_estrategia(_cfg(protocolo, raiz)),
                         _clave(mapa))
    red = entrenadores[mapa].red
    cons = ConstructorEstado(env.ocupada, pico_de_concentracion(
        env.escenario, env.dominio))
    acciones = []
    for k, obs in enumerate(ep.observaciones):
        cons.reiniciar(obs) if k == 0 else cons.agregar(obs)
        with torch.no_grad():
            q = red(torch.from_numpy(cons.tensor())[None])[0]
        acciones.append(int(q.argmax()))
    assert len(acciones) > 10
    # Que la red de prueba no sea una constante (si no, el test es hueco).
    # (3 y no 4 desde el arreglo del paso bloqueado: el Mapa 1 usa 3.)
    assert len(set(acciones)) >= 3
    assert acciones == ep.acciones


def test_sin_modelo_avisa_como_entrenarlo(comun, protocolo, tmp_path):
    env = EntornoDQN(1, comun=comun, protocolo=protocolo).env
    env.reset(_clave(1))
    e = EstrategiaDQN(directorio_modelos=str(tmp_path))
    with pytest.raises(FileNotFoundError, match='entrenar_dqn.py --mapa 1'):
        e.reiniciar(VistaMapa.de_entorno(env), np.random.default_rng(0))


def test_rechaza_el_modelo_de_otro_mapa(comun, protocolo, modelos, tmp_path):
    """El modelo del Mapa 1 copiado en la carpeta del Mapa 2 se rechaza."""
    raiz, _ = modelos
    destino = ruta_modelo(str(tmp_path), 2)
    destino.parent.mkdir(parents=True)
    destino.write_bytes(ruta_modelo(str(raiz), 1).read_bytes())
    env = EntornoDQN(2, comun=comun, protocolo=protocolo).env
    env.reset(_clave(2))
    e = EstrategiaDQN(directorio_modelos=str(tmp_path))
    with pytest.raises(ValueError, match='del mapa 1'):
        e.reiniciar(VistaMapa.de_entorno(env), np.random.default_rng(0))


def test_el_modelo_trae_las_constantes_del_entrenamiento(modelos):
    raiz, entrenadores = modelos
    d = torch.load(ruta_modelo(str(raiz), 2), weights_only=False)
    cons = entrenadores[2].env.constructor
    assert d['c_pico'] == cons.c_pico
    assert np.array_equal(d['ocupada'], cons.mapa > 0)
    assert d['ocupada'].any()          # el Mapa 2 tiene obstaculos
    assert d['historia'] == cons.historia


def test_no_estima_la_fuente_y_su_modelo_pesa_lo_de_la_red(comun, protocolo,
                                                          modelos):
    env = EntornoDQN(1, comun=comun, protocolo=protocolo).env
    env.reset(_clave(1))
    e = crear_estrategia(_cfg(protocolo, modelos[0]))
    e.reiniciar(VistaMapa.de_entorno(env), np.random.default_rng(0))
    assert e.estimar_fuente() is None
    n_pesos = sum(p.numel() for p in e.red.parameters())
    assert n_pesos == 3_698_856
    assert 4 * n_pesos <= e.tamano_modelo() <= 4 * n_pesos + 10_000


def test_se_reproduce_y_se_mide_su_memoria(comun, protocolo, modelos):
    """El camino de la metrica de memoria: reproduccion en el mismo proceso y
    en un programa aparte (que carga PyTorch y el modelo)."""
    cfg = _cfg(protocolo, modelos[0])
    env = EntornoDQN(1, comun=comun, protocolo=protocolo).env
    ep = correr_episodio(env, crear_estrategia(cfg), _clave(1, rep=1))
    mapa = VistaMapa.de_entorno(env)
    reproducir(crear_estrategia(cfg), ep.clave, ep.observaciones, ep.acciones,
               mapa, protocolo.semilla_maestra)
    rss = medir_memoria(cfg, ep, mapa, protocolo.semilla_maestra)
    # PyTorch pesa: muy por encima de la base comun.
    assert rss > 150 * 2**20


def test_rechaza_parametros_desconocidos():
    with pytest.raises(TypeError):
        EstrategiaDQN(inventado=1)
