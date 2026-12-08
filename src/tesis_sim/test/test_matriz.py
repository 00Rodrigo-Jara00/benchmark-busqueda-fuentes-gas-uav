"""Tests de la matriz experimental de E6 (tesis_sim/matriz.py).

Protegen lo que, de romperse, invalidaria E6 en silencio: que falten o sobren
corridas, que dos corridas compartan nombre (una pisaria a la otra en disco),
que las gemelas con downwash no compartan semillas con su corrida principal
(se pierde el pareo) o que una interrupcion deje la matriz desbalanceada.
"""

from collections import Counter

import pytest

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.matriz import (enumerar, enumerar_downwash_niveles, enumerar_sin_corte,
                              reps_de_fase)
from tesis_sim.semillas import derivar


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(entorno):
    return cargar_protocolo('protocolo.yaml', entorno)


@pytest.fixture(scope='module')
def matrices(protocolo, entorno):
    return {f: enumerar(protocolo, f, entorno) for f in ('piloto', 'formal')}


def test_tamano_de_la_matriz_coincide_con_lo_comprometido(matrices, protocolo):
    """180 + 45 en el piloto, 1080 + 270 en la formal: 1575 en total."""
    for fase, n_principal, n_dw in (('piloto', 180, 45), ('formal', 1080, 270)):
        corridas = matrices[fase]
        principal = [c for c in corridas if not c.downwash]
        downwash = [c for c in corridas if c.downwash]
        assert len(principal) == n_principal == protocolo.total_corridas(fase)
        assert len(downwash) == n_dw == protocolo.total_corridas_downwash(fase)
    assert sum(len(m) for m in matrices.values()) == 1575


def test_identificadores_unicos(matrices):
    ids = [c.identificador for m in matrices.values() for c in m]
    assert len(ids) == len(set(ids))


def test_solo_estrategias_del_protocolo(matrices, protocolo):
    """polilla_surge (variante B) queda FUERA de E6."""
    ids = {c.clave.estrategia for m in matrices.values() for c in m}
    assert ids == {e.id for e in protocolo.estrategias}
    assert 'polilla_surge' not in ids


def test_tradicionales_solo_en_el_nivel_nominal(matrices, protocolo):
    for c in matrices['formal']:
        e = protocolo.estrategia(c.clave.estrategia)
        if not e.usa_sensor:
            assert c.clave.nivel_ruido_idx == 0 and c.multiplicador_ruido == 1.0
            assert not c.downwash


def test_inteligentes_en_los_tres_niveles(matrices, protocolo):
    niveles = Counter(
        (c.clave.estrategia, c.clave.nivel_ruido_idx)
        for c in matrices['formal'] if not c.downwash)
    for e in protocolo.estrategias:
        if e.usa_sensor:
            for i in range(len(protocolo.multiplicadores_ruido)):
                assert niveles[(e.id, i)] == 3 * 30


def test_multiplicador_corresponde_al_indice(matrices, protocolo):
    for c in matrices['formal']:
        assert c.multiplicador_ruido == \
            protocolo.multiplicadores_ruido[c.clave.nivel_ruido_idx]


def test_mapa_yaml_e_id_coinciden(matrices):
    for c in matrices['formal']:
        assert c.mapa_yaml == f'mapa_{c.clave.mapa_id}.yaml'


def test_cada_downwash_tiene_su_gemela_con_las_mismas_semillas(matrices, protocolo):
    """La gemela comparte clave, y por lo tanto escenario Y algoritmo."""
    for corridas in matrices.values():
        principales = {c.clave: c for c in corridas if not c.downwash}
        for c in corridas:
            if not c.downwash:
                continue
            gemela = principales[c.clave]
            assert gemela.multiplicador_ruido == c.multiplicador_ruido
            assert gemela.mapa_yaml == c.mapa_yaml
            a = derivar(protocolo.semilla_maestra, c.clave).entropia_documentada()
            b = derivar(protocolo.semilla_maestra, gemela.clave).entropia_documentada()
            assert a == b


def test_downwash_solo_nivel_nominal_y_con_sensor(matrices, protocolo):
    for c in matrices['formal']:
        if c.downwash:
            assert protocolo.estrategia(c.clave.estrategia).usa_sensor
            assert c.multiplicador_ruido == 1.0


def test_fase_en_la_clave(matrices):
    for fase, corridas in matrices.items():
        assert {c.clave.fase for c in corridas} == {fase}
        assert {c.clave.repeticion for c in corridas} == \
            set(range(30 if fase == 'formal' else 5))


def test_repeticion_por_fuera_toda_interrupcion_deja_bloques_completos(matrices):
    """Si E6 se corta tras k repeticiones completas, cada celda tiene k."""
    corridas = matrices['formal']
    reps = [c.clave.repeticion for c in corridas]
    assert reps == sorted(reps)
    por_rep = Counter(reps)
    assert set(por_rep.values()) == {len(corridas) // 30}


def test_enumeracion_determinista(protocolo, entorno, matrices):
    assert enumerar(protocolo, 'formal', entorno) == matrices['formal']


def test_sin_downwash(protocolo, entorno):
    corridas = enumerar(protocolo, 'piloto', entorno, incluir_downwash=False)
    assert len(corridas) == 180 and not any(c.downwash for c in corridas)


def test_fase_de_entrenamiento_no_es_de_e6(protocolo, entorno):
    with pytest.raises(ValueError):
        enumerar(protocolo, 'entrenamiento', entorno)
    with pytest.raises(ValueError):
        reps_de_fase(protocolo, 'otra')


def test_sin_corte_una_gemela_por_cada_principal(matrices, protocolo, entorno):
    """Experimento adicional: las 1080 principales de la formal, con la
    MISMA clave (mismas semillas), sin downwash y con otro identificador."""
    gemelas = enumerar_sin_corte(protocolo, 'formal', entorno)
    principales = [c for c in matrices['formal'] if not c.downwash]
    assert len(gemelas) == len(principales) == 1080
    assert [g.clave for g in gemelas] == [c.clave for c in principales]
    assert all(g.sin_corte and not g.downwash for g in gemelas)
    assert all(g.subexperimento == 'sin_corte' for g in gemelas)
    assert all(g.identificador == c.identificador + '__sin_corte'
               for g, c in zip(gemelas, principales))
    todos = {c.identificador for c in matrices['formal']}
    assert not todos & {g.identificador for g in gemelas}


def test_downwash_niveles_completa_el_cruce_sin_tocar_la_formal(matrices, protocolo, entorno):
    """Experimento adicional: 3 estrategias con sensor x 3 mapas x los 2
    niveles que el sub-experimento no cubre x 30 = 540 gemelas, cada una con la
    clave de una corrida PRINCIPAL de la formal y sin chocar con ningun
    identificador de la formal."""
    gemelas = enumerar_downwash_niveles(protocolo, 'formal', entorno)
    assert len(gemelas) == 540
    principales = {c.clave: c for c in matrices['formal'] if not c.downwash}
    assert all(g.downwash and not g.sin_corte for g in gemelas)
    assert all(g.clave in principales for g in gemelas)
    assert {g.clave.nivel_ruido_idx for g in gemelas} == {1, 2}
    assert {g.clave.estrategia for g in gemelas} == {
        e.id for e in protocolo.estrategias if e.usa_sensor}
    assert all(g.multiplicador_ruido == principales[g.clave].multiplicador_ruido
               for g in gemelas)
    assert not {g.identificador for g in gemelas} & {c.identificador
                                                    for c in matrices['formal']}
    # junto con las 270 de la formal, el cruce downwash x nivel queda completo
    dw = [c for c in matrices['formal'] if c.downwash] + list(gemelas)
    assert Counter(c.clave.nivel_ruido_idx for c in dw) == {0: 270, 1: 270, 2: 270}
