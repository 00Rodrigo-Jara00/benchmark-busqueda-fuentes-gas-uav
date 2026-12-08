"""Tests de la gestion determinista de semillas.

El invariante mas importante que se verifica aqui es el **pareo**: que las seis
estrategias enfrenten la misma instancia de escenario en la misma repeticion.
Si eso se rompe, el Wilcoxon pareado del Modulo 4 queda mal especificado y los
resultados de la tesis serian invalidos sin que nada falle visiblemente.
"""

import numpy as np
import pytest

from tesis_sim.semillas import (
    FASES,
    ClaveCorrida,
    FLUJOS_ALGORITMO,
    FLUJOS_ESCENARIO,
    derivar,
    etiqueta_a_entero,
    tabla_de_semillas,
)

MAESTRA = 20260728


def _muestra(semillas, flujo, n=5):
    return semillas.rng(flujo).random(n).tolist()


def test_derivacion_es_determinista():
    clave = ClaveCorrida('dqn', mapa_id=2, nivel_ruido_idx=1, repeticion=7)
    a = derivar(MAESTRA, clave)
    b = derivar(MAESTRA, clave)
    for flujo in FLUJOS_ESCENARIO + FLUJOS_ALGORITMO:
        assert _muestra(a, flujo) == _muestra(b, flujo)


def test_escenario_es_identico_entre_estrategias():
    """Pareo: misma instancia del problema para todas las estrategias."""
    estrategias = ['lawnmower', 'random_walk', 'polilla', 'dqn', 'kld_clustering']
    referencia = None
    for estrategia in estrategias:
        clave = ClaveCorrida(estrategia, mapa_id=1, nivel_ruido_idx=0, repeticion=3)
        semillas = derivar(MAESTRA, clave)
        actual = {f: _muestra(semillas, f) for f in FLUJOS_ESCENARIO}
        if referencia is None:
            referencia = actual
        else:
            assert actual == referencia, (
                f'{estrategia} recibio un escenario distinto: el pareo del '
                'Wilcoxon quedaria mal especificado.')


def test_algoritmo_difiere_entre_estrategias():
    """La estocasticidad interna si debe ser independiente por estrategia."""
    a = derivar(MAESTRA, ClaveCorrida('random_walk', 1, 0, 3))
    b = derivar(MAESTRA, ClaveCorrida('dqn', 1, 0, 3))
    for flujo in FLUJOS_ALGORITMO:
        assert _muestra(a, flujo) != _muestra(b, flujo)


def test_escenario_difiere_entre_repeticiones():
    a = derivar(MAESTRA, ClaveCorrida('dqn', 1, 0, 0))
    b = derivar(MAESTRA, ClaveCorrida('dqn', 1, 0, 1))
    for flujo in FLUJOS_ESCENARIO:
        assert _muestra(a, flujo) != _muestra(b, flujo)


def test_escenario_difiere_entre_mapas_y_niveles_y_fases():
    base = derivar(MAESTRA, ClaveCorrida('dqn', 1, 0, 0, 'formal'))
    variantes = [
        ClaveCorrida('dqn', 2, 0, 0, 'formal'),
        ClaveCorrida('dqn', 1, 1, 0, 'formal'),
        ClaveCorrida('dqn', 1, 0, 0, 'piloto'),
    ]
    for clave in variantes:
        otra = derivar(MAESTRA, clave)
        assert _muestra(base, 'fuente') != _muestra(otra, 'fuente')


def test_flujos_son_mutuamente_independientes():
    semillas = derivar(MAESTRA, ClaveCorrida('polilla', 1, 0, 0))
    muestras = [tuple(_muestra(semillas, f, 20))
                for f in FLUJOS_ESCENARIO + FLUJOS_ALGORITMO]
    assert len(set(muestras)) == len(muestras)


def test_semilla_maestra_distinta_cambia_todo():
    clave = ClaveCorrida('dqn', 1, 0, 0)
    a = derivar(MAESTRA, clave)
    b = derivar(MAESTRA + 1, clave)
    assert _muestra(a, 'fuente') != _muestra(b, 'fuente')


def test_etiqueta_a_entero_es_estable_entre_procesos():
    """Regresion: valores fijados para detectar cambios en la derivacion.

    Si este test falla, TODAS las semillas del benchmark cambiaron y los
    resultados ya recolectados dejan de ser replicables con el codigo nuevo.
    """
    assert etiqueta_a_entero('dqn') == 0xb7aa44480c41bb68
    assert etiqueta_a_entero('') != etiqueta_a_entero('dqn')


def test_identificador_es_nombre_de_archivo_valido():
    clave = ClaveCorrida('kld_clustering', 3, 2, 12, 'formal')
    assert clave.identificador == 'formal__mapa3__ruido2__kld_clustering__rep012'


@pytest.mark.parametrize('kwargs', [
    {'fase': 'inexistente'},
    {'mapa_id': 0},
    {'nivel_ruido_idx': -1},
    {'repeticion': -1},
])
def test_clave_rechaza_valores_invalidos(kwargs):
    base = {'estrategia': 'dqn', 'mapa_id': 1,
            'nivel_ruido_idx': 0, 'repeticion': 0}
    base.update(kwargs)
    with pytest.raises(ValueError):
        ClaveCorrida(**base)


def test_tabla_de_semillas_no_tiene_colisiones():
    filas = tabla_de_semillas(
        MAESTRA,
        estrategias=['lawnmower', 'polilla', 'dqn'],
        mapas=[1, 2, 3],
        niveles_ruido=[0, 1, 2],
        repeticiones=30,
    )
    assert len(filas) == 3 * 3 * 3 * 30
    assert len({f['identificador'] for f in filas}) == len(filas)
    # Las semillas de algoritmo deben ser todas distintas entre corridas.
    assert len({f['semilla_algoritmo'] for f in filas}) == len(filas)
    # Las de escenario se repiten a proposito: una por (mapa, ruido, rep),
    # compartida por las tres estrategias.
    assert len({f['semilla_escenario'] for f in filas}) == 3 * 3 * 30


def test_generadores_son_reproducibles_tras_reconstruir():
    """Re-ejecutar una corrida aislada reproduce su secuencia exacta."""
    clave = ClaveCorrida('dqn', 2, 1, 17)
    primera = derivar(MAESTRA, clave).rng('viento').normal(size=100)
    segunda = derivar(MAESTRA, clave).rng('viento').normal(size=100)
    np.testing.assert_array_equal(primera, segunda)


def test_la_fase_de_entrenamiento_no_altera_las_otras_y_es_disjunta():
    """La fase del DQN va al final de FASES: piloto y formal
    conservan su indice, y por lo tanto sus semillas. Y sus instancias no
    coinciden con ninguna de evaluacion con el mismo resto de la clave."""
    assert FASES[:2] == ('piloto', 'formal')
    for rep in range(5):
        vistas = set()
        for fase in FASES:
            s = derivar(MAESTRA, ClaveCorrida('dqn', 2, 0, rep, fase))
            vistas.add(tuple(float(s.rng(f).random()) for f in FLUJOS_ESCENARIO))
        assert len(vistas) == len(FASES)
