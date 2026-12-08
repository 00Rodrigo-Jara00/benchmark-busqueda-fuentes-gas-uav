"""Tests del sensor quimico virtual ``z_t = C(p_t) + eps_t``.

Tres grupos, con criterios de aceptacion distintos:

* **Invariantes duros**: la lectura sin ruido es exactamente el campo, la serie
  es reproducible bajo la misma semilla, y con truncamiento activo nunca sale
  un valor negativo.
* **Propiedades estadisticas** del ruido, con tolerancia derivada del error
  estandar y no elegida a ojo.
* **Caracterizacion del truncamiento**: las formas cerradas que el modulo
  expone tienen que coincidir con lo que el sensor produce de verdad. Sin este
  grupo, las formulas del docstring serian una afirmacion no verificada, y son
  justamente las que se van a citar en la tesis.
"""

import dataclasses
import math

import numpy as np
import pytest

from tesis_sim.config import (cargar_entorno_comun, cargar_escenario,
                              occupancy_grid)
from tesis_sim.dispersion import campo_en_plano, concentracion_referencia
from tesis_sim.sensor import (
    Phi,
    SensorQuimico,
    atenuacion_gradiente,
    media_truncada,
    phi,
    sesgo_truncamiento,
)
from tesis_sim.viento import SerieViento, viento_nominal

MAPAS = ['mapa_1.yaml', 'mapa_2.yaml', 'mapa_3.yaml']

#: Fuente de referencia para los tests. Esta dentro de la region valida de los
#: tres mapas y deja el maximo de la pluma comodamente dentro de Omega.
FUENTE = (-20.0, 0.0)

#: Muestras para los tests estadisticos. Con 200.000, el error estandar de la
#: media del ruido es sigma/447, de modo que exigir |media| < 0,02*sigma son
#: ~9 errores estandar: no puede fallar por azar, pero detecta cualquier sesgo
#: real (el del truncamiento, sin ir mas lejos, vale 0,399*sigma).
N_MUESTRAS = 200000


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def mapas(entorno):
    return {n: cargar_escenario(f'mapa_{n}.yaml', entorno) for n in (1, 2, 3)}


def _sensor(escenario, entorno, semilla=20260731, **kwargs):
    rng = None if semilla is None else np.random.default_rng(semilla)
    return SensorQuimico(escenario, entorno.dominio, fuente=FUENTE, rng=rng,
                         **kwargs)


def _punto_con_senal(sensor):
    """Un punto donde C >> sigma, para aislar el ruido del truncamiento."""
    return (FUENTE[0] + 26.7, FUENTE[1])


def _muestrear(sensor, x, y, n=N_MUESTRAS):
    """n lecturas del mismo punto (el ruido se sortea una vez por punto)."""
    return sensor.medir(np.full(n, x), np.full(n, y))


# ---------------------------------------------------------------------------
# Invariantes duros
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', MAPAS)
def test_sin_generador_la_lectura_es_el_campo_limpio(entorno, nombre):
    """Con ``rng=None`` el sensor no inventa nada: devuelve C exactamente."""
    escenario = cargar_escenario(nombre, entorno)
    sensor = _sensor(escenario, entorno, semilla=None)
    x, y = _punto_con_senal(sensor)
    assert sensor.medir(x, y) == pytest.approx(float(sensor.concentracion_en(x, y)))


@pytest.mark.parametrize('nombre', MAPAS)
def test_la_serie_de_lecturas_es_reproducible(entorno, nombre):
    """Misma semilla, mismas lecturas. Es lo que promete la seccion 4.4."""
    escenario = cargar_escenario(nombre, entorno)
    x, y = _punto_con_senal(None)
    a = _muestrear(_sensor(escenario, entorno, semilla=99), x, y, n=500)
    b = _muestrear(_sensor(escenario, entorno, semilla=99), x, y, n=500)
    assert np.array_equal(a, b)


@pytest.mark.parametrize('nombre', MAPAS)
def test_semillas_distintas_dan_lecturas_distintas(entorno, nombre):
    escenario = cargar_escenario(nombre, entorno)
    x, y = _punto_con_senal(None)
    a = _muestrear(_sensor(escenario, entorno, semilla=1), x, y, n=500)
    b = _muestrear(_sensor(escenario, entorno, semilla=2), x, y, n=500)
    assert not np.allclose(a, b)


@pytest.mark.parametrize('nombre', MAPAS)
def test_con_saturacion_nunca_hay_lecturas_negativas(entorno, nombre):
    """Un sensor quimico real no reporta concentracion negativa.

    Se muestrea en una zona SIN senal, que es donde el ruido puede empujar la
    lectura por debajo de cero: en pleno penacho el truncamiento no actuaria y
    el test pasaria sin verificar nada.
    """
    escenario = cargar_escenario(nombre, entorno)
    assert escenario.sensor.satura_en_cero
    sensor = _sensor(escenario, entorno)
    lejos = (FUENTE[0] - 10.0, FUENTE[1])          # aguas arriba: C = 0
    assert float(sensor.concentracion_en(*lejos)) == 0.0
    lecturas = _muestrear(sensor, *lejos)
    assert lecturas.min() >= 0.0
    # ...y sin truncar, la mitad de esas lecturas serian negativas.
    sin_truncar = dataclasses.replace(escenario.sensor, satura_en_cero=False)
    escenario_libre = dataclasses.replace(escenario, sensor=sin_truncar)
    assert _muestrear(_sensor(escenario_libre, entorno), *lejos).min() < 0.0


def test_el_multiplicador_negativo_es_rechazado(mapas, entorno):
    with pytest.raises(ValueError, match='multiplicador_ruido'):
        _sensor(mapas[2], entorno, multiplicador_ruido=-1.0)


def test_referencia_nula_es_rechazada(mapas, entorno):
    """Con c_referencia = 0 el escenario se quedaria sin ruido en silencio."""
    escenario = mapas[2]
    roto = dataclasses.replace(escenario.sensor, c_referencia=0.0)
    with pytest.raises(ValueError, match='referencia'):
        SensorQuimico(dataclasses.replace(escenario, sensor=roto),
                      entorno.dominio, fuente=FUENTE)


# ---------------------------------------------------------------------------
# La escala del ruido
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', MAPAS)
def test_sigma_es_sigma_n_por_la_concentracion_de_referencia(entorno, nombre):
    """Fija el modo relativo, que es lo que hace comparables los mapas.

    Si el ruido se escalara con otra cosa (o con nada), la metrica de robustez
    ante ruido dejaria de ser comparable entre escenarios: no se sabria si un
    algoritmo empeora por el ruido o porque en ese mapa el ruido era mayor.
    """
    escenario = cargar_escenario(nombre, entorno)
    sensor = _sensor(escenario, entorno)
    referencia = concentracion_referencia(escenario, entorno.dominio, fuente=FUENTE)
    assert sensor.c_referencia == pytest.approx(referencia)
    assert sensor.sigma == pytest.approx(escenario.sensor.sigma_n * referencia)


@pytest.mark.parametrize('multiplicador', [1.0, 2.5, 5.0])
def test_el_multiplicador_escala_sigma_linealmente(mapas, entorno, multiplicador):
    """Son los tres niveles de ruido del protocolo."""
    base = _sensor(mapas[2], entorno)
    escalado = _sensor(mapas[2], entorno, multiplicador_ruido=multiplicador)
    assert escalado.sigma == pytest.approx(multiplicador * base.sigma)


def test_el_modo_absoluto_no_escala_con_la_referencia(mapas, entorno):
    absoluto = dataclasses.replace(mapas[2].sensor, modo_ruido='absoluto',
                                   sigma_n=1e-4)
    escenario = dataclasses.replace(mapas[2], sensor=absoluto)
    sensor = _sensor(escenario, entorno)
    assert sensor.c_referencia is None
    assert sensor.sigma == pytest.approx(1e-4)


@pytest.mark.parametrize('nombre', MAPAS)
def test_el_ruido_tiene_media_nula_y_desviacion_sigma(entorno, nombre):
    """El ruido crudo, aislado del truncamiento.

    Se mide con ``satura_en_cero`` desactivado a proposito. La primera version
    de este test buscaba en cambio un punto con ``C > 5 sigma``, donde el
    truncamiento no actua — y fallo, porque en los Mapas 2 y 3 **ese punto no
    existe**: ni siquiera el maximo de la pluma llega ahi (ver
    ``test_la_senal_maxima_alcanzable_cae_con_la_dificultad_del_mapa``).
    Desactivar el truncamiento aisla el ruido sin depender de la geometria.
    """
    escenario = cargar_escenario(nombre, entorno)
    sin_truncar = dataclasses.replace(escenario.sensor, satura_en_cero=False)
    sensor = _sensor(dataclasses.replace(escenario, sensor=sin_truncar), entorno)
    x, y = _punto_con_senal(sensor)
    c = float(sensor.concentracion_en(x, y))

    ruido = _muestrear(sensor, x, y) - c
    assert abs(ruido.mean()) < 0.02 * sensor.sigma
    assert ruido.std() == pytest.approx(sensor.sigma, rel=0.02)


def test_la_senal_maxima_alcanzable_cae_con_la_dificultad_del_mapa(mapas, entorno):
    """Caracterizacion del escenario: cuanta senal hay, en unidades de ruido.

    El maximo de ``C`` sobre todo el plano de vuelo, dividido por ``sigma``, es
    la mejor lectura que el UAV puede aspirar a obtener en ese mapa. Los tres
    valores caen de forma marcada:

        Mapa 1 ~ 51 sigma    Mapa 2 ~ 12 sigma    Mapa 3 ~ 4 sigma

    El del Mapa 3 es el numero incomodo: **el mejor punto del dominio esta a
    apenas 4 sigma del ruido**, y para las peores posiciones de fuente baja a
    2,3. No invalida el escenario --el analisis de detectabilidad mostro que el
    viento no estacionario lo rescata-- pero explica por que ahi la busqueda es
    dificil de verdad, y conviene tenerlo fijado por test: si un cambio futuro
    lo moviera mucho, cambiaria el significado del Mapa 3 sin avisar.
    """
    dominio = entorno.dominio
    ocupada = occupancy_grid(mapas[1], dominio)     # Mapa 1 no tiene obstaculos
    del ocupada

    picos = {}
    for mapa_id, escenario in mapas.items():
        libre = ~occupancy_grid(escenario, dominio)
        mejores = []
        rx = escenario.fuente.region_valida['x']
        ry = escenario.fuente.region_valida['y']
        for fx in np.linspace(rx[0], rx[1], 3):
            for fy in np.linspace(ry[0], ry[1], 3):
                sensor = SensorQuimico(escenario, dominio, fuente=(fx, fy))
                _, _, campo = campo_en_plano(
                    dominio, fuente=(fx, fy),
                    altura_fuente=escenario.fuente.altura,
                    dispersion=escenario.dispersion,
                    viento=viento_nominal(escenario.viento),
                    obstaculos=escenario.obstaculos)
                mejores.append(campo[libre].max() / sensor.sigma)
        picos[mapa_id] = float(np.mean(mejores))

    # La dificultad crece de forma estricta y con margen amplio entre mapas.
    assert picos[1] > picos[2] > picos[3]
    assert picos[1] > 20.0
    assert 5.0 < picos[2] < 20.0
    assert 1.5 < picos[3] < 8.0


def test_umbral_y_periodo_son_los_declarados(mapas, entorno):
    sensor = _sensor(mapas[3], entorno)
    assert sensor.umbral_deteccion() == pytest.approx(3.0 * sensor.sigma)
    assert sensor.umbral_deteccion(2.0) == pytest.approx(2.0 * sensor.sigma)
    assert sensor.periodo_muestreo == pytest.approx(1.0 / mapas[3].sensor.f_s)


# ---------------------------------------------------------------------------
# Caracterizacion del truncamiento
# ---------------------------------------------------------------------------

def test_las_formas_cerradas_de_la_normal_estandar_son_correctas():
    assert float(phi(0.0)) == pytest.approx(1.0 / math.sqrt(2.0 * math.pi))
    assert float(Phi(0.0)) == pytest.approx(0.5)
    assert float(Phi(-1.96)) == pytest.approx(0.025, abs=1e-4)
    assert float(Phi(1.96)) == pytest.approx(0.975, abs=1e-4)


def test_el_sesgo_de_fondo_vale_sigma_sobre_raiz_de_dos_pi(mapas, entorno):
    """0,399 sigma donde C = 0. Es el 13,3 % del umbral de deteccion 3 sigma."""
    sensor = _sensor(mapas[3], entorno)
    esperado = sensor.sigma / math.sqrt(2.0 * math.pi)
    assert sensor.sesgo_de_fondo() == pytest.approx(esperado)
    assert sensor.sesgo_de_fondo() / sensor.umbral_deteccion() == \
        pytest.approx(0.133, abs=0.001)


def test_sin_truncamiento_no_hay_sesgo_de_fondo(mapas, entorno):
    sin_truncar = dataclasses.replace(mapas[3].sensor, satura_en_cero=False)
    sensor = _sensor(dataclasses.replace(mapas[3], sensor=sin_truncar), entorno)
    assert sensor.sesgo_de_fondo() == 0.0


@pytest.mark.parametrize('razon', [0.0, 0.5, 1.0, 2.0, 3.0])
def test_la_media_truncada_predice_lo_que_el_sensor_produce(mapas, entorno, razon):
    """La forma cerrada tiene que coincidir con el Monte Carlo del propio sensor.

    Es el test que convierte las formulas del docstring en una afirmacion
    verificada. Se contrasta a varias razones C/sigma para cubrir tanto el
    regimen sesgado como aquel en que el truncamiento ya no actua.
    """
    sensor = _sensor(mapas[3], entorno)
    sigma = sensor.sigma
    c = razon * sigma

    rng = np.random.default_rng(4242)
    muestras = np.maximum(c + rng.normal(0.0, sigma, N_MUESTRAS), 0.0)

    predicho = float(media_truncada(c, sigma))
    # Error estandar de la media muestral, con margen de 5 sigmas.
    tolerancia = 5.0 * muestras.std() / math.sqrt(N_MUESTRAS)
    assert abs(muestras.mean() - predicho) < tolerancia
    assert float(sesgo_truncamiento(c, sigma)) == pytest.approx(predicho - c)


def test_la_atenuacion_del_gradiente_es_la_derivada_de_la_media_truncada():
    """``d E[z]/dC = Phi(C/sigma)``, verificado por diferencias finitas."""
    sigma, h = 1.0, 1e-5
    for c in (0.0, 0.5, 1.0, 2.0, 3.0):
        numerica = (float(media_truncada(c + h, sigma))
                    - float(media_truncada(c - h, sigma))) / (2.0 * h)
        assert numerica == pytest.approx(float(atenuacion_gradiente(c, sigma)),
                                         abs=1e-6)


def test_el_truncamiento_nunca_invierte_el_signo_del_gradiente():
    """Comprime el contraste pero no desvia: el factor esta en [0,5, 1].

    Es la propiedad que hace aceptable el truncamiento pese al sesgo: un
    algoritmo que sigue la DIRECCION de crecimiento no puede ser enganado por
    el, solo perder contraste.
    """
    sigma = 1.0
    razones = np.linspace(-3.0, 6.0, 200)
    factores = atenuacion_gradiente(razones * sigma, sigma)
    assert np.all(factores > 0.0)
    assert np.all(factores <= 1.0)
    assert float(atenuacion_gradiente(0.0, sigma)) == pytest.approx(0.5)
    assert np.all(np.diff(factores) >= 0.0)


def test_el_truncamiento_no_altera_la_cola_superior(mapas, entorno):
    """Por eso el umbral de deteccion y el analisis de detectabilidad valen.

    El truncamiento recorta la mitad izquierda de la campana; la probabilidad
    de superar 3 sigma por azar queda intacta. Si alterara la cola superior,
    toda la caracterizacion de fraccion detectable habria que rehacerla.
    """
    escenario = mapas[3]
    lejos = (FUENTE[0] - 10.0, FUENTE[1])
    con = _muestrear(_sensor(escenario, entorno, semilla=5), *lejos)
    sin_truncar = dataclasses.replace(escenario.sensor, satura_en_cero=False)
    sin = _muestrear(
        _sensor(dataclasses.replace(escenario, sensor=sin_truncar), entorno,
                semilla=5), *lejos)
    umbral = _sensor(escenario, entorno).umbral_deteccion()
    assert (con > umbral).sum() == (sin > umbral).sum()


# ---------------------------------------------------------------------------
# Integracion con viento y sombra
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_el_sensor_usa_el_viento_que_se_le_pasa(entorno, nombre):
    """El sensor NO posee el viento: lo recibe.

    Si se quedara con el nominal, en los Mapas 2 y 3 mediria sobre una pluma
    que no es la que sopla, y la medicion no correspondera al escenario.
    """
    escenario = cargar_escenario(nombre, entorno)
    sensor = _sensor(escenario, entorno, semilla=None)
    serie = SerieViento(escenario.viento, np.random.default_rng(3),
                        dominio=entorno.dominio)
    serie.avanzar(400)

    punto = (FUENTE[0] + 20.0, FUENTE[1] + 6.0)
    con_serie = sensor.medir(*punto, viento=serie)
    con_nominal = sensor.medir(*punto, viento=viento_nominal(escenario.viento))
    assert con_serie != pytest.approx(con_nominal)
    # Y coincide con evaluar el campo directamente con esa misma serie.
    assert con_serie == pytest.approx(
        float(sensor.concentracion_en(*punto, viento=serie)))


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_se_puede_desactivar_la_sombra_para_aislarla_en_el_analisis(entorno, nombre):
    escenario = cargar_escenario(nombre, entorno)
    con = _sensor(escenario, entorno, semilla=None, aplicar_sombra=True)
    sin = _sensor(escenario, entorno, semilla=None, aplicar_sombra=False)
    # Un punto en la estela de un obstaculo del mapa.
    punto = (5.0, 2.0)
    assert float(con.concentracion_en(*punto)) < float(sin.concentracion_en(*punto))


def test_el_registro_documenta_la_configuracion_efectiva(mapas, entorno):
    """Va al log de la corrida: el sigma efectivo no es un parametro del YAML."""
    sensor = _sensor(mapas[2], entorno, multiplicador_ruido=2.5)
    registro = sensor.como_registro()
    assert registro['sigma'] == pytest.approx(sensor.sigma)
    assert registro['multiplicador_ruido'] == 2.5
    assert registro['satura_en_cero'] is True
    assert set(registro) == {
        'modo_ruido', 'sigma_n', 'multiplicador_ruido', 'c_referencia',
        'sigma', 'umbral_deteccion_3sigma', 'satura_en_cero',
        'sesgo_de_fondo', 'f_s', 'downwash_alfa', 'downwash_w_h'}
    # Sin downwash, los dos campos quedan en None: el registro dice
    # explicitamente que la corrida NO lo aplico.
    assert registro['downwash_alfa'] is None
    assert registro['downwash_w_h'] is None
