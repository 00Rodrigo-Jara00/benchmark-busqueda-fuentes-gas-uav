"""Tests del generador estocastico de viento (proceso de Ornstein-Uhlenbeck).

Dos grupos, con criterios de aceptacion distintos:

* **Invariantes duros**, que deben cumplirse en toda realizacion: ``u > 0``
  siempre (aparece en el denominador de la Ecuacion 7), determinismo bajo la
  misma semilla, y saturacion --no extrapolacion-- del historial fuera de rango.
* **Propiedades estadisticas**, verificadas sobre muestras largas con tolerancia
  explicita: la distribucion estacionaria tiene que reproducir la media y la
  desviacion declaradas en el YAML, y la autocorrelacion a un ``tau`` tiene que
  valer ``exp(-1)``. Sin estos, ``sigma_u`` y ``tau_correlacion`` serian
  numeros decorativos en la configuracion en vez de parametros del modelo.
"""

import dataclasses
import math

import numpy as np
import pytest

from tesis_sim.config import (ErrorDeConfiguracion, cargar_entorno_comun,
                              cargar_escenario)
from tesis_sim.viento import SerieViento, horizonte_advectivo, viento_nominal

#: Muestras para los tests estadisticos.
N_MUESTRAS = 60000
TOL_RELATIVA = 0.03

#: Los tests estadisticos muestrean con ``dt = tau/2`` en vez de con el dt de
#: produccion (0,1 s). El motivo no es cosmetico: la precision de un estimador
#: sobre un proceso correlacionado la fija el numero de TIEMPOS DE CORRELACION
#: observados, no el numero de muestras. Con dt=0,1 s y tau=5 s (Mapa 2),
#: 60.000 muestras cubren solo 1.200 tau y el error estandar de la desviacion
#: ronda el 2%, del mismo orden que la tolerancia que se quiere verificar. Con
#: dt=tau/2 las mismas 60.000 muestras cubren 30.000 tau y el error baja a
#: ~0,4%. Muestrear mas grueso es legitimo justamente porque
#: ``test_la_estacionaria_no_depende_del_paso_de_muestreo`` demuestra aparte que
#: la distribucion no depende de dt.
PASOS_POR_TAU = 2.0


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def mapas(entorno):
    return {n: cargar_escenario(f'mapa_{n}.yaml', entorno) for n in (1, 2, 3)}


def _serie(escenario, entorno, semilla=20260731, dt=0.1):
    return SerieViento(escenario.viento, np.random.default_rng(semilla),
                       dt=dt, dominio=entorno.dominio)


def _serie_estadistica(escenario, entorno, semilla=20260731, pasos_por_tau=None):
    """Serie muestreada en unidades de tau (ver ``PASOS_POR_TAU``)."""
    pasos = PASOS_POR_TAU if pasos_por_tau is None else pasos_por_tau
    return _serie(escenario, entorno, semilla=semilla,
                  dt=escenario.viento.tau_correlacion / pasos)


def _muestrear(serie, n=N_MUESTRAS):
    u = np.empty(n)
    d = np.empty(n)
    for k in range(n):
        w = serie.avanzar()
        u[k] = w.u
        d[k] = w.direccion
    return u, d


# ---------------------------------------------------------------------------
# Invariantes duros
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('mapa', [2, 3])
def test_la_magnitud_es_siempre_estrictamente_positiva(mapas, entorno, mapa):
    """u <= 0 haria diverger la Ecuacion 7. El OU logaritmico lo impide.

    Este es el motivo por el que la magnitud NO usa un OU aditivo: siendo
    gaussiano asignaria probabilidad no nula a u <= 0, y en el Mapa 3
    (u/sigma_u = 4) eso ocurriria del orden de 100 veces a lo largo de las 1080
    corridas formales del protocolo.
    """
    u, _ = _muestrear(_serie(mapas[mapa], entorno))
    assert u.min() > 0.0


@pytest.mark.parametrize('mapa', [2, 3])
def test_la_serie_es_reproducible_bajo_la_misma_semilla(mapas, entorno, mapa):
    a, _ = _muestrear(_serie(mapas[mapa], entorno, semilla=99), n=500)
    b, _ = _muestrear(_serie(mapas[mapa], entorno, semilla=99), n=500)
    assert np.array_equal(a, b)


@pytest.mark.parametrize('mapa', [2, 3])
def test_semillas_distintas_dan_series_distintas(mapas, entorno, mapa):
    a, _ = _muestrear(_serie(mapas[mapa], entorno, semilla=1), n=500)
    b, _ = _muestrear(_serie(mapas[mapa], entorno, semilla=2), n=500)
    assert not np.allclose(a, b)


def test_el_mapa_1_produce_viento_constante(mapas, entorno):
    """Sin turbulencia la serie es exactamente el viento nominal.

    Garantiza que el Mapa 1 no herede ninguna variabilidad del generador y siga
    siendo el escenario de viento uniforme que describe la propuesta.
    """
    escenario = mapas[1]
    serie = _serie(escenario, entorno)
    nominal = viento_nominal(escenario.viento)
    u, d = _muestrear(serie, n=1000)
    assert np.all(u == nominal.u)
    assert np.all(d == nominal.direccion)


def test_edad_cero_es_el_presente(mapas, entorno):
    serie = _serie(mapas[3], entorno)
    serie.avanzar(300)
    u, d = serie.en_edad(0.0)
    assert float(u) == pytest.approx(serie.actual().u)
    assert float(d) == pytest.approx(serie.actual().direccion)


def test_el_historial_satura_en_vez_de_extrapolar(mapas, entorno):
    """Fuera de rango se devuelve el extremo, nunca una extrapolacion.

    Extrapolar un OU produciria magnitudes sin sentido fisico justo en la cola
    de la pluma, que es donde el UAV busca cuando aun no encontro nada.
    """
    serie = _serie(mapas[3], entorno)
    serie.avanzar(500)
    mas_viejo = serie.en_edad(serie.edad_maxima)
    muy_viejo = serie.en_edad(serie.edad_maxima * 10.0)
    assert float(muy_viejo[0]) == pytest.approx(float(mas_viejo[0]))
    assert float(muy_viejo[1]) == pytest.approx(float(mas_viejo[1]))
    # Una edad negativa se lee como el presente.
    negativa = serie.en_edad(-5.0)
    assert float(negativa[0]) == pytest.approx(serie.actual().u)


def test_el_historial_recuerda_lo_que_genero(mapas, entorno):
    """Consultar por edad k*dt devuelve la muestra de hace k pasos."""
    serie = _serie(mapas[3], entorno)
    generadas = [serie.avanzar().u for _ in range(50)]
    edades = np.arange(len(generadas)) * serie.dt
    u, _ = serie.en_edad(edades)
    assert np.allclose(u, generadas[::-1])


def test_turbulencia_sin_tiempo_de_correlacion_es_rechazada(mapas, entorno):
    """tau=0 degenera el OU en ruido blanco dependiente del paso de muestreo."""
    roto = dataclasses.replace(mapas[3].viento, tau_correlacion=0.0)
    with pytest.raises(ValueError, match='tau_correlacion'):
        SerieViento(roto, np.random.default_rng(0), dominio=entorno.dominio)
    with pytest.raises(ErrorDeConfiguracion, match='tau_correlacion'):
        roto.validar()


def test_el_horizonte_cubre_la_diagonal_del_dominio(mapas, entorno):
    """Recordar menos historia dejaria congelada la cola de la pluma."""
    dominio = entorno.dominio
    diagonal = math.hypot(dominio.Lx, dominio.Ly)
    for mapa in (1, 2, 3):
        viento = mapas[mapa].viento
        assert horizonte_advectivo(dominio, viento) >= diagonal / viento.u


# ---------------------------------------------------------------------------
# Propiedades estadisticas del proceso
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('mapa', [2, 3])
def test_la_estacionaria_reproduce_la_media_y_la_desviacion_del_yaml(
        mapas, entorno, mapa):
    """El YAML declara E[u] y std[u]; el proceso debe cumplirlos.

    Es lo que justifica calibrar el OU logaritmico con
    ``s = sqrt(ln(1 + (sigma_u/u)^2))`` y ``m = ln(u) - s^2/2`` en vez de tomar
    ``ln(u)`` y ``sigma_u/u`` a la ligera.
    """
    viento = mapas[mapa].viento
    u, d = _muestrear(_serie_estadistica(mapas[mapa], entorno))
    assert u.mean() == pytest.approx(viento.u, rel=TOL_RELATIVA)
    assert u.std() == pytest.approx(viento.sigma_u, rel=TOL_RELATIVA)
    assert d.std() == pytest.approx(viento.sigma_direccion, rel=TOL_RELATIVA)
    assert abs(d.mean() - viento.direccion) < 0.05 * viento.sigma_direccion + 0.02


@pytest.mark.parametrize('mapa', [2, 3])
def test_la_autocorrelacion_a_un_tau_vale_exp_menos_uno(mapas, entorno, mapa):
    """Fija el significado de tau_correlacion, que es lo que decidio el modelo.

    El cociente entre tau y el tiempo de transito del dominio (0,33 en el Mapa 2
    y 0,20 en el Mapa 3) es el argumento que descarto la pluma rigida en favor
    del retardo advectivo. Si tau dejara de significar lo que dice, ese
    argumento se caeria en silencio.
    """
    viento = mapas[mapa].viento
    serie = _serie_estadistica(mapas[mapa], entorno)
    _, d = _muestrear(serie)
    lag = int(round(viento.tau_correlacion / serie.dt))
    centrada = d - d.mean()
    autocorr = float((centrada[:-lag] * centrada[lag:]).mean() / centrada.var())
    assert autocorr == pytest.approx(math.exp(-1.0), abs=0.03)


@pytest.mark.parametrize('mapa', [2, 3])
def test_la_estacionaria_no_depende_del_paso_de_muestreo(mapas, entorno, mapa):
    """El OU se integra con su solucion exacta, no con Euler-Maruyama.

    Por eso la distribucion estacionaria es correcta para cualquier dt. Con un
    esquema de Euler la varianza dependeria de dt y el escenario cambiaria al
    tocar la tasa de muestreo, que no es un parametro fisico.

    Los dos pasos se eligen en unidades de tau y cubren un rango de 10x, que es
    lo que hace informativa la comparacion: en unidades absolutas, un mismo par
    de valores seria fino para un mapa y grueso para el otro.
    """
    viento = mapas[mapa].viento
    u_fino, d_fino = _muestrear(
        _serie_estadistica(mapas[mapa], entorno, pasos_por_tau=20.0))
    u_grueso, d_grueso = _muestrear(
        _serie_estadistica(mapas[mapa], entorno, pasos_por_tau=2.0))
    assert u_fino.std() == pytest.approx(u_grueso.std(), rel=0.05)
    assert d_fino.std() == pytest.approx(d_grueso.std(), rel=0.05)
    assert u_fino.mean() == pytest.approx(u_grueso.mean(), rel=0.02)
    assert u_grueso.mean() == pytest.approx(viento.u, rel=TOL_RELATIVA)


@pytest.mark.parametrize('mapa', [2, 3])
def test_arranca_en_regimen_y_no_en_transitorio(mapas, entorno, mapa):
    """El buffer nace lleno con una realizacion estacionaria.

    Si arrancara con el viento nominal constante, la pluma seria una recta
    perfecta durante los primeros ~20 s de cada corrida (el horizonte advectivo)
    y el transitorio contaminaria de forma sistematica el tramo inicial, que es
    justo donde los algoritmos hacen la busqueda inicial.
    """
    viento = mapas[mapa].viento
    # Dispersion de la direccion entre realizaciones independientes en t=0:
    # si el arranque fuera constante, todas valdrian exactamente lo mismo.
    iniciales = np.array([
        SerieViento(viento, np.random.default_rng(s), dominio=entorno.dominio)
        .actual().direccion
        for s in range(400)])
    assert iniciales.std() == pytest.approx(viento.sigma_direccion, rel=0.15)


# ---------------------------------------------------------------------------
# Percentiles de rafaga en forma cerrada
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_percentil_de_rafaga_coincide_con_la_serie_generada(nombre):
    """``Viento.u_percentil`` es la base de la cota de resolubilidad ante
    rafagas: tiene que describir el viento que ``SerieViento`` genera DE
    VERDAD, no uno supuesto. Se contrasta con una serie larga."""
    entorno = cargar_entorno_comun()
    viento = cargar_escenario(nombre, entorno).viento
    dt = viento.tau_correlacion / PASOS_POR_TAU
    serie = SerieViento(viento, rng=np.random.default_rng(5), dt=dt,
                        horizonte=2 * dt)
    muestras = np.array([serie.avanzar().u for _ in range(N_MUESTRAS)])
    for q in (0.5, 0.9, 0.99):
        assert viento.u_percentil(q) == pytest.approx(
            np.quantile(muestras, q), rel=TOL_RELATIVA)


def test_percentil_sin_turbulencia_es_el_nominal():
    entorno = cargar_entorno_comun()
    viento = cargar_escenario('mapa_1.yaml', entorno).viento
    assert viento.u_percentil(0.99) == viento.u
