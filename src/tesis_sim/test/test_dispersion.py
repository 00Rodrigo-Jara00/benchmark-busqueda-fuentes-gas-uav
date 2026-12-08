"""Tests numericos del modelo de dispersion (Ecuacion 7 y su implementacion).

El modelo es funcion pura, asi que se verifica en aislamiento y sin Gazebo.
Estos tests cubren dos cosas distintas:

* **propiedades fisicas** que el campo debe cumplir sea cual sea la
  calibracion (simetria, conservacion de masa, nulidad aguas arriba,
  invarianza a la direccion del viento);
* **el criterio de calibracion** adoptado, que fija los
  coeficientes de dispersion como parametro de diseño del benchmark. Sin este
  segundo grupo, "parametro de diseño" seria un eufemismo para "elegido a ojo"
  y nada impediria que un cambio futuro sacara el maximo de la pluma fuera del
  dominio sin que ningun test se quejara.
"""

import dataclasses
import math

import numpy as np
import pytest

from tesis_sim.config import (cargar_entorno_comun, cargar_escenario,
                              occupancy_grid)
from tesis_sim.dispersion import (
    VientoInstantaneo,
    campo_en_plano,
    concentracion,
    concentracion_referencia,
    viento_nominal,
)
from tesis_sim.viento import SerieViento

MAPAS = ['mapa_1.yaml', 'mapa_2.yaml', 'mapa_3.yaml']

# numpy renombro trapz -> trapezoid en 2.0. El entorno de la tesis corre 1.21.5
# (la version que trae Ubuntu 22.04 / ROS 2 Humble), asi que se toma la que
# exista para que el test no dependa de la version.
_trapecio = getattr(np, 'trapezoid', None) or np.trapz

# Mismo criterio de deteccion que usa scripts/calibracion_dispersion.py: con
# ruido gaussiano, superar 3*sigma_n por azar tiene probabilidad ~0.13%.
K_DETECCION = 3.0


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def mapa1(entorno):
    return cargar_escenario('mapa_1.yaml', entorno)


def _perfil_en_eje(escenario, dominio, xs, fuente=(0.0, 0.0)):
    """C sobre el eje de la pluma, a la altitud de vuelo."""
    return concentracion(fuente[0] + xs, fuente[1], dominio.altitud_vuelo,
                         fuente=fuente,
                         altura_fuente=escenario.fuente.altura,
                         dispersion=escenario.dispersion,
                         viento=viento_nominal(escenario.viento))


# ---------------------------------------------------------------------------
# Propiedades fisicas del campo
# ---------------------------------------------------------------------------

def test_nula_aguas_arriba_de_la_fuente(mapa1, entorno):
    """Una pluma advectiva no transporta masa contra el viento."""
    xs = np.array([-30.0, -10.0, -0.5, 0.0])
    c = concentracion(xs, 0.0, entorno.dominio.altitud_vuelo,
                      fuente=(0.0, 0.0),
                      altura_fuente=mapa1.fuente.altura,
                      dispersion=mapa1.dispersion,
                      viento=viento_nominal(mapa1.viento))
    assert np.all(c == 0.0)


def test_simetria_lateral(mapa1, entorno):
    """C debe ser par en la separacion lateral respecto del eje."""
    ys = np.array([0.5, 2.0, 7.0, 15.0])
    kw = dict(fuente=(0.0, 0.0), altura_fuente=mapa1.fuente.altura,
              dispersion=mapa1.dispersion, viento=viento_nominal(mapa1.viento))
    z = entorno.dominio.altitud_vuelo
    izquierda = concentracion(20.0, ys, z, **kw)
    derecha = concentracion(20.0, -ys, z, **kw)
    np.testing.assert_allclose(izquierda, derecha, rtol=1e-12)


def test_decae_lateralmente_desde_el_eje(mapa1, entorno):
    """A distancia fija aguas abajo, C es maxima sobre el eje y decrece."""
    ys = np.linspace(0.0, 25.0, 60)
    c = concentracion(20.0, ys, entorno.dominio.altitud_vuelo,
                      fuente=(0.0, 0.0),
                      altura_fuente=mapa1.fuente.altura,
                      dispersion=mapa1.dispersion,
                      viento=viento_nominal(mapa1.viento))
    assert c[0] == c.max()
    assert np.all(np.diff(c) <= 0.0)


def test_decae_monotonamente_aguas_abajo_del_maximo(mapa1, entorno):
    """Pasado el maximo, C decrece de forma monotona por dilucion.

    Aguas ARRIBA del maximo no decrece: la pluma todavia esta difundiendo hasta
    el plano de vuelo. Esa no-monotonia es real y esta cubierta por
    ``test_existe_un_maximo_interior_en_el_plano_de_vuelo``.
    """
    dominio = entorno.dominio
    xs = np.linspace(0.1, dominio.Lx, 3000)
    perfil = _perfil_en_eje(mapa1, dominio, xs)
    i_max = int(np.argmax(perfil))
    cola = perfil[i_max + 1:]
    assert np.all(np.diff(cola) < 0.0)


def test_conservacion_de_masa_en_el_plano_transversal(mapa1, entorno):
    """El flujo advectivo a traves de cualquier plano transversal vale Q.

    Integrando ``u * C`` sobre el semiespacio ``z >= 0`` a distancia fija aguas
    abajo debe recuperarse la tasa de emision. Solo se cumple CON reflexion en
    el suelo: sin ella la mitad de la masa se escapa por el suelo, que es
    exactamente el defecto fisico que motivo activarla.
    """
    disp = mapa1.dispersion
    viento = viento_nominal(mapa1.viento)
    assert disp.reflexion_suelo, 'el mapa 1 debe tener la reflexion activa'

    x_d = 25.0
    # Malla amplia respecto de sigma para que la cuadratura capture las colas.
    sigma_y, sigma_z = disp.sigma(x_d)
    ys = np.linspace(-8 * sigma_y, 8 * sigma_y, 2001)
    zs = np.linspace(0.0, 8 * sigma_z, 2001)
    Y, Z = np.meshgrid(ys, zs, indexing='ij')

    # c_minima recorta las colas y sesgaria la integral hacia abajo.
    sin_recorte = dataclasses.replace(disp, c_minima=0.0)
    C = concentracion(x_d, Y, Z, fuente=(0.0, 0.0),
                      altura_fuente=mapa1.fuente.altura,
                      dispersion=sin_recorte, viento=viento)

    flujo = viento.u * _trapecio(_trapecio(C, zs, axis=1), ys)
    assert flujo == pytest.approx(disp.Q, rel=1e-3)


def test_sin_reflexion_se_pierde_la_mitad_de_la_masa(mapa1, entorno):
    """Cuantifica el defecto de la Ecuacion 7 tal como esta escrita.

    Con la fuente a ras de suelo la reflexion es exactamente un factor 2, de
    modo que el apartamiento entre el texto de la propuesta y la implementacion
    se reduce a una constante multiplicativa. Este test fija ese hecho: si
    alguna vez se eleva la fuente, dejara de valer y habra que rehacer la
    justificacion escrita en mapa_1.yaml.
    """
    assert mapa1.fuente.altura == 0.0

    kw = dict(fuente=(0.0, 0.0), altura_fuente=mapa1.fuente.altura,
              dispersion=mapa1.dispersion, viento=viento_nominal(mapa1.viento))
    z = entorno.dominio.altitud_vuelo
    con = concentracion(np.array([10.0, 25.0, 40.0]), 3.0, z,
                        reflexion_suelo=True, **kw)
    sin = concentracion(np.array([10.0, 25.0, 40.0]), 3.0, z,
                        reflexion_suelo=False, **kw)
    np.testing.assert_allclose(con, 2.0 * sin, rtol=1e-12)


@pytest.mark.parametrize('direccion', [0.0, math.pi / 4, math.pi / 2, -1.3])
def test_invarianza_a_la_direccion_del_viento(mapa1, entorno, direccion):
    """Rotar el viento debe rotar el campo, no deformarlo.

    Es la propiedad que hace utilizable la Ecuacion 7 cuando la direccion del
    viento no coincide con el eje +x de Gazebo, y el cimiento del tratamiento
    de viento no estacionario de los Mapas 2 y 3.
    """
    d, lateral = 22.0, 4.0
    z = entorno.dominio.altitud_vuelo
    kw = dict(fuente=(0.0, 0.0), altura_fuente=mapa1.fuente.altura,
              dispersion=mapa1.dispersion)

    referencia = concentracion(d, lateral, z,
                               viento=VientoInstantaneo(mapa1.viento.u, 0.0), **kw)
    # Mismo punto expresado en el marco rotado por `direccion`.
    x = d * math.cos(direccion) - lateral * math.sin(direccion)
    y = d * math.sin(direccion) + lateral * math.cos(direccion)
    rotado = concentracion(x, y, z,
                           viento=VientoInstantaneo(mapa1.viento.u, direccion), **kw)
    assert rotado == pytest.approx(referencia, rel=1e-12)


def test_viento_nulo_es_rechazado(mapa1, entorno):
    """u aparece en el denominador de la Ecuacion 7: con u=0 el campo diverge."""
    with pytest.raises(ValueError, match='u debe ser > 0'):
        concentracion(10.0, 0.0, entorno.dominio.altitud_vuelo,
                      fuente=(0.0, 0.0), altura_fuente=mapa1.fuente.altura,
                      dispersion=mapa1.dispersion,
                      viento=VientoInstantaneo(u=0.0, direccion=0.0))


def test_amplitud_inversamente_proporcional_al_viento(mapa1, entorno):
    """Duplicar u debe partir C a la mitad, sin mover la geometria de la pluma.

    Es la razon por la que la degradacion de detectabilidad entre los tres
    mapas es atribuible solo a sigma_n y a los obstaculos, y no al viento.
    """
    z = entorno.dominio.altitud_vuelo
    kw = dict(fuente=(0.0, 0.0), altura_fuente=mapa1.fuente.altura,
              dispersion=mapa1.dispersion)
    lento = concentracion(25.0, 2.0, z, viento=VientoInstantaneo(2.0, 0.0), **kw)
    rapido = concentracion(25.0, 2.0, z, viento=VientoInstantaneo(4.0, 0.0), **kw)
    assert rapido == pytest.approx(lento / 2.0, rel=1e-12)


# ---------------------------------------------------------------------------
# Criterio de calibracion adoptado
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', MAPAS)
def test_existe_un_maximo_interior_en_el_plano_de_vuelo(nombre, entorno):
    """Con la fuente por debajo del plano de vuelo, C tiene un maximo interior.

    Cerca de la fuente la pluma aun no difundio hasta la altitud de vuelo; lejos,
    ya se diluyo. El maximo intermedio es fisica de pluma, y su posicion x* es
    la magnitud que los coeficientes de dispersion realmente calibran.
    """
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    xs = np.linspace(0.1, dominio.Lx, 3000)
    perfil = _perfil_en_eje(escenario, dominio, xs)
    i_max = int(np.argmax(perfil))
    assert 0 < i_max < len(xs) - 1, (
        f'{nombre}: el maximo cae en un extremo del dominio; el perfil no tiene '
        'la estructura de pluma elevada que asume el diseño del escenario.')


@pytest.mark.parametrize('nombre', MAPAS)
def test_el_maximo_cae_dentro_de_omega_para_toda_fuente_valida(nombre, entorno):
    """CRITERIO DE CALIBRACION de los coeficientes de dispersion.

    Los coeficientes se declaran parametro de diseño del benchmark, no se
    copian de una tabla de Pasquill-Gifford extrapolada fuera de su rango. El
    precio de esa decision es tener un criterio explicito y verificable: x* mas
    la region valida de la fuente debe quedar contenida en Omega.

    Si no se cumple, una fuente sorteada en el borde de sotavento de su region
    pondria el maximo FUERA del dominio: el UAV nunca lo veria y la señal
    creceria monotonamente hacia el borde, degradando el escenario.
    """
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    xs = np.linspace(0.1, dominio.Lx, 3000)
    x_estrella = float(xs[int(np.argmax(_perfil_en_eje(escenario, dominio, xs)))])

    x_s_max = escenario.fuente.region_valida['x'][1]   # el mas a sotavento
    x_borde = dominio.limites_gazebo[1]                # borde de sotavento de Omega

    assert x_s_max + x_estrella <= x_borde, (
        f'{nombre}: con la fuente en x_s={x_s_max} el maximo de la pluma caeria '
        f'en x={x_s_max + x_estrella:.1f} m, fuera de Omega (borde {x_borde}). '
        'Ver el criterio de calibracion en mapa_1.yaml.')


@pytest.mark.parametrize('nombre', MAPAS)
def test_fraccion_detectable_del_dominio_es_informativa(nombre, entorno):
    """El escenario debe ser un problema de busqueda no degenerado.

    Si la region detectable es demasiado pequeña, la busqueda degenera en ciega
    y las seis estrategias empatan cerca de cero; si es demasiado grande,
    cualquier ascenso de gradiente resuelve y vuelven a empatar cerca de uno.
    En ambos extremos el benchmark pierde el poder de discriminar entre familias
    que la hipotesis le atribuye.

    La cota inferior es deliberadamente laxa (1%): el Mapa 3 esta cerca de ella
    a proposito y su riesgo de efecto piso se decide con datos en la fase
    piloto, no aqui. Ver la nota de riesgo en mapa_3.yaml.
    """
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    fuente = (-15.0, 0.0)

    c_ref = concentracion_referencia(escenario, dominio, fuente=fuente)
    assert c_ref > 0.0, f'{nombre}: c_referencia nula, sigma_n quedaria sin escala'
    umbral = K_DETECCION * escenario.sensor.sigma_n * c_ref

    _, _, campo = campo_en_plano(dominio, fuente=fuente,
                                 altura_fuente=escenario.fuente.altura,
                                 dispersion=escenario.dispersion,
                                 viento=viento_nominal(escenario.viento))
    fraccion = float((campo >= umbral).mean())
    assert 0.01 <= fraccion <= 0.60, (
        f'{nombre}: fraccion detectable del dominio = {100 * fraccion:.1f}%, '
        'fuera del rango que hace del escenario un problema de busqueda '
        'informativo.')


def test_la_fuente_queda_dentro_de_su_propio_crater_no_detectable(mapa1, entorno):
    """Propiedad conocida del escenario, no un defecto: documentarla.

    Alrededor de la fuente hay una region donde la pluma todavia no difundio
    hasta el plano de vuelo y la lectura es indistinguible del ruido. Entre ese
    borde y x* la señal es detectable pero CRECE aguas abajo, de modo que un
    ascenso de gradiente ingenuo es empujado lejos de la fuente.

    Es lo que separa al surge upwind del seguimiento de gradiente puro y parte
    de lo que el benchmark debe poder discriminar. Este test fija la propiedad
    para que un cambio de calibracion que la elimine sea visible.
    """
    dominio = entorno.dominio
    fuente = (-15.0, 0.0)
    c_ref = concentracion_referencia(mapa1, dominio, fuente=fuente)
    umbral = K_DETECCION * mapa1.sensor.sigma_n * c_ref

    xs = np.linspace(0.1, dominio.Lx, 3000)
    perfil = _perfil_en_eje(mapa1, dominio, xs, fuente=fuente)
    detectable = perfil >= umbral
    assert detectable.any()

    x_det = float(xs[int(np.argmax(detectable))])
    x_estrella = float(xs[int(np.argmax(perfil))])

    assert x_det > 0.0, 'la fuente deberia caer fuera de la region detectable'
    assert x_estrella > x_det, (
        'deberia existir un tramo con señal detectable cuyo gradiente apunta '
        'aguas abajo, en sentido contrario a la fuente')


def test_el_campo_en_plano_es_superponible_con_la_occupancy_grid(mapa1, entorno):
    """Ambas grillas deben compartir forma e indexado, o la sombra quimica y la
    metrica de cobertura (Ec. 8) se calcularian sobre grillas transpuestas."""
    from tesis_sim.config import occupancy_grid

    dominio = entorno.dominio
    _, _, campo = campo_en_plano(dominio, fuente=(-15.0, 0.0),
                                 altura_fuente=mapa1.fuente.altura,
                                 dispersion=mapa1.dispersion,
                                 viento=viento_nominal(mapa1.viento))
    assert campo.shape == occupancy_grid(mapa1, dominio).shape == dominio.n_celdas


def test_c_minima_recorta_las_colas_a_cero(mapa1, entorno):
    """Por debajo del umbral numerico el campo debe valer exactamente 0."""
    z = entorno.dominio.altitud_vuelo
    c = concentracion(5.0, 28.0, z, fuente=(0.0, 0.0),
                      altura_fuente=mapa1.fuente.altura,
                      dispersion=mapa1.dispersion,
                      viento=viento_nominal(mapa1.viento))
    assert c == 0.0


# ---------------------------------------------------------------------------
# Extension a los Mapas 2 y 3: retardo advectivo y sombra quimica
# ---------------------------------------------------------------------------

@pytest.fixture(scope='module')
def mapa2(entorno):
    return cargar_escenario('mapa_2.yaml', entorno)


@pytest.fixture(scope='module')
def mapa3(entorno):
    return cargar_escenario('mapa_3.yaml', entorno)


def _serie(escenario, entorno, semilla=20260731, pasos=0):
    serie = SerieViento(escenario.viento, np.random.default_rng(semilla),
                        dominio=entorno.dominio)
    serie.avanzar(pasos)
    return serie


def test_con_viento_constante_el_retardo_advectivo_es_inerte(mapa1, entorno):
    """El Mapa 1 tiene que quedar EXACTAMENTE como estaba calibrado.

    La extension de los Mapas 2 y 3 no puede cambiar el escenario de referencia:
    si lo cambiara, la comparacion entre mapas --que es lo que el benchmark
    afirma poder hacer-- dejaria de ser valida, y la calibracion cerrada
    habria que rehacerla. Se exige igualdad bit a bit, no aproximada.
    """
    dominio = entorno.dominio
    serie = _serie(mapa1, entorno, pasos=500)
    comun = dict(fuente=(-15.0, 0.0), altura_fuente=mapa1.fuente.altura,
                 dispersion=mapa1.dispersion)
    _, _, con_serie = campo_en_plano(dominio, viento=serie, **comun)
    _, _, congelado = campo_en_plano(dominio,
                                     viento=viento_nominal(mapa1.viento), **comun)
    assert np.array_equal(con_serie, congelado)


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_cada_punto_lee_el_viento_de_su_edad_advectiva(entorno, nombre):
    """Fija el mecanismo del retardo: edad = distancia radial / u nominal.

    Se contrasta el campo con serie contra el mismo campo evaluado con el
    viento congelado que la serie declara para esa edad. Si el modelo usara el
    viento actual --la alternativa de la pluma rigida-- el test fallaria en
    cuanto la direccion hubiera cambiado.
    """
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    serie = _serie(escenario, entorno, pasos=400)
    fuente = (-20.0, 0.0)
    comun = dict(fuente=fuente, altura_fuente=escenario.fuente.altura,
                 dispersion=escenario.dispersion)

    for r in (5.0, 15.0, 30.0):
        u_ret, dir_ret = serie.en_edad(r / escenario.viento.u)
        congelado = VientoInstantaneo(u=float(u_ret), direccion=float(dir_ret))
        punto = (fuente[0] + r, fuente[1], dominio.altitud_vuelo)
        assert concentracion(*punto, viento=serie, **comun) == \
            pytest.approx(concentracion(*punto, viento=congelado, **comun))


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_el_viento_no_estacionario_curva_la_pluma(entorno, nombre):
    """La propuesta pide un viento que DISTORSIONE la forma de la pluma.

    Una rotacion rigida no la distorsiona: solo gira una recta. El eje se mide
    sobre **circunferencias centradas en la fuente**, que es donde el modelo
    tiene una propiedad exacta: todos los puntos de una circunferencia estan a
    la misma distancia radial, luego comparten edad advectiva y ven el MISMO
    viento. El campo restringido a esa circunferencia es entonces el de una
    pluma uniforme, y su maximo angular cae exactamente sobre la direccion del
    viento retardado.

    De ahi salen las dos afirmaciones que se verifican:

    * el angulo del maximo a radio ``r`` **es** la direccion de hace ``r/u``
      segundos (mecanismo), y
    * ese angulo **cambia con el radio** (curvatura), cosa que una pluma rigida
      no puede producir: para ella el mismo angulo sale identico a todo radio.

    Medir en cambio el centroide sobre cortes de ``x`` constante no sirve: esos
    cortes atraviesan la pluma en oblicuo y arrojan una variacion aparente
    incluso con viento perfectamente uniforme.
    """
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    fuente = (-25.0, 0.0)
    radios = (10.0, 20.0, 30.0, 40.0)
    phi = np.linspace(-np.pi / 2, np.pi / 2, 2001)
    resolucion = float(phi[1] - phi[0])

    def eje_a_radio(viento, r):
        """Angulo del maximo de C sobre la circunferencia de radio r."""
        c = concentracion(fuente[0] + r * np.cos(phi), fuente[1] + r * np.sin(phi),
                          dominio.altitud_vuelo, fuente=fuente,
                          altura_fuente=escenario.fuente.altura,
                          dispersion=escenario.dispersion, viento=viento)
        return float(phi[int(np.argmax(c))])

    serie = _serie(escenario, entorno, semilla=3, pasos=600)
    ejes = np.array([eje_a_radio(serie, r) for r in radios])

    # Mecanismo: cada radio lee la direccion de su propia edad advectiva.
    for r, eje in zip(radios, ejes):
        _, esperada = serie.en_edad(r / escenario.viento.u)
        assert eje == pytest.approx(float(esperada), abs=2 * resolucion)

    # Curvatura: el eje cambia con el radio...
    assert np.ptp(ejes) > 0.05

    # ...y no lo hace por un artefacto de la medicion, porque el mismo
    # procedimiento sobre la pluma rigida equivalente da un angulo constante.
    rigida = np.array([eje_a_radio(serie.actual(), r) for r in radios])
    assert np.ptp(rigida) <= resolucion


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_la_sombra_solo_puede_reducir_la_concentracion(entorno, nombre):
    """Es un factor multiplicativo en [atenuacion, 1]: nunca agrega senal."""
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    comun = dict(fuente=(-20.0, 0.0), altura_fuente=escenario.fuente.altura,
                 dispersion=escenario.dispersion,
                 viento=viento_nominal(escenario.viento))
    _, _, libre = campo_en_plano(dominio, **comun)
    _, _, sombreado = campo_en_plano(dominio, obstaculos=escenario.obstaculos,
                                     **comun)
    assert np.all(sombreado <= libre + 1e-18)
    assert np.any(sombreado < libre), 'ningun punto quedo ensombrecido'


def test_sin_sombra_activa_los_obstaculos_no_afectan_el_campo(mapa2, entorno):
    """El interruptor del YAML tiene que mandar, no la presencia de obstaculos.

    Importa para el analisis: permite aislar el efecto de la sombra del efecto
    de la navegacion entre obstaculos, que son dos dificultades distintas que el
    Mapa 2 introduce a la vez.
    """
    dominio = entorno.dominio
    apagada = dataclasses.replace(mapa2.dispersion, sombra_activa=False)
    comun = dict(fuente=(-20.0, 0.0), altura_fuente=mapa2.fuente.altura,
                 dispersion=apagada, viento=viento_nominal(mapa2.viento))
    _, _, sin_obstaculos = campo_en_plano(dominio, **comun)
    _, _, con_obstaculos = campo_en_plano(dominio, obstaculos=mapa2.obstaculos,
                                          **comun)
    assert np.array_equal(sin_obstaculos, con_obstaculos)


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_la_concentracion_de_referencia_ignora_la_sombra(entorno, nombre):
    """c_referencia es una escala del escenario, no una medicion.

    Si dependiera de la sombra, el nivel de ruido efectivo de una corrida
    cambiaria segun si el punto de referencia cae o no detras de un obstaculo, y
    dos corridas del mismo mapa dejarian de ser comparables entre si.
    """
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    for fuente in ((-20.0, 0.0), (-15.0, 10.0), (-10.0, -12.0)):
        referencia = concentracion_referencia(escenario, dominio, fuente=fuente)
        assert referencia > 0.0
        directo = concentracion(
            fuente[0] + escenario.sensor.punto_referencia_downwind, fuente[1],
            dominio.altitud_vuelo, fuente=fuente,
            altura_fuente=escenario.fuente.altura,
            dispersion=escenario.dispersion,
            viento=viento_nominal(escenario.viento),
            obstaculos=None)
        assert referencia == pytest.approx(directo)


def test_el_viento_no_estacionario_rescata_al_mapa_3_del_efecto_piso(
        mapa3, entorno):
    """Hallazgo fijado por test para que no se pierda.

    Bajo viento NOMINAL, un 13% de las posiciones validas de fuente del Mapa 3
    no dejan ninguna celda del dominio por encima del umbral de deteccion: esas
    corridas serian ruido puro para cualquier algoritmo y el mapa perderia su
    capacidad de discriminar entre familias (el efecto piso que
    quedo anotado como riesgo abierto).

    Ese calculo estatico, sin embargo, SUBESTIMA lo que el UAV puede observar:
    con viento no estacionario la pluma serpentea y barre area a lo largo de la
    corrida. El test verifica las dos mitades del hallazgo -- que existen
    fuentes sin senal bajo viento nominal, y que el viento real las rescata --
    porque de haberse mirado solo la primera se habria relajado sigma_n del
    Mapa 3 sin necesidad, alterando un escenario que la propuesta ya define.
    """
    dominio = entorno.dominio
    ocupada = occupancy_grid(mapa3, dominio)
    nominal = viento_nominal(mapa3.viento)
    rx = mapa3.fuente.region_valida['x']
    ry = mapa3.fuente.region_valida['y']

    def detectables(fuente, viento, umbral):
        _, _, campo = campo_en_plano(dominio, fuente=fuente,
                                     altura_fuente=mapa3.fuente.altura,
                                     dispersion=mapa3.dispersion, viento=viento,
                                     obstaculos=mapa3.obstaculos)
        return (campo > umbral) & (~ocupada)

    sin_senal = None
    for fx in np.linspace(rx[0], rx[1], 5):
        for fy in np.linspace(ry[0], ry[1], 7):
            referencia = concentracion_referencia(mapa3, dominio, fuente=(fx, fy))
            umbral = K_DETECCION * mapa3.sensor.sigma_n * referencia
            if not detectables((fx, fy), nominal, umbral).any():
                sin_senal = ((fx, fy), umbral)
                break
        if sin_senal:
            break

    assert sin_senal is not None, (
        'ya no hay fuentes sin senal bajo viento nominal: el riesgo de efecto '
        'piso cambio y hay que rehacer el analisis previo')

    fuente, umbral = sin_senal
    serie = _serie(mapa3, entorno, semilla=4242)
    union = np.zeros(dominio.n_celdas, dtype=bool)
    for _ in range(120):                      # 120 s de corrida, dt = 0.1 s
        serie.avanzar(10)
        union |= detectables(fuente, serie, umbral)
    assert union.any(), (
        'el viento no estacionario tampoco produce senal detectable: el efecto '
        'piso del Mapa 3 seria real y habria que revisar sigma_n o t_max')
