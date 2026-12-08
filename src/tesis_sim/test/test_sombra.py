"""Tests de la sombra quimica (estela alineada al viento).

La sombra es un modelo fenomenologico, no una solucion de la ecuacion de
adveccion-difusion, de modo que no hay una solucion analitica contra la cual
contrastarla. Lo que si se puede fijar por test --y es lo que hacen estos
casos-- son las propiedades que la hacen defendible como modelo:

* la **geometria es advectiva**: la sombra se alinea con el viento y gira con
  el, en vez de apuntar desde la fuente. Es la diferencia con la oclusion de
  linea de vista que estaba escrita como PROVISIONAL en los YAML;
* la **atenuacion esta acotada** por el valor declarado en el YAML, tambien
  cuando varios obstaculos se superponen;
* la estela **se cierra** aguas abajo, que es lo que impide que una sombra
  llegue hasta el borde de Omega.

La geometria se verifica sobre obstaculos sinteticos con posiciones redondas,
donde la respuesta correcta se calcula a mano, y no sobre los mapas reales.
"""

import dataclasses
import math
from typing import Sequence

import numpy as np
import pytest

from tesis_sim.config import (ErrorDeConfiguracion, Obstaculo,
                              cargar_entorno_comun, cargar_escenario)
from tesis_sim.sombra import ancho_transversal, atenuacion_estela

ATENUACION = 0.15
LONGITUD = 6.0

#: Caja de 4x4 en el origen y cilindro de igual ancho transversal (diametro 4),
#: para que ambos den exactamente el mismo largo de estela y las cuentas hechas
#: a mano sirvan para los dos.
CAJA = Obstaculo(tipo='caja', centro=(0.0, 0.0), dim=(4.0, 4.0), altura=12.0)
CILINDRO = Obstaculo(tipo='cilindro', centro=(0.0, 0.0), radio=2.0, altura=12.0)

FUENTE = (-20.0, 0.0)


def _factor(x, y, *, obstaculos=(CAJA,), direccion=0.0, fuente=FUENTE,
            atenuacion=ATENUACION, longitud=LONGITUD):
    return float(atenuacion_estela(x, y, fuente=fuente, obstaculos=list(obstaculos),
                                   direccion=direccion, atenuacion=atenuacion,
                                   longitud_estela=longitud))


def _esperado(distancia, ancho=4.0):
    """Perfil de recuperacion lineal calculado a mano."""
    largo = LONGITUD * ancho
    return ATENUACION + (1.0 - ATENUACION) * min(distancia / largo, 1.0)


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


# ---------------------------------------------------------------------------
# Geometria advectiva: la sombra sigue al viento
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('obstaculo', [CAJA, CILINDRO])
def test_hay_sombra_aguas_abajo_del_obstaculo(obstaculo):
    """A 3 m de la cara de sotavento, con estela de 24 m de largo."""
    assert _factor(5.0, 0.0, obstaculos=(obstaculo,)) == pytest.approx(_esperado(3.0))


@pytest.mark.parametrize('obstaculo', [CAJA, CILINDRO])
def test_no_hay_sombra_aguas_arriba_del_obstaculo(obstaculo):
    """El punto esta entre la fuente y el obstaculo: nada lo bloquea."""
    assert _factor(-5.0, 0.0, obstaculos=(obstaculo,)) == 1.0


def test_pegado_a_la_cara_de_sotavento_la_sombra_es_maxima():
    assert _factor(2.0, 0.0) == pytest.approx(ATENUACION)


def test_dentro_del_obstaculo_la_sombra_es_maxima():
    """Esas celdas estan ocupadas y el UAV no las visita, pero el factor debe
    seguir acotado en vez de producir un valor sin sentido."""
    assert _factor(0.0, 0.0) == pytest.approx(ATENUACION)


def test_fuera_de_la_estela_no_hay_atenuacion():
    """A 10 m del eje, muy afuera de una estela de 4 m de ancho."""
    assert _factor(5.0, 10.0) == 1.0


def test_la_estela_gira_con_el_viento():
    """Es LA propiedad que distingue la estela de la oclusion de linea de vista.

    La fuente se deja QUIETA y se gira solo el viento: es la unica forma de que
    el test discrimine. Moviendo la fuente junto con el viento, la geometria
    rotaria tambien bajo el modelo de linea de vista y el test pasaria con
    cualquiera de los dos.

    La fuente se ubica en diagonal para que la direccion a la fuente y la del
    viento no coincidan, y el punto queda aguas abajo bajo ambas direcciones.
    """
    fuente = (-20.0, -20.0)
    # Viento hacia +x: el punto (5, 0) esta justo detras de la caja.
    assert _factor(5.0, 0.0, direccion=0.0, fuente=fuente) < 1.0
    # Mismo punto, misma fuente, viento girado 90 grados: la estela ahora
    # apunta al norte y el punto queda fuera de ella.
    assert _factor(5.0, 0.0, direccion=math.pi / 2, fuente=fuente) == 1.0


def test_la_sombra_no_es_oclusion_de_linea_de_vista():
    """Discrimina explicitamente contra el metodo PROVISIONAL que se descarto.

    Con la fuente en diagonal respecto del viento, los dos modelos ensombrecen
    conjuntos DISJUNTOS de puntos, y el test fija cual de los dos es el que el
    benchmark implementa:

    * ``(5, 0)`` esta en la estela de la caja (el viento sopla hacia +x) pero la
      recta hacia la fuente pasa por encima del obstaculo: la estela lo
      ensombrece, la linea de vista no;
    * ``(10, -10)`` esta sobre la recta fuente->caja prolongada, pero el viento
      nunca soplo a traves de la caja hacia el: la linea de vista lo
      ensombreceria, la estela no.

    El fundamento fisico esta en el docstring de tesis_sim/sombra.py: el
    transporte del contaminante es advectivo, de modo que lo que un obstaculo
    bloquea es el flujo que llega con el viento, no la visual desde la fuente.
    """
    fuente = (-20.0, 20.0)
    assert _factor(5.0, 0.0, direccion=0.0, fuente=fuente) < 1.0
    assert _factor(10.0, -10.0, direccion=0.0, fuente=fuente) == 1.0


def test_un_obstaculo_aguas_arriba_de_la_fuente_no_ensombrece():
    """Solo cuenta lo que se interpone entre la fuente y el punto.

    Sin este recorte, un obstaculo detras de la fuente proyectaria una sombra
    sobre toda la pluma pese a no bloquear nada del transporte real.
    """
    detras = Obstaculo(tipo='caja', centro=(-25.0, 0.0), dim=(4.0, 4.0), altura=12.0)
    assert _factor(5.0, 0.0, obstaculos=(detras,)) == 1.0


# ---------------------------------------------------------------------------
# Recuperacion de la estela
# ---------------------------------------------------------------------------

def test_la_atenuacion_se_recupera_monotonamente_aguas_abajo():
    distancias = np.array([0.0, 2.0, 6.0, 12.0, 20.0, 24.0])
    factores = np.array([_factor(2.0 + d, 0.0) for d in distancias])
    assert np.all(np.diff(factores) > 0)
    assert factores[0] == pytest.approx(ATENUACION)
    assert factores[-1] == pytest.approx(1.0)


def test_mas_alla_del_largo_de_la_estela_no_queda_sombra():
    """Sin cierre de la estela la sombra llegaria hasta el borde de Omega."""
    largo = LONGITUD * 4.0
    assert _factor(2.0 + largo + 1.0, 0.0) == pytest.approx(1.0)


def test_el_largo_de_la_estela_escala_con_el_ancho_transversal():
    """Un obstaculo mas ancho arroja una estela mas larga, a igual distancia."""
    ancha = Obstaculo(tipo='caja', centro=(0.0, 0.0), dim=(4.0, 12.0), altura=12.0)
    angosta = Obstaculo(tipo='caja', centro=(0.0, 0.0), dim=(4.0, 4.0), altura=12.0)
    d = 10.0
    assert _factor(2.0 + d, 0.0, obstaculos=(ancha,)) < \
        _factor(2.0 + d, 0.0, obstaculos=(angosta,))


def test_el_ancho_transversal_se_mide_respecto_del_viento():
    """Una caja alargada enfrenta al viento distinto segun como sople."""
    alargada = Obstaculo(tipo='caja', centro=(0.0, 0.0), dim=(10.0, 2.0), altura=12.0)
    assert float(ancho_transversal(alargada, 0.0)) == pytest.approx(2.0)
    assert float(ancho_transversal(alargada, math.pi / 2)) == pytest.approx(10.0)
    # El cilindro es isotropo: su diametro no depende del viento.
    for direccion in (0.0, 0.7, math.pi / 2):
        assert float(ancho_transversal(CILINDRO, direccion)) == pytest.approx(4.0)


# ---------------------------------------------------------------------------
# Cota de la atenuacion
# ---------------------------------------------------------------------------

def test_obstaculos_superpuestos_no_encadenan_la_atenuacion():
    """Manda el mas oscuro, no el producto.

    Encadenar factores dejaria la lectura arbitrariamente cerca de cero al subir
    la densidad de obstaculos, y `atenuacion` dejaria de significar lo que dice
    el YAML: el Mapa 3 seria mucho mas oscuro que el Mapa 2 por un efecto no
    declarado en ninguna parte.
    """
    a = Obstaculo(tipo='caja', centro=(0.0, 0.0), dim=(4.0, 4.0), altura=12.0)
    b = Obstaculo(tipo='caja', centro=(6.0, 0.0), dim=(4.0, 4.0), altura=12.0)
    con_dos = _factor(10.0, 0.0, obstaculos=(a, b))
    assert con_dos >= ATENUACION
    # El obstaculo mas cercano (b, a 2 m) domina sobre el lejano (a, a 8 m).
    assert con_dos == pytest.approx(_factor(10.0, 0.0, obstaculos=(b,)))


def test_sin_obstaculos_el_factor_es_identicamente_uno(entorno):
    xs = np.linspace(-30.0, 30.0, 61)
    factores = atenuacion_estela(xs, 0.0, fuente=FUENTE, obstaculos=[],
                                 direccion=0.0, atenuacion=ATENUACION,
                                 longitud_estela=LONGITUD)
    assert np.all(factores == 1.0)


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_el_factor_esta_acotado_en_todo_el_dominio(entorno, nombre):
    """Barrido sobre la grilla real del benchmark y varias direcciones."""
    escenario = cargar_escenario(nombre, entorno)
    dominio = entorno.dominio
    nx, ny = dominio.n_celdas
    x0, y0 = dominio.origen_gazebo
    ejes_x = x0 + (np.arange(nx) + 0.5) * dominio.delta
    ejes_y = y0 + (np.arange(ny) + 0.5) * dominio.delta
    X, Y = np.meshgrid(ejes_x, ejes_y, indexing='ij')

    for direccion in (0.0, 0.3, -0.3, math.pi / 4):
        factores = atenuacion_estela(
            X, Y, fuente=FUENTE, obstaculos=escenario.obstaculos,
            direccion=direccion,
            atenuacion=escenario.dispersion.sombra_atenuacion,
            longitud_estela=escenario.dispersion.sombra_longitud_estela)
        assert factores.min() >= escenario.dispersion.sombra_atenuacion
        assert factores.max() <= 1.0
        # Con obstaculos en el dominio tiene que haber sombra en alguna parte,
        # o el Mapa no cumpliria lo que la propuesta promete.
        assert factores.min() < 1.0


# ---------------------------------------------------------------------------
# Validaciones de configuracion
# ---------------------------------------------------------------------------

def test_metodo_de_sombra_desconocido_es_rechazado(entorno):
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    roto = dataclasses.replace(escenario.dispersion,
                               sombra_metodo='oclusion_segmento')
    with pytest.raises(ErrorDeConfiguracion, match='metodo desconocido'):
        roto.validar()


def test_largo_de_estela_no_positivo_es_rechazado(entorno):
    escenario = cargar_escenario('mapa_2.yaml', entorno)
    roto = dataclasses.replace(escenario.dispersion, sombra_longitud_estela=0.0)
    with pytest.raises(ErrorDeConfiguracion, match='longitud_estela'):
        roto.validar()


def test_los_mapas_2_y_3_declaran_la_sombra_activa(entorno):
    """La propuesta (5.1) la exige explicitamente para los dos escenarios."""
    for nombre in ('mapa_2.yaml', 'mapa_3.yaml'):
        dispersion = cargar_escenario(nombre, entorno).dispersion
        assert dispersion.sombra_activa
        assert dispersion.sombra_metodo == 'estela_viento'
        assert 0.0 < dispersion.sombra_atenuacion < 1.0


def test_el_mapa_1_no_tiene_sombra_ni_viento_no_estacionario(entorno):
    """Es el escenario de referencia: Ecuacion 7 pura, sin extensiones."""
    dispersion = cargar_escenario('mapa_1.yaml', entorno).dispersion
    assert not dispersion.sombra_activa
    assert not dispersion.viento_no_estacionario


# ---------------------------------------------------------------------------
# Extension vertical de la estela
# ---------------------------------------------------------------------------

def test_los_obstaculos_altos_no_cambian_con_el_modelo_vertical():
    """INVARIANTE: para obstaculos mas altos que el punto de medicion, el modelo
    3D degenera EXACTAMENTE en el 2D previo.

    Sin este test, agregar la dimension vertical podria haber corrido en
    silencio la calibracion de los Mapas 2 y 3. Todos sus
    obstaculos miden 12 m y el UAV vuela a 10 m, asi que no debe cambiar NADA.
    """
    from tesis_sim.config import Obstaculo
    from tesis_sim.sombra import atenuacion_estela

    obstaculos = [
        Obstaculo(tipo='caja', centro=(-15.0, 10.0), altura=12.0, dim=(6.0, 4.0)),
        Obstaculo(tipo='cilindro', centro=(5.0, 18.0), altura=12.0, radio=2.5),
    ]
    x = np.linspace(-25.0, 25.0, 61)
    y = np.linspace(-25.0, 25.0, 61)
    xx, yy = np.meshgrid(x, y, indexing='ij')

    comun = dict(fuente=(-20.0, 0.0), obstaculos=obstaculos, direccion=0.3,
                 atenuacion=0.15, longitud_estela=6.0)

    sin_z = atenuacion_estela(xx, yy, **comun)                      # modelo 2D
    con_z = atenuacion_estela(xx, yy, z=10.0, expansion_vertical=0.25, **comun)

    np.testing.assert_array_equal(sin_z, con_z)


def test_un_obstaculo_sobrevolable_ensombrece_menos_que_uno_alto():
    """Un obstaculo bajo solo ensombrece donde su estela ya subio hasta el UAV."""
    from tesis_sim.config import Obstaculo
    from tesis_sim.sombra import atenuacion_estela

    alto = Obstaculo(tipo='caja', centro=(0.0, 0.0), altura=12.0, dim=(6.0, 6.0))
    bajo = Obstaculo(tipo='caja', centro=(0.0, 0.0), altura=4.0, dim=(6.0, 6.0))

    x = np.linspace(1.0, 29.0, 57)
    comun = dict(fuente=(-25.0, 0.0), direccion=0.0, atenuacion=0.15,
                 longitud_estela=6.0, z=10.0, expansion_vertical=0.25)

    f_alto = atenuacion_estela(x, np.zeros_like(x), obstaculos=[alto], **comun)
    f_bajo = atenuacion_estela(x, np.zeros_like(x), obstaculos=[bajo], **comun)

    # "Ensombrecer menos" = factor mas cercano a 1 en todas partes.
    assert np.all(f_bajo >= f_alto - 1e-12)
    assert f_bajo.mean() > f_alto.mean()


def test_el_obstaculo_bajo_no_ensombrece_justo_detras_pero_si_lejos():
    """La estela del obstaculo bajo alcanza al UAV solo pasada cierta distancia.

    Con altura 4 m, UAV a 10 m y expansion 0.25, el techo de la estela llega a
    10 m recien a d = (10-4)/0.25 = 24 m. Antes de eso el UAV pasa POR ENCIMA.
    """
    from tesis_sim.config import Obstaculo
    from tesis_sim.sombra import atenuacion_estela

    bajo = Obstaculo(tipo='caja', centro=(0.0, 0.0), altura=4.0, dim=(6.0, 6.0))
    comun = dict(fuente=(-25.0, 0.0), obstaculos=[bajo], direccion=0.0,
                 atenuacion=0.15, longitud_estela=6.0, z=10.0,
                 expansion_vertical=0.25)

    # d se mide desde la cara de sotavento, en x = +3 (centro 0, medio lado 3).
    cerca = atenuacion_estela(np.array([13.0]), np.array([0.0]), **comun)
    lejos = atenuacion_estela(np.array([29.0]), np.array([0.0]), **comun)

    assert cerca[0] == pytest.approx(1.0), 'a 10 m aguas abajo aun no lo alcanza'
    assert lejos[0] < 1.0, 'a 26 m aguas abajo la estela ya subio hasta el UAV'


def test_expansion_vertical_cero_deja_al_obstaculo_bajo_sin_sombra():
    """MUTACION: con expansion 0 la estela nunca sube y el bajo es inerte."""
    from tesis_sim.config import Obstaculo
    from tesis_sim.sombra import atenuacion_estela

    bajo = Obstaculo(tipo='caja', centro=(0.0, 0.0), altura=4.0, dim=(6.0, 6.0))
    x = np.linspace(1.0, 29.0, 57)
    factor = atenuacion_estela(
        x, np.zeros_like(x), fuente=(-25.0, 0.0), obstaculos=[bajo],
        direccion=0.0, atenuacion=0.15, longitud_estela=6.0,
        z=10.0, expansion_vertical=0.0)
    np.testing.assert_array_equal(factor, np.ones_like(factor))


# ---------------------------------------------------------------------------
# Vectorizacion: identica bit a bit a la version anterior
# ---------------------------------------------------------------------------
# Una revision reescribio ``atenuacion_estela`` para evaluar todos los
# obstaculos a la vez (era el 90 % del costo del entorno de entrenamiento del
# DQN). Lo que sigue es la version anterior COPIADA TEXTUAL, como referencia: la
# nueva tiene que dar exactamente los mismos bits, no "casi", porque la
# calibracion de los Mapas 2 y 3 y la reproducibilidad de las corridas ya
# hechas descansan sobre estos valores.

_EPS = 1e-12


def _ref_distancia_a_barlovento(obstaculo: Obstaculo, px, py, vx, vy):
    """Distancia desde ``p`` hasta la cara de sotavento del obstaculo.

    Marcha desde ``p`` en la direccion ``v`` (que apunta a barlovento) y devuelve
    ``(golpea, distancia)``. ``distancia`` vale 0 si ``p`` esta dentro del
    obstaculo o justo en su borde de sotavento. Interseccion analitica: evita
    el error de discretizacion y el parametro libre de un marchado por pasos.
    """
    if obstaculo.tipo == 'caja':
        cx, cy = obstaculo.centro
        hx, hy = obstaculo.dim[0] / 2.0, obstaculo.dim[1] / 2.0
        entra = np.full(np.shape(px), -np.inf, dtype=float)
        sale = np.full(np.shape(px), np.inf, dtype=float)
        for p_i, v_i, c_i, h_i in ((px, vx, cx, hx), (py, vy, cy, hy)):
            paralelo = np.abs(v_i) < _EPS
            # Con el rayo paralelo a este par de caras, o el punto esta dentro
            # de la banda (y este eje no restringe nada) o no hay interseccion.
            v_seguro = np.where(paralelo, 1.0, v_i)
            t1 = (c_i - h_i - p_i) / v_seguro
            t2 = (c_i + h_i - p_i) / v_seguro
            lo = np.where(paralelo, -np.inf, np.minimum(t1, t2))
            hi = np.where(paralelo, np.inf, np.maximum(t1, t2))
            fuera_de_banda = paralelo & (np.abs(p_i - c_i) > h_i)
            lo = np.where(fuera_de_banda, np.inf, lo)
            hi = np.where(fuera_de_banda, -np.inf, hi)
            entra = np.maximum(entra, lo)
            sale = np.minimum(sale, hi)
    else:
        cx, cy = obstaculo.centro
        dx = px - cx
        dy = py - cy
        # |p + t*v - c|^2 = R^2 con |v| = 1.
        b = dx * vx + dy * vy
        c = dx * dx + dy * dy - obstaculo.radio ** 2
        disc = b * b - c
        hay_raices = disc >= 0.0
        raiz = np.sqrt(np.where(hay_raices, disc, 0.0))
        entra = np.where(hay_raices, -b - raiz, np.inf)
        sale = np.where(hay_raices, -b + raiz, -np.inf)

    golpea = (entra <= sale) & (sale >= 0.0)
    # entra < 0 significa que el punto ya esta dentro del obstaculo: la
    # distancia a su cara de sotavento es 0, la sombra maxima.
    return golpea, np.maximum(entra, 0.0)


def _ref_atenuacion_estela(x, y,
                      *,
                      fuente: Sequence[float],
                      obstaculos: Sequence[Obstaculo],
                      direccion,
                      atenuacion: float,
                      longitud_estela: float,
                      z=None,
                      expansion_vertical: float = 0.0):
    """Copia TEXTUAL de la version obstaculo-por-obstaculo."""
    x, y, direccion = np.broadcast_arrays(np.asarray(x, dtype=float),
                                          np.asarray(y, dtype=float),
                                          np.asarray(direccion, dtype=float))
    factor = np.ones(x.shape, dtype=float)
    if not obstaculos or atenuacion >= 1.0:
        return factor

    cos_d = np.cos(direccion)
    sin_d = np.sin(direccion)
    # Rayo hacia barlovento (contra el viento), unitario.
    vx, vy = -cos_d, -sin_d

    # Solo cuenta lo que se interponga entre la fuente y el punto: mas alla del
    # plano transversal de la fuente ya no hay pluma que bloquear.
    dx_f = x - fuente[0]
    dy_f = y - fuente[1]
    downwind = dx_f * cos_d + dy_f * sin_d

    z_arr = None if z is None else np.asarray(z, dtype=float)

    for obstaculo in obstaculos:
        golpea, distancia = _ref_distancia_a_barlovento(obstaculo, x, y, vx, vy)
        golpea &= distancia <= downwind
        if z_arr is not None:
            # La estela crece hacia arriba con la distancia. Solo ensombrece a
            # los puntos que quedan por debajo de su techo. Para un obstaculo
            # mas alto que el punto de medicion esto es True desde d=0, y el
            # modelo degenera en el 2D anterior.
            techo = obstaculo.altura + expansion_vertical * distancia
            golpea &= z_arr <= techo
        largo = longitud_estela * ancho_transversal(obstaculo, direccion)
        recuperacion = np.clip(distancia / np.maximum(largo, _EPS), 0.0, 1.0)
        propio = atenuacion + (1.0 - atenuacion) * recuperacion
        factor = np.where(golpea, np.minimum(factor, propio), factor)

    return factor


def _casos_de_comparacion():
    """Obstaculos reales de los tres mapas + sinteticos con casos borde."""
    comun = cargar_entorno_comun()
    casos = []
    for m in (1, 2, 3):
        esc = cargar_escenario(f'mapa_{m}.yaml', comun)
        casos.append((f'mapa_{m}', list(esc.obstaculos)))
    sinteticos = [CAJA, CILINDRO,
                  Obstaculo(tipo='caja', centro=(5.0, 3.0), dim=(2.0, 6.0),
                            altura=4.0),
                  Obstaculo(tipo='cilindro', centro=(-6.0, -2.0), radio=1.5,
                            altura=3.0)]
    return casos, sinteticos


@pytest.mark.parametrize('con_z', [False, True])
def test_vectorizada_identica_a_la_referencia(con_z):
    """Mismos bits que la version obstaculo-por-obstaculo, en puntos al azar,
    direcciones al azar y las direcciones exactamente paralelas a los ejes
    (donde entra la rama ``paralelo`` del metodo de slabs)."""
    casos, sinteticos = _casos_de_comparacion()
    rng = np.random.default_rng(14)
    n = 4000
    direccion = rng.uniform(-math.pi, math.pi, n)
    direccion[:400] = rng.choice([0.0, math.pi / 2, math.pi, -math.pi / 2], 400)
    z = rng.uniform(0.0, 15.0, n) if con_z else None
    comparados = 0
    for nombre, obstaculos in casos:
        for lista in (obstaculos, sinteticos, obstaculos + sinteticos):
            if not lista:
                continue
            # La mitad de los puntos al azar en todo el dominio; la otra mitad
            # DENTRO de estelas (aguas abajo de un obstaculo al azar), para que
            # la comparacion ejercite de verdad las ramas con sombra. Sin esto
            # casi todos los factores valen 1 y un cambio de redondeo en la
            # distancia pasaria inadvertido.
            x = rng.uniform(-35.0, 35.0, n)
            y = rng.uniform(-35.0, 35.0, n)
            k = n // 2
            elegidos = rng.integers(len(lista), size=k)
            d = rng.uniform(0.0, 25.0, k)
            lateral = rng.uniform(-3.0, 3.0, k)
            cx = np.array([lista[e].centro[0] for e in elegidos])
            cy = np.array([lista[e].centro[1] for e in elegidos])
            x[:k] = cx + d * np.cos(direccion[:k]) - lateral * np.sin(direccion[:k])
            y[:k] = cy + d * np.sin(direccion[:k]) + lateral * np.cos(direccion[:k])
            kwargs = dict(fuente=(-22.0, 1.0), obstaculos=lista,
                          direccion=direccion, atenuacion=ATENUACION,
                          longitud_estela=LONGITUD, z=z,
                          expansion_vertical=0.25)
            nueva = atenuacion_estela(x, y, **kwargs)
            ref = _ref_atenuacion_estela(x, y, **kwargs)
            assert nueva.shape == ref.shape
            np.testing.assert_array_equal(nueva, ref)
            # Que la comparacion no sea trivial: muchos puntos con sombra
            # parcial (ni 1 ni la atenuacion maxima).
            parcial = (ref > ATENUACION) & (ref < 1.0)
            assert parcial.sum() > 200, (nombre, int(parcial.sum()))
            # Tambien punto por punto, que es como la llama el sensor.
            for k in range(0, n, 397):
                kw = dict(kwargs, direccion=direccion[k],
                          z=None if z is None else z[k])
                assert (atenuacion_estela(x[k], y[k], **kw)
                        == _ref_atenuacion_estela(x[k], y[k], **kw))
            comparados += 1
    assert comparados >= 7   # el Mapa 1 no tiene obstaculos


def test_vectorizada_con_grilla_2d():
    """Con puntos en forma de grilla (como en la calibracion), igual forma y
    mismos bits."""
    _, sinteticos = _casos_de_comparacion()
    xx, yy = np.meshgrid(np.linspace(-30, 30, 61), np.linspace(-30, 30, 41))
    kwargs = dict(fuente=(-25.0, 0.0), obstaculos=sinteticos, direccion=0.3,
                  atenuacion=ATENUACION, longitud_estela=LONGITUD)
    nueva = atenuacion_estela(xx, yy, **kwargs)
    assert nueva.shape == xx.shape
    np.testing.assert_array_equal(nueva, _ref_atenuacion_estela(xx, yy, **kwargs))
