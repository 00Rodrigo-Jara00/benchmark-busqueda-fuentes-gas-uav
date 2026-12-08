"""Tests de los mundos SDF generados desde la configuracion.

Estos tests cierran la deuda estructural que habia quedado anotada: hasta
entonces los mundos se escribian a mano y duplicaban datos que ya vivian en los
YAML, sin que nada verificara que las dos copias coincidieran.

El modo de falla era silencioso y de la misma familia que las trampas de Gazebo
ya documentadas: alguien recalibra un parametro en el YAML, los tests pasan
(leen el YAML), Gazebo arranca sin error (el SDF sigue siendo valido) y el
experimento corre con el valor viejo. La tesis reportaria un numero y la
simulacion usaria otro.

Lo mas grave no era un escalar suelto sino la LISTA DE OBSTACULOS: config.py
calcula sobre ella rho_obs (que se reporta en la tesis), la conectividad de
Omega_free y |C_free| (denominador de la cobertura, Ec. 8). Si el SDF tuviera
obstaculos distintos, esas validaciones estarian verificando con todo rigor un
escenario que no es el que corre.
"""

import re
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import pytest

from tesis_sim.config import (
    Escenario,
    cargar_entorno_comun,
    cargar_escenario,
)

# El generador vive en scripts/, fuera del paquete instalable.
_RAIZ = Path(__file__).resolve().parents[3]
sys.path.insert(0, str(_RAIZ / 'scripts'))

generar_mundos = pytest.importorskip(
    'generar_mundos', reason='scripts/generar_mundos.py no esta en el arbol')

MAPAS = generar_mundos.MAPAS


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


@pytest.mark.parametrize('archivo_yaml,nombre_mundo', MAPAS)
def test_el_sdf_del_repositorio_esta_al_dia(entorno, archivo_yaml, nombre_mundo):
    """EL TEST QUE CIERRA LA DEUDA.

    El SDF comiteado debe ser exactamente lo que produce el generador a partir
    del YAML. Si alguien edita un mundo a mano, o cambia un YAML sin regenerar,
    esto falla y dice como arreglarlo.
    """
    escenario = cargar_escenario(archivo_yaml, entorno)
    esperado = generar_mundos.generar_mundo(escenario, entorno, nombre_mundo)
    destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'

    assert destino.exists(), f'falta {destino}'
    assert destino.read_text() == esperado, (
        f'{nombre_mundo}.sdf esta desfasado respecto de {archivo_yaml}. '
        'Corre `python3 scripts/generar_mundos.py` y comitea el resultado. '
        'NO edites el SDF a mano.')


@pytest.mark.parametrize('archivo_yaml,nombre_mundo', MAPAS)
def test_el_sdf_es_xml_valido(entorno, archivo_yaml, nombre_mundo):
    """Un SDF mal formado hace que Gazebo arranque un mundo vacio sin quejarse."""
    destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'
    raiz = ET.parse(destino).getroot()
    assert raiz.tag == 'sdf'
    mundos = raiz.findall('world')
    assert len(mundos) == 1
    assert mundos[0].get('name') == nombre_mundo


@pytest.mark.parametrize('archivo_yaml,nombre_mundo', MAPAS)
def test_el_k_del_sdf_coincide_con_el_del_yaml(entorno, archivo_yaml, nombre_mundo):
    """La duplicacion concreta que motivo todo esto.

    Se lee del XML, no del texto: si mañana el generador cambia de formato, el
    test sigue comprobando lo que importa.
    """
    escenario = cargar_escenario(archivo_yaml, entorno)
    destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'
    mundo = ET.parse(destino).getroot().find('world')

    factores = [p.find('force_approximation_scaling_factor')
                for p in mundo.findall('plugin')
                if p.get('name', '').endswith('WindEffects')]
    assert len(factores) == 1, 'debe haber exactamente un plugin WindEffects'
    assert float(factores[0].text) == pytest.approx(
        escenario.viento.k_arrastre_uav)


@pytest.mark.parametrize('archivo_yaml,nombre_mundo', MAPAS)
def test_el_viento_del_sdf_coincide_con_el_del_yaml(entorno, archivo_yaml,
                                                    nombre_mundo):
    """El <wind> inicial debe ser el viento nominal del mapa."""
    import math
    escenario = cargar_escenario(archivo_yaml, entorno)
    destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'
    mundo = ET.parse(destino).getroot().find('world')

    vx, vy, vz = (float(c) for c in
                  mundo.find('wind/linear_velocity').text.split())
    v = escenario.viento
    assert vx == pytest.approx(v.u * math.cos(v.direccion), abs=1e-6)
    assert vy == pytest.approx(v.u * math.sin(v.direccion), abs=1e-6)
    assert vz == 0.0
    assert math.hypot(vx, vy) == pytest.approx(v.u, abs=1e-6)


@pytest.mark.parametrize('archivo_yaml,nombre_mundo', MAPAS)
def test_los_obstaculos_del_sdf_son_los_del_yaml(entorno, archivo_yaml,
                                                 nombre_mundo):
    """LA DEUDA GRAVE: rho_obs, Omega_free y |C_free| salen del YAML.

    Si el SDF llevara otros obstaculos, esas tres cantidades estarian
    describiendo un escenario que no es el que corre en Gazebo.
    """
    escenario = cargar_escenario(archivo_yaml, entorno)
    destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'
    mundo = ET.parse(destino).getroot().find('world')

    modelos = [m for m in mundo.findall('model')
               if re.fullmatch(r'obstaculo_\d+', m.get('name', ''))]
    assert len(modelos) == len(escenario.obstaculos), (
        f'{nombre_mundo}.sdf tiene {len(modelos)} obstaculos y el YAML declara '
        f'{len(escenario.obstaculos)}.')

    for modelo, esperado in zip(modelos, escenario.obstaculos):
        x, y, z = (float(c) for c in modelo.find('pose').text.split()[:3])
        assert (x, y) == pytest.approx(esperado.centro, abs=1e-6)
        # El origen de un cuerpo SDF es su centro geometrico: si z no fuera
        # altura/2 el obstaculo quedaria enterrado o flotando.
        assert z == pytest.approx(esperado.pose_z, abs=1e-6)

        geom = modelo.find('link/collision/geometry')
        if esperado.tipo == 'caja':
            dx, dy, dz = (float(c) for c in geom.find('box/size').text.split())
            assert (dx, dy) == pytest.approx(esperado.dim, abs=1e-6)
            assert dz == pytest.approx(esperado.altura, abs=1e-6)
        else:
            assert float(geom.find('cylinder/radius').text) == pytest.approx(
                esperado.radio, abs=1e-6)
            assert float(geom.find('cylinder/length').text) == pytest.approx(
                esperado.altura, abs=1e-6)


@pytest.mark.parametrize('archivo_yaml,nombre_mundo', MAPAS)
def test_la_aceleracion_maxima_del_sdf_es_la_que_valida_config(
        entorno, archivo_yaml, nombre_mundo):
    """La segunda duplicacion: config.py valida k contra este numero.

    Si el SDF y la constante se desincronizaran, la cota de resolubilidad
    estaria validando contra un presupuesto que el controlador no tiene.
    """
    destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'
    mundo = ET.parse(destino).getroot().find('world')
    nodo = mundo.find(
        ".//plugin[@name='gz::sim::systems::MulticopterVelocityControl']"
        '/maximumLinearAcceleration')
    assert nodo is not None, 'falta <maximumLinearAcceleration>'
    componentes = [float(c) for c in nodo.text.split()]
    assert all(c == pytest.approx(Escenario.ACELERACION_MAX_CONTROLADOR)
               for c in componentes)


@pytest.mark.parametrize('archivo_yaml,nombre_mundo', MAPAS)
def test_el_uav_usa_el_modelo_vendorizado(entorno, archivo_yaml, nombre_mundo):
    """No debe volver a colarse una URL de Fuel.

    Con <include> de Fuel el <enable_wind> se ignora en silencio y el UAV deja
    de sentir el viento, sin ningun error visible.
    """
    destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'
    mundo = ET.parse(destino).getroot().find('world')
    incluidos = mundo.findall('include')
    assert len(incluidos) == 1
    assert incluidos[0].find('uri').text == 'model://X3_tesis'
    assert 'fuel' not in destino.read_text().lower().replace(
        'vendorizada', '').replace('fuel:', '')


def test_windeffects_no_trae_variabilidad_interna(entorno):
    """Un solo proceso estocastico, dos consumidores.

    Si el plugin trajera <sin> o <noise>, el UAV sentiria un viento y la pluma
    se doblaria con otro: el escenario dejaria de ser coherente y ningun
    algoritmo podria razonar sobre el.
    """
    for _, nombre_mundo in MAPAS:
        destino = generar_mundos.DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'
        mundo = ET.parse(destino).getroot().find('world')
        wind = [p for p in mundo.findall('plugin')
                if p.get('name', '').endswith('WindEffects')][0]
        assert wind.find('.//sin') is None, (
            f'{nombre_mundo}: WindEffects no debe traer <sin>')
        assert wind.find('.//noise') is None, (
            f'{nombre_mundo}: WindEffects no debe traer <noise>')
        # OJO: Y time_for_rise no puede ser 0: el plugin abortaria su
        # configuracion y el mundo arrancaria SIN VIENTO, sin error visible.
        for nodo in wind.findall('.//time_for_rise'):
            assert float(nodo.text) > 0.0
