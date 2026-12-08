"""Tests de la visualizacion de la fuente en Gazebo.

Lo que importa fijar: (1) el modelo es SOLO visual (ninguna colision, estatico)
y no puede tocar la fisica de una corrida; (2) se dibuja donde esta la fuente
de ESA corrida, con la zona de exito de radio delta a la altitud de vuelo; y
(3) apagado por defecto: E6 no lo usa.
"""
import math
import xml.etree.ElementTree as ET
from pathlib import Path
from types import SimpleNamespace

import pytest

import numpy as np

from tesis_sim.config import cargar_entorno_comun, cargar_escenario, cargar_protocolo

from tesis_sim.entorno import Accion, UAVEnv
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.semillas import ClaveCorrida
from tesis_sim.visualizacion import (
    ALFA_BORDE, ALFA_CORTE_GAZEBO, ALFA_MAX, BAJO_ALTITUD, GRIS_SUELO, NOMBRE_ENTIDAD, PERIODO_PLUMA, PREFIJO_PLUMA,
    SALTO_Z_VERSIONES, SIGMA_INVISIBLE, SIGMA_OPACO, SIGMA_TOPE_COLOR, Z_ESCONDIDA,
    VisorGazebo, campo_pluma,
    directorio_texturas, ejes_pluma, imagen_pluma, mascara_obstaculos, nivel_pluma,
    peticion_crear, ALTURAS_CAPAS_3D, ALFA_PUNTO_3D, DENSIDAD_MAX_3D, imagen_capa_3d,
    mascara_bajo_altura, patron_tramado, apuntar_humo, INCLINACION_HUMO,
    SIGMA_INICIO_PLUMA, VIDA_HUMO,
    sdf_fuente, sdf_pluma)


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


def _modelo(comun, protocolo):
    texto = sdf_fuente(comun.dominio.altitud_vuelo, protocolo.delta)
    return ET.fromstring(texto.split('?>', 1)[1]).find('model')


def test_el_modelo_es_solo_visual_y_estatico(comun, protocolo, tmp_path):
    """Sin <collision>: no puede chocar con el UAV ni alterar la fisica."""
    modelo = _modelo(comun, protocolo)
    assert modelo.find('static').text == 'true'
    assert modelo.findall('.//collision') == []
    assert modelo.get('name') == NOMBRE_ENTIDAD


def test_zona_de_exito_mide_delta_y_esta_a_la_altitud_de_vuelo(comun, protocolo, tmp_path):
    modelo = _modelo(comun, protocolo)
    zona = modelo.find(".//visual[@name='zona_exito']")
    radio = float(zona.find('geometry/cylinder/radius').text)
    z = float(zona.find('pose').text.split()[2])
    assert radio == pytest.approx(protocolo.delta)            # 3 m
    assert z == pytest.approx(comun.dominio.altitud_vuelo)    # 10 m


def test_la_columna_sobresale_de_la_altitud_de_vuelo(comun, protocolo, tmp_path):
    """Debe verse aunque la fuente caiga dentro de un obstaculo sobrevolable."""
    modelo = _modelo(comun, protocolo)
    columna = modelo.find(".//visual[@name='columna']")
    alto = float(columna.find('geometry/cylinder/length').text)
    altura_max_sobrevolable = comun.dominio.altitud_vuelo   # <= 10 m por definicion
    assert alto > altura_max_sobrevolable


def test_el_humo_usa_texturas_que_existen(comun, protocolo, tmp_path):
    modelo = _modelo(comun, protocolo)
    emisor = modelo.find('.//particle_emitter')
    assert emisor is not None
    assert Path(emisor.find('.//albedo_map').text).is_file()
    assert Path(emisor.find('color_range_image').text).is_file()
    assert (directorio_texturas() / 'humo.png').is_file()


def test_peticion_ubica_la_fuente_y_orienta_el_humo_con_el_viento():
    req = peticion_crear(Path('/tmp/f.sdf'), -19.386, 3.663, math.pi / 2)
    assert 'x: -19.386 ' in req and 'y: 3.663 ' in req and 'z: 0.0' in req
    assert f'z: {math.sin(math.pi / 4)!r}' in req      # yaw = direccion del viento
    assert f'name: "{NOMBRE_ENTIDAD}"' in req


class _Ejecutor:
    def __init__(self):
        self.llamadas = []

    def __call__(self, cmd, **kwargs):
        self.llamadas.append(cmd)
        return SimpleNamespace(returncode=0, stdout='data: true', stderr='')


def _env(comun, protocolo):
    escenario = cargar_escenario('mapa_2.yaml', comun)
    piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                         comun.uav.velocidad_max_vertical)
    return UAVEnv(escenario, comun, protocolo, piloto)


def _clave(rep=0):
    return ClaveCorrida(estrategia='prueba', mapa_id=2, nivel_ruido_idx=0,
                        repeticion=rep, fase='piloto')


def _de_la_fuente(llamadas):
    return [c for c in llamadas if NOMBRE_ENTIDAD in ' '.join(c)]


def test_por_defecto_no_hay_visor(comun, protocolo, tmp_path):
    assert _env(comun, protocolo).visor is None


def test_reset_dibuja_la_fuente_de_esa_corrida(comun, protocolo, tmp_path):
    env = _env(comun, protocolo)
    ejecutor = _Ejecutor()
    env.visor = VisorGazebo('mapa_2', ejecutar=ejecutor, directorio=tmp_path)
    env.reset(_clave(0))
    mundo = _de_la_fuente(ejecutor.llamadas)
    assert len(mundo) == 1
    cmd = mundo[0]
    assert '/world/mapa_2/create' in cmd
    req = cmd[cmd.index('--req') + 1]
    assert f'x: {env.fuente[0]!r} ' in req and f'y: {env.fuente[1]!r} ' in req

    # Otra corrida en el mismo mundo: se quita la anterior y se crea la nueva.
    env.reset(_clave(1))
    mundo = _de_la_fuente(ejecutor.llamadas)
    assert ['remove' in ' '.join(c) for c in mundo[1:]] == [True, False]
    req = mundo[2][mundo[2].index('--req') + 1]
    assert f'x: {env.fuente[0]!r} ' in req


def test_el_visor_no_cambia_la_corrida(comun, protocolo, tmp_path):
    """Misma clave con y sin visor: misma fuente, misma partida, misma lectura."""
    sin = _env(comun, protocolo)
    o_sin = sin.reset(_clave(3))
    con = _env(comun, protocolo)
    lanzador = _Lanzador()
    con.visor = VisorGazebo('mapa_2', ejecutar=_Ejecutor(), lanzar=lanzador, directorio=tmp_path)
    o_con = con.reset(_clave(3))
    assert sin.fuente == con.fuente
    assert o_sin.posicion == o_con.posicion
    assert o_sin.lectura == o_con.lectura
    # Varios pasos: la pluma se recalcula (lee el sensor y el viento) y la
    # corrida tiene que quedar IGUAL bit a bit: trayectoria y cada lectura.
    for accion in (Accion.ESTE, Accion.NORTE, Accion.ESTE, Accion.SUR, Accion.OESTE):
        sin.step(accion)
        con.step(accion)
    assert len(lanzador.llamadas) >= 3          # la pluma SI se actualizo
    assert sin.trayectoria == con.trayectoria
    assert sin.mediciones == con.mediciones


class _Lanzador:
    def __init__(self, terminado=True):
        self.llamadas = []
        self.terminado = terminado

    def __call__(self, cmd, **kwargs):
        self.llamadas.append(cmd)
        return SimpleNamespace(poll=lambda: 0 if self.terminado else None)


# ---------------------------------------------------------------------------
# Pluma (mapa de color)
# ---------------------------------------------------------------------------

def test_escala_en_sigmas():
    sigma = 2.0
    r = np.array([0.0, 0.2, SIGMA_INVISIBLE, 1.0, SIGMA_OPACO, SIGMA_TOPE_COLOR, 1e3])
    color, inten = nivel_pluma(r * sigma, sigma)
    assert inten[0] == inten[1] == inten[2] == 0.0       # indistinguible del ruido
    assert 0.0 < inten[3] < 1.0
    assert inten[4] == pytest.approx(1.0)                # 3 sigma: una lectura detecta
    assert inten[6] == pytest.approx(1.0)
    assert color[2] == 0.0 and color[5] == pytest.approx(1.0) and color[6] == 1.0
    assert (np.diff(color) >= 0).all() and (np.diff(inten) >= 0).all()
    with pytest.raises(ValueError):
        nivel_pluma(r, 0.0)


def test_ningun_pixel_cae_bajo_el_corte_alfa_de_gazebo():
    """Gazebo descarta alfa < 0,5: un pixel visible tiene que estar por encima."""
    rng = np.random.default_rng(1)
    c = 10 ** rng.uniform(-3, 2, size=(50, 40))         # de 0,001 a 100 sigma
    alfa = imagen_pluma(c, 1.0, metros_por_pixel=0.25)[..., 3]
    visibles = alfa[alfa > 0]
    assert visibles.size > 0
    assert visibles.min() >= ALFA_BORDE > ALFA_CORTE_GAZEBO
    assert alfa.max() <= ALFA_MAX


def test_la_imagen_va_con_el_norte_arriba_y_el_este_a_la_derecha():
    """Una mancha en el rincon NORESTE del campo [x, y] tiene que quedar arriba
    a la derecha de la imagen [fila, columna]."""
    c = np.zeros((40, 30))                  # 40 en x, 30 en y
    c[33:38, 24:29] = 100.0                 # x grande (este), y grande (norte)
    img = imagen_pluma(c, 1.0, metros_por_pixel=0.25)
    assert img.shape == (30, 40, 4)
    fila, col = np.unravel_index(np.argmax(img[..., 3]), img.shape[:2])
    assert fila < 8 and col > 30
    assert img.min() >= 0.0 and img.max() <= 1.0
    assert img[..., 3][25:, :10].max() == 0.0   # rincon suroeste, vacio


def test_la_imagen_esta_difuminada_hacia_el_gris_del_suelo():
    """Sin escalones: un borde neto del campo se convierte en una rampa de
    COLOR que termina en el gris del suelo (el alfa no puede bajar de 0,5)."""
    c = np.zeros((60, 20))
    c[30:, :] = 100.0                       # mitad este con gas
    img = imagen_pluma(c, 1.0, metros_por_pixel=0.25)
    fila = img[10]
    dibujados = np.flatnonzero(fila[:, 3] > 0)
    borde = fila[dibujados[0], :3]          # el pixel visible mas al oeste
    assert np.abs(borde - GRIS_SUELO).max() < 0.05
    dist = np.abs(fila[dibujados, :3] - GRIS_SUELO).max(axis=1)
    intermedios = ((dist > 0.05) & (dist < dist.max() - 0.05)).sum()
    assert intermedios >= 3                 # hay transicion de color, no un salto


def test_el_plano_de_la_pluma_cubre_omega_y_es_solo_visual(comun, tmp_path):
    dom = comun.dominio
    z = dom.altitud_vuelo - BAJO_ALTITUD
    modelo = ET.fromstring(sdf_pluma('pluma_00007', tmp_path / 'p.png', dom, z)
                           .split('?>', 1)[1]).find('model')
    assert modelo.find('static').text == 'true'
    assert modelo.findall('.//collision') == []
    x, y, zz = map(float, modelo.find('pose').text.split()[:3])
    assert (x, y) == (dom.origen_gazebo[0] + dom.Lx / 2, dom.origen_gazebo[1] + dom.Ly / 2)
    assert zz == pytest.approx(z)
    assert modelo.find('.//plane/size').text.split() == [f'{dom.Lx:g}', f'{dom.Ly:g}']


def test_la_pluma_dibujada_es_el_campo_del_sensor(comun, protocolo, tmp_path):
    """Mismo modelo y mismo viento que el sensor: en el punto del UAV, la
    pluma dibujada coincide con la concentracion limpia que ve el sensor."""
    env = _env(comun, protocolo)
    env.reset(_clave(5))
    xs, ys = ejes_pluma(env.dominio)
    campo = campo_pluma(env, xs, ys)
    i, j = 37, 22
    esperado = env.sensor.concentracion_en(xs[i], ys[j], viento=env.serie_viento)
    assert campo[i, j] == pytest.approx(esperado)
    assert campo.max() > 0


def test_la_pluma_se_actualiza_cada_periodo_y_no_acumula_procesos(comun, protocolo, tmp_path):
    env = _env(comun, protocolo)
    lanzador = _Lanzador()
    visor = VisorGazebo('mapa_2', ejecutar=_Ejecutor(), lanzar=lanzador, directorio=tmp_path)
    env.visor = visor
    env.reset(_clave(0))
    assert visor.version_pluma == 0
    visor.al_tick(env, 0.5 * PERIODO_PLUMA)     # antes del periodo: nada
    assert lanzador.llamadas == []
    visor.al_tick(env, 1.0 * PERIODO_PLUMA)
    assert len(lanzador.llamadas) == 1
    lanzador.terminado = False                  # el envio sigue en curso...
    visor.al_tick(env, 2.0 * PERIODO_PLUMA)     # ...se salta el turno
    assert len(lanzador.llamadas) == 1


def test_primero_crea_la_nueva_y_despues_esconde_la_vieja(comun, protocolo, tmp_path):
    """Sin parpadeo (nunca un instante sin pluma) y SIN /remove: quitar planos
    con textura cada segundo hizo caer la GUI de Fortress."""
    env = _env(comun, protocolo)
    lanzador = _Lanzador()
    visor = VisorGazebo('mapa_2', ejecutar=_Ejecutor(), lanzar=lanzador,
                        directorio=tmp_path)
    env.visor = visor
    env.reset(_clave(0))
    visor.al_tick(env, PERIODO_PLUMA)
    orden = lanzador.llamadas[0][-1]            # bash -c '<crear> & sleep; <esconder> & wait'
    crea = orden.index(f'name: "{PREFIJO_PLUMA}00001"')
    esconde = orden.index(f'name: "{PREFIJO_PLUMA}00000" position')
    assert '/world/mapa_2/create' in orden[:crea] and crea < esconde
    assert '/world/mapa_2/set_pose' in orden[crea:esconde]
    assert f'z: {Z_ESCONDIDA:g}' in orden[esconde:]
    assert '/remove' not in orden
    # Casi a la vez: el "crear" va en segundo plano, no se espera su respuesta
    # antes de esconder (si no, las dos capas conviven ~0,3 s y la pluma "late").
    assert orden[crea:esconde].count(' & sleep ') == 1
    assert orden.rstrip().endswith('& wait')


def test_no_se_acumulan_imagenes_en_disco(comun, protocolo, tmp_path):
    env = _env(comun, protocolo)
    visor = VisorGazebo('mapa_2', ejecutar=_Ejecutor(), lanzar=_Lanzador(), directorio=tmp_path)
    env.visor = visor
    env.reset(_clave(0))
    for k in range(1, 8):
        visor.al_tick(env, k * PERIODO_PLUMA)
    assert visor.version_pluma == 7
    assert len(list(visor._dir.glob(f'{PREFIJO_PLUMA}*.png'))) <= 3


def test_sin_pluma_solo_la_fuente(comun, protocolo, tmp_path):
    env = _env(comun, protocolo)
    ejecutor, lanzador = _Ejecutor(), _Lanzador()
    env.visor = VisorGazebo('mapa_2', pluma=False, ejecutar=ejecutor, lanzar=lanzador, directorio=tmp_path)
    env.reset(_clave(0))
    env.step(Accion.ESTE)
    assert all(f'name: "{PREFIJO_PLUMA}' not in ' '.join(c) for c in ejecutor.llamadas)
    assert lanzador.llamadas == []


def test_la_pluma_no_se_dibuja_dentro_de_los_obstaculos_bloqueantes(comun):
    dom = comun.dominio
    alt = dom.altitud_vuelo
    esc = cargar_escenario('mapa_2.yaml', comun)
    xs, ys = ejes_pluma(dom)
    m = mascara_obstaculos(esc, alt, xs, ys)
    bloq = [o for o in esc.obstaculos if o.bloquea_navegacion(alt)]
    sobre = [o for o in esc.obstaculos if not o.bloquea_navegacion(alt)]
    assert bloq and sobre
    for o in bloq:                              # el centro de cada bloqueante, dentro
        i, j = np.argmin(abs(xs - o.centro[0])), np.argmin(abs(ys - o.centro[1]))
        assert m[i, j]
    for o in sobre:                             # los sobrevolables no se tapan
        i, j = np.argmin(abs(xs - o.centro[0])), np.argmin(abs(ys - o.centro[1]))
        assert not m[i, j]
    area = m.sum() * (xs[1] - xs[0]) * (ys[1] - ys[0])
    area_real = sum(o.area for o in bloq)
    assert area == pytest.approx(area_real, rel=0.05)   # geometria exacta, no la grilla
    assert not mascara_obstaculos(cargar_escenario('mapa_1.yaml', comun), alt, xs, ys).any()


def test_versiones_consecutivas_a_alturas_distintas(comun, protocolo, tmp_path):
    """Si la nueva y la vieja coinciden un instante, no en el MISMO plano."""
    env = _env(comun, protocolo)
    visor = VisorGazebo('mapa_2', ejecutar=_Ejecutor(), lanzar=_Lanzador(),
                        directorio=tmp_path)
    env.visor = visor
    env.reset(_clave(0))
    visor.al_tick(env, PERIODO_PLUMA)
    z = [float(ET.parse(tmp_path / f'{PREFIJO_PLUMA}{k:05d}.sdf').getroot()
               .find('model/pose').text.split()[2]) for k in (0, 1)]
    assert abs(z[1] - z[0]) == pytest.approx(SALTO_Z_VERSIONES)
    assert max(z) < comun.dominio.altitud_vuelo


def test_periodo_configurable(comun, protocolo, tmp_path):
    env = _env(comun, protocolo)
    lanzador = _Lanzador()
    visor = VisorGazebo('mapa_2', ejecutar=_Ejecutor(), lanzar=lanzador,
                        directorio=tmp_path, periodo=0.5)
    env.visor = visor
    env.reset(_clave(0))
    visor.al_tick(env, 0.4)
    assert lanzador.llamadas == []
    visor.al_tick(env, 0.5)
    assert len(lanzador.llamadas) == 1
    with pytest.raises(ValueError):
        VisorGazebo('mapa_2', directorio=tmp_path, periodo=0.0)


# ---------------------------------------------------------------------------
# Pluma 3D (prototipo)
# ---------------------------------------------------------------------------

def test_sin_humo_en_modo_3d(comun, protocolo):
    con = ET.fromstring(sdf_fuente(comun.dominio.altitud_vuelo, protocolo.delta)
                        .split('?>', 1)[1]).find('model')
    sin = ET.fromstring(sdf_fuente(comun.dominio.altitud_vuelo, protocolo.delta, humo=False)
                        .split('?>', 1)[1]).find('model')
    assert con.find('.//particle_emitter') is not None and con.find('plugin') is not None
    assert sin.find('.//particle_emitter') is None and sin.find('plugin') is None
    assert sin.find(".//visual[@name='columna']") is not None   # la columna se queda


def test_capa_3d_puntos_opacos_y_densidad_segun_concentracion():
    n = 80
    umbrales = patron_tramado(0, (n, n))
    c = np.zeros((n, n))
    c[:, 40:] = 100.0                         # mitad norte: mucho gas
    c[:, 20:40] = 0.6                         # franja: poco gas
    img = imagen_capa_3d(c, 1.0, umbrales, pixeles_por_punto=2)
    assert img.shape == (2 * n, 2 * n, 4)
    alfa = img[..., 3]
    assert set(np.unique(alfa)) <= {0.0, ALFA_PUNTO_3D}   # o nada, o punto opaco
    assert ALFA_PUNTO_3D > ALFA_CORTE_GAZEBO
    mucho = (alfa[:80] > 0).mean()             # filas de arriba = norte
    poco = (alfa[80:120] > 0).mean()
    nada = (alfa[120:] > 0).mean()
    assert mucho == pytest.approx(DENSIDAD_MAX_3D, abs=0.05)
    assert 0 < poco < mucho and nada == 0.0


def test_el_patron_es_fijo_por_capa():
    a = patron_tramado(2, (30, 30))
    assert np.array_equal(a, patron_tramado(2, (30, 30)))
    assert not np.array_equal(a, patron_tramado(3, (30, 30)))


def test_a_baja_altura_tambien_tapan_los_sobrevolables(comun):
    dom = comun.dominio
    esc = cargar_escenario('mapa_2.yaml', comun)
    xs, ys = ejes_pluma(dom)
    sobre = [o for o in esc.obstaculos if not o.bloquea_navegacion(dom.altitud_vuelo)][0]
    i = np.argmin(abs(xs - sobre.centro[0]))
    j = np.argmin(abs(ys - sobre.centro[1]))
    assert mascara_bajo_altura(esc, 1.0, xs, ys)[i, j]
    assert not mascara_bajo_altura(esc, sobre.altura + 0.5, xs, ys)[i, j]


def test_modo_3d_una_entidad_con_todas_las_capas(comun, protocolo, tmp_path):
    env = _env(comun, protocolo)
    ejecutor = _Ejecutor()
    visor = VisorGazebo('mapa_2', ejecutar=ejecutor, lanzar=_Lanzador(),
                        directorio=tmp_path, modo_3d=True)
    env.visor = visor
    env.reset(_clave(0))
    crear = [c for c in ejecutor.llamadas if f'name: "{PREFIJO_PLUMA}00000"' in ' '.join(c)]
    assert len(crear) == 1                                  # UNA entidad por version
    modelo = ET.parse(tmp_path / f'{PREFIJO_PLUMA}00000.sdf').getroot().find('model')
    visuales = modelo.findall('.//visual')
    assert len(visuales) == 1 + len(ALTURAS_CAPAS_3D)
    z0 = float(modelo.find('pose').text.split()[2])
    alturas = sorted(z0 + float(v.find('pose').text.split()[2]) for v in visuales[1:])
    assert alturas == pytest.approx(sorted(ALTURAS_CAPAS_3D))
    assert modelo.findall('.//collision') == []
    fuente = ET.parse(tmp_path / 'fuente.sdf').getroot().find('model')
    assert fuente.find('.//particle_emitter') is None        # el humo se reemplaza


def _emisor(texto):
    return ET.fromstring(texto.split('?>', 1)[1]).find('.//particle_emitter')


def _fin_humo(emisor):
    """(distancia, altura) donde termina una bocanada a velocidad media,
    calculado con los valores ESCRITOS en el SDF."""
    z0, pitch = (float(v) for v in emisor.find('pose').text.split()[2:5:2])
    vida = float(emisor.find('lifetime').text)
    v = (float(emisor.find('min_velocity').text) + float(emisor.find('max_velocity').text)) / 2
    return v * math.cos(-pitch) * vida, z0 + v * math.sin(-pitch) * vida


def test_el_humo_termina_en_el_punto_pedido(comun, protocolo):
    alt = comun.dominio.altitud_vuelo
    d, h = _fin_humo(_emisor(sdf_fuente(alt, protocolo.delta, destino_humo=(13.0, 9.8))))
    assert d == pytest.approx(13.0, abs=0.01) and h == pytest.approx(9.8, abs=0.01)
    with pytest.raises(ValueError):
        apuntar_humo(5.0, 0.1)                  # destino bajo el emisor


def test_sin_destino_el_humo_de_siempre(comun, protocolo):
    e = _emisor(sdf_fuente(comun.dominio.altitud_vuelo, protocolo.delta))
    assert float(e.find('lifetime').text) == pytest.approx(VIDA_HUMO)
    assert float(e.find('pose').text.split()[4]) == pytest.approx(-INCLINACION_HUMO, abs=1e-3)


def test_la_pluma_nace_donde_termina_el_humo(comun, protocolo, tmp_path):
    """El humo apunta al punto mas cercano a la fuente
    donde la pluma ya tiene color, a la altura del plano de la pluma."""
    env = _env(comun, protocolo)
    visor = VisorGazebo('mapa_2', ejecutar=_Ejecutor(), lanzar=_Lanzador(),
                        directorio=tmp_path)
    env.visor = visor
    env.reset(_clave(0))
    xs, ys = ejes_pluma(env.dominio)
    c = campo_pluma(env, xs, ys)
    c[mascara_obstaculos(env.escenario, env.dominio.altitud_vuelo, xs, ys)] = 0.0
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    hay = c >= SIGMA_INICIO_PLUMA * env.sensor.sigma
    esperado = np.hypot(X[hay] - env.fuente[0], Y[hay] - env.fuente[1]).min()
    d, h = _fin_humo(_emisor((tmp_path / 'fuente.sdf').read_text()))
    assert d == pytest.approx(esperado, abs=0.01)
    assert h == pytest.approx(env.dominio.altitud_vuelo - BAJO_ALTITUD, abs=0.01)
    assert 5.0 < d < 30.0                       # el crater: aguas abajo, no encima
