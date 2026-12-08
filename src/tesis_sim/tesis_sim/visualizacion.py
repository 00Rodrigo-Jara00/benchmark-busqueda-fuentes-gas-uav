"""Visualizacion de la fuente contaminante en la GUI de Gazebo.

OJO: SOLO PARA MIRAR. E6 corre headless y NO usa este modulo: se activa
asignando ``env.visor`` (por defecto ``None``), cosa que solo hace
``scripts/correr_corrida_e6.py --visual`` (lo llama ``scripts/ver_corrida.sh``).

Por que hace falta: el contaminante NO existe en Gazebo. La pluma la calcula
:mod:`tesis_sim.dispersion` en Python y el sensor es una llamada a ese modelo;
Gazebo solo simula el UAV, el viento sobre el y los obstaculos. Ademas la
fuente cambia de lugar en cada corrida (la sortea ``UAVEnv.reset`` con la
semilla), asi que no puede estar fija en el SDF del mundo: se CREA en el mundo
vivo, en cuanto se conoce, con el servicio ``/world/<mundo>/create``.

Lo que se dibuja (todo ``<visual>``, NINGUNA ``<collision>``: no toca la fisica):

* una COLUMNA roja delgada sobre la fuente, mas alta que la altitud de vuelo,
  para que se vea aunque la fuente caiga dentro de un obstaculo SOBREVOLABLE
  (pasa: en la corrida formal mapa2/dqn/rep004 cae dentro de la caja de 4 m);
* un DISCO rojo translucido de radio delta A LA ALTITUD DE VUELO: la zona de
  exito. El exito se mide en el plano, con el UAV a esa altura;
* HUMO (emisor de particulas de Gazebo) que sale de la fuente inclinado viento
  abajo. OJO: Es DECORATIVO: marca DONDE esta la fuente, no reproduce la pluma
  del modelo (no tiene sombra, ni crater, ni el viento instantaneo);
* la PLUMA REAL: una IMAGEN translucida justo bajo la altitud de vuelo, con
  colores continuos y bordes difuminados, calculada con el MISMO modelo y el
  MISMO viento (con su historial) que usa el sensor, en unidades del ruido
  sigma de ESA corrida. Se recalcula cada ``PERIODO_PLUMA`` s de simulacion.
  Lo que tiene color es lo que el dron puede llegar a medir; donde no hay
  color, el sensor solo ve ruido.

Como se dibuja la pluma: se calcula C en una grilla fina (``PIXELES_PLUMA``
por lado), se pasa a color con una escala continua en sigmas y una
transparencia que crece suave desde ``SIGMA_INVISIBLE`` hasta ``SIGMA_OPACO``,
se suaviza con un filtro gaussiano y se guarda como PNG. Ese PNG es la textura
de un plano del tamano de Omega. Gazebo Fortress no deja cambiar la textura de
un objeto ya creado, asi que en cada actualizacion se CREA un plano nuevo (con
un PNG de nombre nuevo: la GUI guarda las texturas por nombre) y recien
DESPUES se ESCONDE el anterior bajo el suelo: no hay parpadeo.

OJO: Esconder, NO quitar: quitando (``/remove``) un plano con textura por
segundo, la GUI de Fortress se cayo (violacion de segmento en el render de
Ogre) a los ~96 ciclos, y con ella el servidor y la corrida.

(Primera version: marcadores de un solo color por banda. Se veia en
cuadrados de 1 m y en escalones de color; se busco algo difuminado.)
"""
from __future__ import annotations

import math
import shlex
import subprocess
import tempfile
from pathlib import Path
from typing import Callable, List, Optional, Sequence, Tuple

import numpy as np

#: Nombre de la entidad en el mundo (para quitarla al empezar otra corrida).
NOMBRE_ENTIDAD = 'fuente_contaminante'

#: Inclinacion del chorro de humo sobre la horizontal (rad). La fuente emite a
#: ras de suelo (H = 0) y la pluma recien llega a la altitud de vuelo unos
#: 12 m aguas abajo: ~40 grados da esa forma a ojo.
INCLINACION_HUMO = 0.70

#: Parametros del emisor de humo (m, m/s, m/s por s de vida). Son los de la
#: primera version, la preferida: un chorro largo que llega a
#: la altura de la pluma. Rango de velocidad angosto para que las bocanadas
#: terminen cerca del mismo punto.
HUMO_ALTURA_EMISOR = 0.3
HUMO_TAMANO = 1.2
HUMO_V_MIN = 1.8
HUMO_V_MAX = 2.2
HUMO_CRECIMIENTO = 1.0
#: Vida de las bocanadas si no se sabe donde empieza la pluma (s).
VIDA_HUMO = 8.0

#: El humo APUNTA al punto donde la pluma empieza a verse a la altitud de
#: vuelo y termina ahi (criterio: «que la pluma nazca donde
#: termina el humo»). «Empieza a verse» = el punto mas cercano a la fuente con
#: C >= este umbral (en sigmas): ya tiene color, no solo el gris del borde.
SIGMA_INICIO_PLUMA = 1.0

#: OJO: Cada bocanada es un cuadrado; si su material escribe profundidad, sus
#: esquinas transparentes tapan la pluma dibujada detras (recuadro "vacio").
#: Lo resuelve el plugin de la GUI ``HumoSinProfundidad`` (tesis_worlds/gui),
#: que carga ``scripts/ver_corrida.sh``. SIN ese plugin, el humo alto vuelve
#: a dejar recuadros en la pluma.

#: La columna sobresale esto por encima de la altitud de vuelo (m).
SOBRE_ALTITUD = 2.0

#: Escala de la pluma, en multiplos del sigma del ruido del sensor de la
#: corrida. Bajo 0,25 sigma es transparente: ni promediando las ~20 lecturas
#: de un paso (sigma/sqrt(20) = 0,22 sigma) se distingue del ruido. Desde
#: 3 sigma una SOLA lectura ya supera el umbral de deteccion: ahi la
#: transparencia llega a su maximo. El color sigue subiendo hasta 20 sigma.
SIGMA_INVISIBLE = 0.25
SIGMA_OPACO = 3.0
SIGMA_TOPE_COLOR = 20.0
ALFA_MAX = 0.8

#: OJO: Gazebo (Ogre 2) DESCARTA los pixeles de una textura con alfa < 0,5
#: (medido con franjas de 0,2/0,4/0,6/0,9: solo se ven las dos
#: ultimas). Una transparencia que "se desvanece" hacia 0 no se ve: se corta.
#: Por eso todo pixel visible lleva al menos ``ALFA_BORDE``, y lo que se
#: desvanece en el borde es el COLOR, hacia el gris del suelo.
ALFA_CORTE_GAZEBO = 0.5
ALFA_BORDE = 0.55

#: Gris (valor de textura) que, dibujado con el material de la pluma, se ve
#: IGUAL que el suelo de los mapas desde arriba (medido: el suelo se ve
#: en 164/255; parches de gris 0,45 y 0,55 al 55 % se vieron en 157 y 175).
GRIS_SUELO = 0.49

#: Intensidad (0-1) minima para que un pixel se dibuje, tras el suavizado.
UMBRAL_DIBUJO = 0.01

#: Escala de color (matplotlib), recortada para no llegar al blanco ni al
#: negro: amarillo -> naranja -> rojo -> morado al crecer C/sigma.
MAPA_COLOR = 'inferno_r'
TRAMO_COLOR = (0.08, 0.93)

#: Pixeles por lado de la imagen (60 m / 240 = 0,25 m por pixel).
PIXELES_PLUMA = 240

#: Suavizado gaussiano en metros: lo que "difumina" la pluma. El campo ya es
#: suave; esto ablanda el borde de la transparencia y los cortes de la sombra.
SUAVIZADO_M = 0.75

#: Cada cuanto se recalcula la pluma, en segundos de SIMULACION. Es un
#: MINIMO: si el cambio anterior no termino, el turno se salta. Cada cambio
#: tarda ~0,5-0,8 s de reloj (dos ordenes de ``ign service``), asi que con
#: 0,5 s el periodo efectivo queda en ~0,9 s (300 s de corrida -> 347
#: versiones); pedir menos no acelera nada.
PERIODO_PLUMA = 0.5

#: La pluma va apenas bajo la altitud de vuelo, para que el dron y la zona de
#: exito se vean por encima y no se mezclen con el color.
BAJO_ALTITUD = 0.2

#: Las versiones alternan su altura en este salto (m): si la nueva y la vieja
#: coinciden un instante, no "pelean" por dibujarse en el mismo plano.
SALTO_Z_VERSIONES = 0.01

#: Segundos entre lanzar el "crear" de la version nueva y el "esconder" de la
#: vieja. Se lanzan CASI A LA VEZ: uno detras del otro, cada orden de
#: ``ign service`` tarda ~0,3 s y las dos pluma convivian ese tiempo; con dos
#: capas translucidas superpuestas la pluma se ve mas oscura -> la pluma
#: "latia" en cada actualizacion.
DESFASE_ESCONDER = 0.05

#: Prefijo de las entidades de la pluma (pluma_00000, pluma_00001, ...).
PREFIJO_PLUMA = 'pluma_'

# -- Pluma 3D ---------------------
#: Alturas (m) de las capas extra, ademas del plano de vuelo. Cubren desde
#: cerca del suelo (donde nace la pluma, junto a la fuente) hasta por encima
#: del vuelo (la pluma sigue subiendo viento abajo).
ALTURAS_CAPAS_3D = (1.0, 3.0, 5.0, 7.0, 12.5, 15.5)

#: Lado de los puntos del tramado (m): 2 x 2 pixeles de 0,25 m. Un punto de
#: un solo pixel se perderia: la tarjeta interpola la textura y el alfa
#: interpolado de un pixel aislado cae bajo el corte de 0,5.
PUNTO_3D_M = 0.5

#: Fraccion maxima de celdas con punto (donde C >= 3 sigma): las capas son
#: "nubes" ralas, que dejan ver las de abajo.
DENSIDAD_MAX_3D = 0.30
ALFA_PUNTO_3D = 0.75

#: Semilla del patron de puntos (fijo por capa: al moverse la pluma, los
#: puntos aparecen y desaparecen, no saltan al azar en cada actualizacion).
SEMILLA_TRAMADO = 20261018

#: Cota a la que se manda una version vieja de la pluma: bajo el suelo
#: (opaco), donde no se ve.
Z_ESCONDIDA = -100.0


def directorio_texturas() -> Path:
    """Texturas del humo: instaladas en ``share/tesis_worlds`` o en el fuente."""
    relativo = Path('models') / 'fuente_contaminante' / 'materials' / 'textures'
    try:
        from ament_index_python.packages import get_package_share_directory
        instalado = Path(get_package_share_directory('tesis_worlds')) / relativo
        if instalado.is_dir():
            return instalado
    except Exception:  # noqa: BLE001 - ament ausente fuera de un entorno ROS
        pass
    return Path(__file__).resolve().parents[2] / 'tesis_worlds' / relativo


def apuntar_humo(distancia: float, altura: float) -> Tuple[float, float]:
    """(inclinacion en rad, vida en s) para que una bocanada a velocidad media
    salga del emisor y termine en el punto a ``distancia`` m (horizontal) y
    ``altura`` m (sobre el suelo) de la fuente."""
    sube = altura - HUMO_ALTURA_EMISOR
    if distancia <= 0 or sube <= 0:
        raise ValueError('el punto de destino del humo tiene que estar adelante y arriba.')
    v_media = (HUMO_V_MIN + HUMO_V_MAX) / 2
    return math.atan2(sube, distancia), math.hypot(distancia, sube) / v_media


def inicio_pluma(c: np.ndarray, sigma: float, xs: np.ndarray, ys: np.ndarray,
                 fuente: Tuple[float, float]) -> Optional[float]:
    """Distancia horizontal (m) de la fuente al punto mas cercano donde la pluma
    ya tiene color (C >= SIGMA_INICIO_PLUMA sigma); ``None`` si no hay."""
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    hay = np.asarray(c) >= SIGMA_INICIO_PLUMA * sigma
    if not hay.any():
        return None
    return float(np.hypot(X[hay] - fuente[0], Y[hay] - fuente[1]).min())


def sdf_fuente(altitud_vuelo: float, delta: float,
               texturas: Optional[Path] = None, humo: bool = True,
               destino_humo: Optional[Tuple[float, float]] = None) -> str:
    """SDF del modelo visual de la fuente, con origen EN la fuente (z = 0).

    ``destino_humo``: (distancia horizontal, altura) del punto donde tiene que
    terminar el humo (donde nace la pluma). Sin el, inclinacion y vida fijas.
    """
    if destino_humo is None:
        inclinacion, vida = INCLINACION_HUMO, VIDA_HUMO
    else:
        inclinacion, vida = apuntar_humo(*destino_humo)
    texturas = texturas or directorio_texturas()
    alto = altitud_vuelo + SOBRE_ALTITUD
    emisor = f"""      <particle_emitter name="humo" type="point">
        <pose>0 0 {HUMO_ALTURA_EMISOR:g} 0 {-inclinacion:.4f} 0</pose>
        <emitting>true</emitting>
        <particle_size>{HUMO_TAMANO:g} {HUMO_TAMANO:g} {HUMO_TAMANO:g}</particle_size>
        <lifetime>{vida:.3f}</lifetime>
        <rate>30</rate>
        <min_velocity>{HUMO_V_MIN:g}</min_velocity>
        <max_velocity>{HUMO_V_MAX:g}</max_velocity>
        <scale_rate>{HUMO_CRECIMIENTO:g}</scale_rate>
        <material>
          <diffuse>1 1 1</diffuse><specular>0 0 0</specular>
          <pbr><metal><albedo_map>{texturas / 'humo.png'}</albedo_map></metal></pbr>
        </material>
        <color_range_image>{texturas / 'humo_colores.png'}</color_range_image>
      </particle_emitter>
""" if humo else ''
    plugin = """    <plugin filename="ignition-gazebo-particle-emitter2-system"
            name="ignition::gazebo::systems::ParticleEmitter2"/>
""" if humo else ''
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{NOMBRE_ENTIDAD}">
    <static>true</static>
    <link name="marcador">
      <visual name="columna">
        <pose>0 0 {alto / 2:.3f} 0 0 0</pose>
        <geometry><cylinder><radius>0.12</radius><length>{alto:.3f}</length></cylinder></geometry>
        <cast_shadows>false</cast_shadows>
        <material><ambient>0.8 0.05 0.05 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse><emissive>0.6 0 0 1</emissive></material>
      </visual>
      <visual name="base">
        <pose>0 0 0.15 0 0 0</pose>
        <geometry><cylinder><radius>0.5</radius><length>0.3</length></cylinder></geometry>
        <material><ambient>0.8 0.05 0.05 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse><emissive>0.6 0 0 1</emissive></material>
      </visual>
      <visual name="zona_exito">
        <pose>0 0 {altitud_vuelo:.3f} 0 0 0</pose>
        <geometry><cylinder><radius>{delta:.3f}</radius><length>0.03</length></cylinder></geometry>
        <cast_shadows>false</cast_shadows>
        <transparency>0.65</transparency>
        <material><ambient>1 0.2 0.2 1</ambient><diffuse>1 0.2 0.2 1</diffuse><emissive>0.5 0.1 0.1 1</emissive></material>
      </visual>
{emisor}    </link>
{plugin}  </model>
</sdf>
"""


def peticion_crear(archivo_sdf: Path, x: float, y: float, yaw: float) -> str:
    """Peticion (texto protobuf) de ``ignition.msgs.EntityFactory``."""
    return (f'sdf_filename: "{archivo_sdf}" name: "{NOMBRE_ENTIDAD}" '
            f'allow_renaming: false '
            f'pose: {{position: {{x: {x!r} y: {y!r} z: 0.0}} '
            f'orientation: {{x: 0.0 y: 0.0 z: {math.sin(yaw / 2)!r} '
            f'w: {math.cos(yaw / 2)!r}}}}}')


def ejes_pluma(dominio) -> Tuple[np.ndarray, np.ndarray]:
    """Centros de los pixeles de la imagen de la pluma, dentro de Omega."""
    x0, y0 = dominio.origen_gazebo
    rx, ry = dominio.Lx / PIXELES_PLUMA, dominio.Ly / PIXELES_PLUMA
    return (x0 + (np.arange(PIXELES_PLUMA) + 0.5) * rx,
            y0 + (np.arange(PIXELES_PLUMA) + 0.5) * ry)


def campo_pluma(env, xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """C limpio en el plano de vuelo, con el sensor y el viento de la corrida.

    Indexado [i, j] = (x, y). OJO: Usa ``concentracion_en`` (sin ruido), NUNCA
    ``medir``: ``medir`` consumiria numeros del generador del sensor y
    cambiaria la corrida.
    """
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    return np.asarray(env.sensor.concentracion_en(X, Y, viento=env.serie_viento))


def mascara_obstaculos(escenario, altitud_vuelo: float,
                       xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """True en los pixeles DENTRO de un obstaculo BLOQUEANTE ([i, j] = (x, y)).

    El plano de la pluma (a la altitud de vuelo) atraviesa los obstaculos mas
    altos que el vuelo: sin esta mascara se veria gas "dentro" de ellos. Los
    sobrevolables no se enmascaran (estan por debajo del plano). Geometria
    exacta (cajas alineadas a los ejes y cilindros), no la grilla de 2 m.
    """
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    dentro = np.zeros(X.shape, dtype=bool)
    for o in escenario.obstaculos:
        if not o.bloquea_navegacion(altitud_vuelo):
            continue
        cx, cy = o.centro
        if o.tipo == 'caja':
            dentro |= (np.abs(X - cx) <= o.dim[0] / 2) & (np.abs(Y - cy) <= o.dim[1] / 2)
        else:
            dentro |= np.hypot(X - cx, Y - cy) <= o.radio
    return dentro


def nivel_pluma(c: np.ndarray, sigma: float) -> Tuple[np.ndarray, np.ndarray]:
    """(posicion en la escala de color, intensidad), ambas en [0, 1].

    Escala LOGARITMICA en sigmas: la pluma abarca varios ordenes de magnitud.
    La intensidad vale 0 bajo ``SIGMA_INVISIBLE`` y 1 desde ``SIGMA_OPACO``.
    """
    if sigma <= 0:
        raise ValueError('sigma debe ser > 0 para expresar la pluma en sigmas.')
    log_r = np.log10(np.maximum(np.asarray(c, dtype=float) / sigma, 1e-12))
    lo = math.log10(SIGMA_INVISIBLE)
    color = np.clip((log_r - lo) / (math.log10(SIGMA_TOPE_COLOR) - lo), 0.0, 1.0)
    intensidad = np.clip((log_r - lo) / (math.log10(SIGMA_OPACO) - lo), 0.0, 1.0)
    return color, intensidad


def imagen_pluma(c: np.ndarray, sigma: float, metros_por_pixel: float) -> np.ndarray:
    """Imagen RGBA (filas = y de NORTE a sur, columnas = x de oeste a este).

    ``c`` viene indexado [i, j] = (x, y), como :func:`campo_pluma`.

    Cada pixel o es transparente (alfa 0) o tiene alfa entre ``ALFA_BORDE``
    y ``ALFA_MAX``: nunca cae bajo el corte de Gazebo. El desvanecido del
    borde lo hace el color, que se mezcla con ``GRIS_SUELO`` cuanto menor es
    la intensidad: en 0,25 sigma la pluma tiene el color del suelo.
    """
    from matplotlib import cm
    from scipy.ndimage import gaussian_filter

    color, intensidad = nivel_pluma(c, sigma)
    s = SUAVIZADO_M / metros_por_pixel
    color = gaussian_filter(color, s)
    intensidad = gaussian_filter(intensidad, s)
    lo, hi = TRAMO_COLOR
    rgba = cm.get_cmap(MAPA_COLOR)(lo + (hi - lo) * color)
    w = intensidad[..., None]
    rgba[..., :3] = (1.0 - w) * GRIS_SUELO + w * rgba[..., :3]
    rgba[..., 3] = np.where(intensidad > UMBRAL_DIBUJO,
                            ALFA_BORDE + (ALFA_MAX - ALFA_BORDE) * intensidad, 0.0)
    # [x, y] -> [fila, columna] con el norte arriba, que es como la textura
    # queda apoyada sobre el plano.
    return np.ascontiguousarray(np.transpose(rgba, (1, 0, 2))[::-1])


def mascara_bajo_altura(escenario, z: float,
                       xs: np.ndarray, ys: np.ndarray) -> np.ndarray:
    """True dentro de los obstaculos que llegan a la altura ``z`` (cualquier
    clase: a 1 m de altura tambien tapan los sobrevolables)."""
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    dentro = np.zeros(X.shape, dtype=bool)
    for o in escenario.obstaculos:
        if o.altura < z:
            continue
        cx, cy = o.centro
        if o.tipo == 'caja':
            dentro |= (np.abs(X - cx) <= o.dim[0] / 2) & (np.abs(Y - cy) <= o.dim[1] / 2)
        else:
            dentro |= np.hypot(X - cx, Y - cy) <= o.radio
    return dentro


def patron_tramado(k: int, forma: Tuple[int, int]) -> np.ndarray:
    """Umbrales fijos en [0, 1) para la capa ``k`` (misma capa, mismo patron)."""
    return np.random.default_rng([SEMILLA_TRAMADO, k]).random(forma)


def imagen_capa_3d(c: np.ndarray, sigma: float, umbrales: np.ndarray,
                   pixeles_por_punto: int) -> np.ndarray:
    """Capa tramada: puntos opacos cuya densidad crece con C/sigma.

    ``c`` y ``umbrales`` van en la grilla de PUNTOS ([i, j] = (x, y)); cada
    punto se agranda a ``pixeles_por_punto`` x ``pixeles_por_punto`` pixeles.
    Un punto se dibuja si su umbral fijo es menor que la densidad local.
    """
    from matplotlib import cm

    color, intensidad = nivel_pluma(c, sigma)
    hay = umbrales < DENSIDAD_MAX_3D * intensidad
    lo, hi = TRAMO_COLOR
    rgba = cm.get_cmap(MAPA_COLOR)(lo + (hi - lo) * color)
    rgba[..., 3] = np.where(hay, ALFA_PUNTO_3D, 0.0)
    rgba = np.repeat(np.repeat(rgba, pixeles_por_punto, 0), pixeles_por_punto, 1)
    return np.ascontiguousarray(np.transpose(rgba, (1, 0, 2))[::-1])


def _visual_textura(nombre: str, png: Path, dominio, dz: float = 0.0) -> str:
    return f"""
      <visual name="{nombre}">
        <pose>0 0 {dz:g} 0 0 0</pose>
        <cast_shadows>false</cast_shadows>
        <geometry><plane><normal>0 0 1</normal><size>{dominio.Lx:g} {dominio.Ly:g}</size></plane></geometry>
        <transparency>0.0001</transparency>
        <material>
          <ambient>0 0 0 1</ambient><diffuse>0 0 0 1</diffuse>
          <specular>0 0 0 1</specular><emissive>1 1 1 1</emissive>
          <pbr><metal>
            <albedo_map>{png}</albedo_map><emissive_map>{png}</emissive_map>
            <roughness>1</roughness><metalness>0</metalness>
          </metal></pbr>
        </material>
      </visual>"""


def sdf_pluma(nombre: str, png: Path, dominio, z: float,
              capas: Sequence[Tuple[Path, float]] = ()) -> str:
    """Plano del tamano de Omega con la imagen como textura (solo visual).

    ``capas``: planos extra (imagen, desplazamiento vertical respecto de ``z``)
    del modo 3D, en el MISMO modelo: una sola entidad por version.
    """
    cx = dominio.origen_gazebo[0] + dominio.Lx / 2
    cy = dominio.origen_gazebo[1] + dominio.Ly / 2
    visuales = _visual_textura('pluma', png, dominio) + ''.join(
        _visual_textura(f'capa_{k}', p, dominio, dz) for k, (p, dz) in enumerate(capas))
    return f"""<?xml version="1.0"?>
<sdf version="1.9">
  <model name="{nombre}">
    <static>true</static>
    <pose>{cx:g} {cy:g} {z:g} 0 0 0</pose>
    <link name="pluma">{visuales}
    </link>
  </model>
</sdf>
"""


def _servicio(servicio: str, reqtype: str, req: str) -> List[str]:
    return ['ign', 'service', '-s', servicio, '--reqtype', reqtype,
            '--reptype', 'ignition.msgs.Boolean', '--timeout', '5000',
            '--req', req]


class VisorGazebo:
    """Dibuja la fuente de cada corrida en el mundo vivo (``env.visor``).

    ``UAVEnv.reset`` llama a :meth:`al_reiniciar` con el entorno ya
    preparado (fuente sorteada, UAV estabilizado). El mundo esta PAUSADO en
    ese momento (lock-step): la entidad aparece en la siguiente iteracion del
    servidor y no avanza el reloj de simulacion.
    """

    def __init__(self, mundo: str, *, pluma: bool = True,
                 ejecutar: Callable[..., subprocess.CompletedProcess] = subprocess.run,
                 lanzar: Callable[..., subprocess.Popen] = subprocess.Popen,
                 directorio: Optional[Path] = None,
                 periodo: float = PERIODO_PLUMA,
                 modo_3d: bool = False):
        if periodo <= 0:
            raise ValueError('el periodo de la pluma debe ser > 0.')
        self.mundo = mundo
        self.pluma = pluma
        #: PROTOTIPO: capas tramadas a varias alturas en vez del humo.
        self.modo_3d = modo_3d and pluma
        #: Segundos de simulacion entre actualizaciones de la pluma.
        self.periodo = float(periodo)
        self._ejecutar = ejecutar
        self._lanzar = lanzar
        self._dir = (Path(directorio) if directorio is not None
                     else Path(tempfile.mkdtemp(prefix='tesis_visor_')))
        self._dir.mkdir(parents=True, exist_ok=True)
        self.creada = False
        self._ejes = None
        #: Instante (s de simulacion) de la ultima pluma enviada.
        self.t_ultima_pluma: Optional[float] = None
        #: Numero de la ultima version de la pluma creada en el mundo.
        self.version_pluma: Optional[int] = None
        self._en_vuelo: Optional[subprocess.Popen] = None

    def al_reiniciar(self, env) -> None:
        destino = None
        if self.pluma:
            self._ejes = ejes_pluma(env.dominio)
            self._mascara = mascara_obstaculos(env.escenario, env.dominio.altitud_vuelo,
                                               *self._ejes)
            if not self.modo_3d:
                # El humo termina donde la pluma empieza a verse.
                c = campo_pluma(env, *self._ejes)
                c[self._mascara] = 0.0
                d = inicio_pluma(c, env.sensor.sigma, *self._ejes, env.fuente)
                if d is not None:
                    destino = (d, env.dominio.altitud_vuelo - BAJO_ALTITUD)
        self.destino_humo = destino
        archivo = self._dir / 'fuente.sdf'
        archivo.write_text(sdf_fuente(env.dominio.altitud_vuelo, env.protocolo.delta,
                                      humo=not self.modo_3d, destino_humo=destino))
        if self.creada:
            self._llamar('remove', 'ignition.msgs.Entity',
                         f'name: "{NOMBRE_ENTIDAD}" type: MODEL')
        x, y = env.fuente
        self._llamar('create', 'ignition.msgs.EntityFactory',
                     peticion_crear(archivo, x, y,
                                    env.escenario.viento.direccion))
        self.creada = True
        if self.pluma:
            if self.modo_3d:
                n = int(round(PUNTO_3D_M / float(self._ejes[0][1] - self._ejes[0][0])))
                self._px_punto = n
                xs3 = self._ejes[0].reshape(-1, n).mean(axis=1)
                ys3 = self._ejes[1].reshape(-1, n).mean(axis=1)
                self._ejes_3d = (xs3, ys3)
                self._capas_3d = [(z, mascara_bajo_altura(env.escenario, z, xs3, ys3),
                                   patron_tramado(k, (len(xs3), len(ys3))))
                                  for k, z in enumerate(ALTURAS_CAPAS_3D)]
            crear, esconder = self._ordenes_pluma(env)
            for orden in (crear, esconder):
                if orden:
                    self._ejecutar(orden, capture_output=True, text=True, timeout=15)
            self.t_ultima_pluma = 0.0

    def al_tick(self, env, t_sim: float) -> None:
        """Lo llama ``UAVEnv._tick`` en cada iteracion del lazo de control.

        Recalcula la pluma cada ``self.periodo`` s de simulacion y la envia
        SIN esperar la respuesta (la corrida no se frena por dibujar). Si el
        envio anterior todavia no termino, se salta este turno: nunca se
        acumulan procesos.
        """
        if not self.pluma or self.t_ultima_pluma is None:
            return
        if t_sim - self.t_ultima_pluma < self.periodo:
            return
        if self._en_vuelo is not None and self._en_vuelo.poll() is None:
            return
        crear, esconder = self._ordenes_pluma(env)
        # Crear la nueva y, casi a la vez (DESFASE_ESCONDER despues), esconder
        # la vieja; un solo proceso que espera a las dos.
        orden = f'{shlex.join(crear)} &'
        if esconder:
            orden += f' sleep {DESFASE_ESCONDER:g}; {shlex.join(esconder)} &'
        self._en_vuelo = self._lanzar(
            ['bash', '-c', orden + ' wait'],
            stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
        self.t_ultima_pluma = t_sim

    def _ordenes_pluma(self, env) -> Tuple[List[str], Optional[List[str]]]:
        """Escribe la imagen y el SDF de la version nueva; devuelve las ordenes
        para crearla y para esconder la anterior (``None`` si no habia)."""
        import matplotlib
        matplotlib.use('Agg')
        import matplotlib.pyplot as plt

        xs, ys = self._ejes
        metros = float(xs[1] - xs[0])
        c = campo_pluma(env, xs, ys)
        c[self._mascara] = 0.0
        img = imagen_pluma(c, env.sensor.sigma, metros)
        anterior = self.version_pluma
        v = 0 if anterior is None else anterior + 1
        nombre = f'{PREFIJO_PLUMA}{v:05d}'
        png = self._dir / f'{nombre}.png'
        plt.imsave(png, img)
        z = env.dominio.altitud_vuelo - BAJO_ALTITUD + SALTO_Z_VERSIONES * (v % 2)
        capas = []
        if self.modo_3d:
            xs3, ys3 = self._ejes_3d
            X3, Y3 = np.meshgrid(xs3, ys3, indexing='ij')
            for k, (zc, mascara, umbrales) in enumerate(self._capas_3d):
                # Solo LEE: concentracion_en, nunca medir (ver campo_pluma).
                c3 = np.asarray(env.sensor.concentracion_en(
                    X3, Y3, zc, viento=env.serie_viento))
                c3[mascara] = 0.0
                png_k = self._dir / f'{nombre}_c{k}.png'
                plt.imsave(png_k, imagen_capa_3d(c3, env.sensor.sigma, umbrales,
                                                 self._px_punto))
                capas.append((png_k, zc - z))
        sdf = self._dir / f'{nombre}.sdf'
        sdf.write_text(sdf_pluma(nombre, png, env.dominio, z, capas))
        # Archivos de hace dos versiones: su entidad ya no existe.
        largo = len(PREFIJO_PLUMA)
        for viejo in self._dir.glob(f'{PREFIJO_PLUMA}*'):
            if int(viejo.stem[largo:largo + 5]) < v - 2:
                viejo.unlink()
        self.version_pluma = v
        crear = _servicio(f'/world/{self.mundo}/create', 'ignition.msgs.EntityFactory',
                          f'sdf_filename: "{sdf}" name: "{nombre}"')
        esconder = None if anterior is None else _servicio(
            f'/world/{self.mundo}/set_pose', 'ignition.msgs.Pose',
            f'name: "{PREFIJO_PLUMA}{anterior:05d}" position: {{z: {Z_ESCONDIDA:g}}}')
        return crear, esconder

    def _llamar(self, nombre: str, reqtype: str, req: str) -> None:
        r = self._ejecutar(_servicio(f'/world/{self.mundo}/{nombre}', reqtype, req),
                           capture_output=True, text=True, timeout=15)
        if r.returncode != 0 or 'data: true' not in r.stdout:
            # Visualizacion: avisar y seguir; la corrida no depende de esto.
            print(f'[visor] {nombre} fallo: {r.stdout.strip()} {r.stderr.strip()}')
