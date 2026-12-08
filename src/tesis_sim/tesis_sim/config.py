"""Carga y validacion del esquema de configuracion del benchmark.

La propuesta (seccion 4.4) compromete que todos los parametros del entorno y
del protocolo se especifiquen en archivos de configuracion, "evitando la
codificacion de valores directamente en el codigo fuente". Este modulo es el
unico punto por el que esos archivos entran al codigo.

Ademas de leer los YAML, valida invariantes que, de romperse, producirian
resultados experimentales invalidos en vez de un error visible. En particular:

* que ``Lx / delta`` y ``Ly / delta`` den una grilla entera (si no, la
  occupancy grid y la metrica de cobertura Ec. 8 quedan mal definidas);
* que la densidad real de obstaculos coincida con la declarada, ya que
  ``rho_obs`` se reporta en la tesis como caracterizacion del escenario;
* que ``Omega_free`` sea **conexo**, porque una region libre pero inalcanzable
  infla ``|C_free|`` y sesga a la baja la cobertura de muestreo de todos los
  algoritmos por igual, sin que el sesgo sea visible en los resultados.
"""

from __future__ import annotations

import dataclasses
import math
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import yaml

__all__ = [
    'ErrorDeConfiguracion',
    'Dominio',
    'UAV',
    'Simulacion',
    'EntornoComun',
    'Obstaculo',
    'Viento',
    'Fuente',
    'Dispersion',
    'Sensor',
    'Escenario',
    'Protocolo',
    'directorio_config',
    'cargar_entorno_comun',
    'cargar_escenario',
    'cargar_protocolo',
    'occupancy_grid',
    'componentes_conexas',
]

ESQUEMA_VERSION_SOPORTADA = 1


class ErrorDeConfiguracion(ValueError):
    """La configuracion es sintacticamente valida pero viola un invariante."""


# ---------------------------------------------------------------------------
# Localizacion de los archivos
# ---------------------------------------------------------------------------

def directorio_config() -> Path:
    """Devuelve el directorio de configuracion, instalado o de desarrollo.

    Prefiere la copia instalada en ``share/`` (que es la que se publica junto
    al paquete) y cae al arbol fuente cuando se trabaja sin ``colcon build``,
    de modo que los tests corran igual en ambos contextos.
    """
    try:
        from ament_index_python.packages import get_package_share_directory
        compartido = Path(get_package_share_directory('tesis_sim')) / 'config'
        if compartido.is_dir():
            return compartido
    except Exception:  # noqa: BLE001 - ament ausente fuera de un entorno ROS
        pass

    fuente = Path(__file__).resolve().parent.parent / 'config'
    if fuente.is_dir():
        return fuente
    raise ErrorDeConfiguracion(
        'No se encontro el directorio de configuracion de tesis_sim '
        '(ni instalado en share/ ni en el arbol fuente).')


def _leer_yaml(ruta: Path) -> dict:
    if not ruta.is_file():
        raise ErrorDeConfiguracion(f'No existe el archivo de configuracion: {ruta}')
    with ruta.open('r', encoding='utf-8') as fh:
        datos = yaml.safe_load(fh)
    if not isinstance(datos, dict):
        raise ErrorDeConfiguracion(f'{ruta} no contiene un mapeo YAML de nivel superior.')
    version = datos.get('esquema_version')
    if version != ESQUEMA_VERSION_SOPORTADA:
        raise ErrorDeConfiguracion(
            f'{ruta.name}: esquema_version={version!r}, se esperaba '
            f'{ESQUEMA_VERSION_SOPORTADA}.')
    return datos


def _resolver(nombre_o_ruta) -> Path:
    ruta = Path(nombre_o_ruta)
    return ruta if ruta.is_absolute() else directorio_config() / ruta


# ---------------------------------------------------------------------------
# Entorno comun
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Dominio:
    Lx: float
    Ly: float
    origen_gazebo: Tuple[float, float]
    altitud_vuelo: float
    delta: float
    frontera: str

    @property
    def n_celdas(self) -> Tuple[int, int]:
        """Dimensiones de la grilla (nx, ny)."""
        return (int(round(self.Lx / self.delta)), int(round(self.Ly / self.delta)))

    @property
    def limites_gazebo(self) -> Tuple[float, float, float, float]:
        """(x_min, x_max, y_min, y_max) de Omega en coordenadas de Gazebo."""
        x0, y0 = self.origen_gazebo
        return (x0, x0 + self.Lx, y0, y0 + self.Ly)

    #: Lado (m) del cuadrado alrededor de ``punto_despegue`` que debe quedar
    #: libre de obstaculos (de TODOS, tambien los sobrevolables).
    LADO_DESPEGUE_LIBRE = 6.0

    @property
    def punto_despegue(self) -> Tuple[float, float]:
        """Donde aparece el X3 en el SDF y donde despega en cada reset.

        >>> DESPEGUE <<<
        El X3 aparece en el aire con los motores apagados y, en un servidor
        NUEVO, cae hasta el suelo antes de que el controlador lo sostenga. Si
        eso pasaba sobre la celda de partida y la celda tenia un obstaculo
        sobrevolable, el UAV aterrizaba encima y quedaba inmovil todo el
        episodio. Por eso el despegue se hace SIEMPRE
        aqui, a 5 m del borde este, y recien con el UAV volando se lo lleva a
        la partida. ``Escenario.validar`` exige que este punto este despejado.
        """
        _, x_max, y_min, y_max = self.limites_gazebo
        return (x_max - 5.0, (y_min + y_max) / 2.0)

    def a_coordenadas_formales(self, p_gazebo: Sequence[float]) -> Tuple[float, float]:
        """Convierte p de coordenadas Gazebo a las de la formalizacion."""
        x0, y0 = self.origen_gazebo
        return (p_gazebo[0] - x0, p_gazebo[1] - y0)

    def distancia_fuera(self, p_gazebo: Sequence[float]) -> float:
        """Distancia (m) del punto al rectangulo Omega; 0 si esta dentro."""
        x_min, x_max, y_min, y_max = self.limites_gazebo
        dx = max(x_min - p_gazebo[0], 0.0, p_gazebo[0] - x_max)
        dy = max(y_min - p_gazebo[1], 0.0, p_gazebo[1] - y_max)
        return math.hypot(dx, dy)

    def contiene(self, p_gazebo: Sequence[float]) -> bool:
        x_min, x_max, y_min, y_max = self.limites_gazebo
        return x_min <= p_gazebo[0] <= x_max and y_min <= p_gazebo[1] <= y_max

    # -- grilla ------------------------------------------------------------
    # La discretizacion 30x30 es la que ven los algoritmos del Modulo 2: cada
    # una de las 8 acciones mueve UNA celda, en linea recta
    # o en diagonal, y la cobertura (Ec. 8) se mide en
    # celdas. Estas conversiones viven aca, y no en el entorno, porque son
    # geometria del dominio y se testean sin Gazebo.

    def centro_celda(self, i: int, j: int) -> Tuple[float, float]:
        """Centro de la celda ``(i, j)`` en coordenadas de Gazebo.

        Los waypoints del entorno son SIEMPRE centros de celda: asi la
        discretizacion que ve el algoritmo coincide con la que se vuela, y la
        cobertura no depende de donde exactamente dentro de la celda quedo el
        UAV.
        """
        x0, y0 = self.origen_gazebo
        return (x0 + (i + 0.5) * self.delta, y0 + (j + 0.5) * self.delta)

    def celda_de(self, p_gazebo: Sequence[float]) -> Tuple[int, int]:
        """Celda que contiene a ``p``, recortada a la grilla.

        El recorte importa: el UAV puede quedar unos centimetros fuera de Omega
        por el error del lazo de control, y sin recorte eso daria un indice
        fuera de rango justo en el borde, que es donde mas se trabaja.
        """
        x0, y0 = self.origen_gazebo
        nx, ny = self.n_celdas
        i = int(math.floor((p_gazebo[0] - x0) / self.delta))
        j = int(math.floor((p_gazebo[1] - y0) / self.delta))
        return (min(max(i, 0), nx - 1), min(max(j, 0), ny - 1))

    def celda_valida(self, i: int, j: int) -> bool:
        """True si ``(i, j)`` cae dentro de la grilla."""
        nx, ny = self.n_celdas
        return 0 <= i < nx and 0 <= j < ny

    def validar(self) -> None:
        if self.delta <= 0:
            raise ErrorDeConfiguracion('dominio.delta debe ser > 0.')
        for eje, largo in (('Lx', self.Lx), ('Ly', self.Ly)):
            razon = largo / self.delta
            if abs(razon - round(razon)) > 1e-9:
                raise ErrorDeConfiguracion(
                    f'dominio.{eje}={largo} no es multiplo entero de '
                    f'delta={self.delta}: la grilla y la metrica de cobertura '
                    f'(Ec. 8) quedarian mal definidas.')
        if self.altitud_vuelo <= 0:
            raise ErrorDeConfiguracion('dominio.altitud_vuelo debe ser > 0.')
        if self.frontera != 'logica':
            raise ErrorDeConfiguracion(
                f'dominio.frontera={self.frontera!r}: el diseño del benchmark '
                'asume frontera logica (clamp en el controlador, sin colision).')


@dataclass(frozen=True)
class Downwash:
    """Parametros del modelo de downwash. Ver ``tesis_sim/downwash.py``."""
    alfa: float
    masa: float
    radio_rotor: float
    n_rotores: int
    densidad_aire: float

    @property
    def velocidad_inducida(self) -> float:
        from .downwash import velocidad_inducida
        return velocidad_inducida(self.masa, self.radio_rotor,
                                  self.n_rotores, self.densidad_aire)

    def validar(self) -> None:
        if not 0.0 <= self.alfa <= 1.0:
            raise ErrorDeConfiguracion(
                f'uav.downwash.alfa={self.alfa} fuera de [0, 1]: es una '
                'fraccion de la concentracion que se pierde.')
        if min(self.masa, self.radio_rotor, self.densidad_aire) <= 0 \
                or self.n_rotores <= 0:
            raise ErrorDeConfiguracion(
                'uav.downwash: masa, radio_rotor, n_rotores y densidad_aire '
                'deben ser > 0.')


@dataclass(frozen=True)
class UAV:
    modelo: str
    topicos: Dict[str, str]
    requiere_enable: bool
    tiene_watchdog: bool
    velocidad_max_horizontal: float
    velocidad_max_vertical: float
    downwash: Optional[Downwash] = None

    def validar(self) -> None:
        if self.downwash is not None:
            self.downwash.validar()
        faltantes = {'enable', 'cmd_twist', 'odometria'} - set(self.topicos)
        if faltantes:
            raise ErrorDeConfiguracion(
                f'uav.topicos incompleto, faltan: {sorted(faltantes)}')
        if self.velocidad_max_horizontal <= 0 or self.velocidad_max_vertical <= 0:
            raise ErrorDeConfiguracion('uav: las velocidades maximas deben ser > 0.')


@dataclass(frozen=True)
class Simulacion:
    max_step_size: float
    rtf_objetivo: float
    headless_en_experimentos: bool
    reset_por_servicio_es_seguro: bool


@dataclass(frozen=True)
class EntornoComun:
    dominio: Dominio
    uav: UAV
    simulacion: Simulacion

    def validar(self) -> None:
        self.dominio.validar()
        self.uav.validar()


def cargar_entorno_comun(ruta='entorno_comun.yaml') -> EntornoComun:
    datos = _leer_yaml(_resolver(ruta))
    d = datos['dominio']
    u = datos['uav']
    s = datos['simulacion']
    entorno = EntornoComun(
        dominio=Dominio(
            Lx=float(d['Lx']),
            Ly=float(d['Ly']),
            origen_gazebo=tuple(float(v) for v in d['origen_gazebo']),
            altitud_vuelo=float(d['altitud_vuelo']),
            delta=float(d['delta']),
            frontera=str(d['frontera']),
        ),
        uav=UAV(
            modelo=str(u['modelo']),
            topicos={k: str(v) for k, v in u['topicos'].items()},
            requiere_enable=bool(u['requiere_enable']),
            tiene_watchdog=bool(u['tiene_watchdog']),
            velocidad_max_horizontal=float(u['velocidad_max_horizontal']),
            velocidad_max_vertical=float(u['velocidad_max_vertical']),
            downwash=(Downwash(
                alfa=float(u['downwash']['alfa']),
                masa=float(u['downwash']['masa']),
                radio_rotor=float(u['downwash']['radio_rotor']),
                n_rotores=int(u['downwash']['n_rotores']),
                densidad_aire=float(u['downwash']['densidad_aire']),
            ) if 'downwash' in u else None),
        ),
        simulacion=Simulacion(
            max_step_size=float(s['max_step_size']),
            rtf_objetivo=float(s['rtf_objetivo']),
            headless_en_experimentos=bool(s['headless_en_experimentos']),
            reset_por_servicio_es_seguro=bool(s['reset_por_servicio_es_seguro']),
        ),
    )
    entorno.validar()
    return entorno


# ---------------------------------------------------------------------------
# Escenario (mapa)
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class Obstaculo:
    tipo: str                       # 'caja' | 'cilindro'
    centro: Tuple[float, float]
    altura: float
    dim: Optional[Tuple[float, float]] = None   # solo caja
    radio: Optional[float] = None               # solo cilindro

    @property
    def area(self) -> float:
        """Area de la huella en planta, para el calculo de rho_obs."""
        if self.tipo == 'caja':
            return self.dim[0] * self.dim[1]
        return math.pi * self.radio ** 2

    @property
    def pose_z(self) -> float:
        """Centro geometrico en z para que el cuerpo se apoye en el suelo.

        El origen de un cuerpo SDF es su centro geometrico: un obstaculo de
        12 m dejado en z=0 quedaria medio enterrado.
        """
        return self.altura / 2.0

    def bloquea_navegacion(self, altitud_vuelo: float) -> bool:
        """True si el obstaculo obstruye al UAV EN SU PLANO DE VUELO.

        >>> DISTINCION ENTRE OBSTACULOS <<<
        Un obstaculo mas bajo que la altitud de vuelo NO obstruye nada: el UAV
        pasa por encima. Sigue existiendo fisicamente y sigue perturbando la
        pluma cerca del suelo, pero para la navegacion es aire libre.

        La distincion importa porque tres cantidades del benchmark se calculan
        sobre la ocupacion del plano de vuelo y quedarian mal si contaran
        obstaculos sobrevolables:

          - ``rho_obs``, que se REPORTA en la tesis como caracterizacion de la
            dificultad del escenario;
          - la conectividad de ``Omega_free``, que si se calcula de mas puede
            declarar inconexo un dominio que el UAV recorre sin problema;
          - ``|C_free|``, el denominador de la cobertura de muestreo (Ec. 8):
            contar celdas sobrevolables como ocupadas sesgaria la cobertura
            **al alza** para las seis estrategias por igual, en silencio.

        La comparacion es estricta: un obstaculo de exactamente la altitud de
        vuelo NO bloquea. Es el caso degenerado en que el UAV rozaria el techo
        del obstaculo, y admitirlo como libre es coherente con que la frontera
        del dominio tambien sea logica y no fisica.
        """
        return self.altura > altitud_vuelo

    def intersecta_celda(self, cx: float, cy: float, lado: float) -> bool:
        """True si la huella solapa la celda cuadrada centrada en (cx, cy).

        Criterio conservador (cualquier solape marca ocupado): para navegacion
        es preferible sobreestimar el obstaculo que subestimarlo.
        """
        mitad = lado / 2.0
        if self.tipo == 'caja':
            return (abs(cx - self.centro[0]) <= mitad + self.dim[0] / 2.0
                    and abs(cy - self.centro[1]) <= mitad + self.dim[1] / 2.0)
        # Cilindro: distancia del centro del circulo al rectangulo de la celda.
        dx = max(abs(cx - self.centro[0]) - mitad, 0.0)
        dy = max(abs(cy - self.centro[1]) - mitad, 0.0)
        return dx * dx + dy * dy <= self.radio ** 2

    def validar(self) -> None:
        if self.altura <= 0:
            raise ErrorDeConfiguracion(
                f'obstaculo en {self.centro} con altura {self.altura}: debe ser '
                '> 0. Un obstaculo de altura nula no existe ni para la '
                'navegacion ni para la pluma.')
        if self.tipo == 'caja':
            if self.dim is None or len(self.dim) != 2 or min(self.dim) <= 0:
                raise ErrorDeConfiguracion(f'obstaculo caja con dim invalida: {self.dim}')
        elif self.tipo == 'cilindro':
            if self.radio is None or self.radio <= 0:
                raise ErrorDeConfiguracion(
                    f'obstaculo cilindro con radio invalido: {self.radio}')
        else:
            raise ErrorDeConfiguracion(f'tipo de obstaculo desconocido: {self.tipo!r}')


@dataclass(frozen=True)
class Viento:
    modelo: str
    u: float
    direccion: float
    sigma_u: float
    sigma_direccion: float
    tau_correlacion: float
    aplicar_a_uav: bool
    # k del plugin WindEffects de Gazebo, en s^-1. La fuerza que aplica el
    # plugin es F = k*m*(v_viento - v_eslabon) — proporcional a la masa, medido
    # en Gazebo, de modo que k es el inverso de la constante de tiempo con
    # que el cuerpo relaja hacia la velocidad del viento. El criterio que fija
    # su valor esta documentado en config/mapa_1.yaml.
    k_arrastre_uav: float = 0.0

    def u_percentil(self, q: float) -> float:
        """Percentil ``q`` de la magnitud del viento, en forma cerrada.

        ``viento.py`` genera la magnitud con un Ornstein-Uhlenbeck sobre
        ``ln(u)`` calibrado para que ``E[u] = u`` y ``std[u] = sigma_u``: la
        distribucion estacionaria es LOG-NORMAL con
        ``s = sqrt(ln(1 + cv^2))`` y ``m = ln(u) - s^2/2``, ``cv = sigma_u/u``.
        Sin turbulencia devuelve ``u``.

        Existe para la cota de resolubilidad: el viento nominal no
        es el que manda, mandan las rafagas.
        """
        if not 0.0 < q < 1.0:
            raise ValueError(f'percentil fuera de (0, 1): {q}')
        if self.sigma_u == 0.0:
            return self.u
        from statistics import NormalDist
        cv = self.sigma_u / self.u
        s = math.sqrt(math.log(1.0 + cv * cv))
        m = math.log(self.u) - 0.5 * s * s
        return math.exp(m + s * NormalDist().inv_cdf(q))

    def validar(self) -> None:
        if self.modelo not in ('uniforme', 'rafagas', 'turbulento'):
            raise ErrorDeConfiguracion(f'viento.modelo desconocido: {self.modelo!r}')
        # La Ecuacion 7 tiene u en el denominador: C = Q / (2*pi*u*sy*sz).
        # Con u = 0 la concentracion diverge y el escenario no esta definido.
        if self.u <= 0:
            raise ErrorDeConfiguracion(
                'viento.u debe ser > 0: aparece en el denominador de la '
                'Ecuacion 7 y con u=0 el campo de concentracion diverge.')
        if self.modelo == 'uniforme' and (self.sigma_u or self.sigma_direccion):
            raise ErrorDeConfiguracion(
                'viento.modelo=uniforme es incompatible con turbulencia no nula.')
        # El proceso de Ornstein-Uhlenbeck que genera el viento (viento.py)
        # necesita un tiempo de correlacion positivo: con tau=0 degenera en
        # ruido blanco, el viento cambia por completo entre muestras y la serie
        # pasa a depender del paso de muestreo, que no es un parametro fisico.
        if (self.sigma_u or self.sigma_direccion) and self.tau_correlacion <= 0:
            raise ErrorDeConfiguracion(
                f'viento.turbulencia.tau_correlacion debe ser > 0 cuando hay '
                f'turbulencia (sigma_u={self.sigma_u}, '
                f'sigma_direccion={self.sigma_direccion}).')
        # Si el viento empuja al UAV, tiene que empujarlo con ALGO. Un k de cero
        # o negativo significa que `aplicar_a_uav: true` es letra muerta: el
        # escenario declararia una perturbacion que en los hechos no existe.
        if self.aplicar_a_uav and self.k_arrastre_uav <= 0:
            raise ErrorDeConfiguracion(
                f'viento.k_arrastre_uav debe ser > 0 cuando aplicar_a_uav es '
                f'true (vale {self.k_arrastre_uav}): con k<=0 el plugin '
                'WindEffects no ejerce fuerza alguna y el viento sobre el UAV '
                'seria una declaracion sin efecto.')


@dataclass(frozen=True)
class Fuente:
    posicion: str
    posicion_fija: Tuple[float, float]
    region_valida: Dict[str, Tuple[float, float]]
    altura: float
    #: Rechazar fuentes en celdas ocupadas por obstaculos BLOQUEANTES (los que
    #: el UAV no puede sobrevolar). Los sobrevolables NO se rechazan: una fuente
    #: dentro de una estructura baja (una casa, un galpon) es un caso admitido
    #:. Antes el campo se leia y no se usaba: el
    #: codigo rechazaba siempre los bloqueantes, que es lo que hace con True.
    rechazar_dentro_de_obstaculo: bool = True

    def validar(self, dominio: Dominio) -> None:
        if self.posicion not in ('aleatoria', 'fija'):
            raise ErrorDeConfiguracion(f'fuente.posicion invalida: {self.posicion!r}')
        if self.altura < 0:
            raise ErrorDeConfiguracion('fuente.altura no puede ser negativa.')
        # Con la fuente exactamente a la altitud de vuelo, el eje de la pluma
        # queda contenido en el plano de medicion: alli el termino vertical vale
        # 1 y la amplitud Q/(2*pi*u*sigma_y*sigma_z) diverge cuando sigma -> 0
        # cerca de la fuente. El barrido de calibracion lo midio:
        # C(x*)/c_ref pasa de ~1 a ~8.5e4 al llevar H de 0 a 10 m. No es un
        # detalle numerico: haria que el sensor saturara al azar segun a que
        # distancia caiga la primera muestra.
        if self.altura >= dominio.altitud_vuelo:
            raise ErrorDeConfiguracion(
                f'fuente.altura={self.altura} debe ser estrictamente menor que '
                f'dominio.altitud_vuelo={dominio.altitud_vuelo}: con la fuente '
                'en el plano de vuelo el campo de concentracion diverge sobre '
                'el eje de la pluma.')
        x_min, x_max, y_min, y_max = dominio.limites_gazebo
        rx = self.region_valida['x']
        ry = self.region_valida['y']
        if not (x_min <= rx[0] < rx[1] <= x_max and y_min <= ry[0] < ry[1] <= y_max):
            raise ErrorDeConfiguracion(
                f'fuente.region_valida {rx}x{ry} no esta contenida en Omega '
                f'({x_min},{x_max})x({y_min},{y_max}).')
        if self.posicion == 'fija' and not dominio.contiene(self.posicion_fija):
            raise ErrorDeConfiguracion(
                f'fuente.posicion_fija {self.posicion_fija} esta fuera de Omega.')


#: Metodos de sombra quimica implementados. ``estela_viento`` traza la sombra
#: hacia barlovento desde el punto de medicion (geometria advectiva); es el que
#: se adopto. Ver :mod:`tesis_sim.sombra`.
METODOS_SOMBRA: Tuple[str, ...] = ('estela_viento',)


@dataclass(frozen=True)
class Dispersion:
    Q: float
    sigma_y: Tuple[float, float]     # (a, b) de sigma(x) = a * x^b
    sigma_z: Tuple[float, float]
    c_minima: float
    reflexion_suelo: bool = True
    viento_no_estacionario: bool = False
    sombra_activa: bool = False
    sombra_metodo: str = 'estela_viento'
    sombra_atenuacion: float = 1.0
    #: Largo de la estela en anchos transversales del obstaculo. Sin un largo
    #: finito la sombra llegaria hasta el borde de Omega; las estelas reales se
    #: cierran por mezcla turbulenta en unos pocos anchos.
    sombra_longitud_estela: float = 6.0
    #: Cuanto sube el techo de la estela por metro recorrido aguas abajo
    #:. Solo tiene efecto sobre obstaculos SOBREVOLABLES: para los
    #: mas altos que la altitud de vuelo la estela ya alcanza al UAV desde el
    #: primer metro y este parametro es inerte. Ver sombra.py.
    sombra_expansion_vertical: float = 0.25

    def sigma(self, x: float) -> Tuple[float, float]:
        """Coeficientes de dispersion lateral y vertical a distancia x."""
        if x <= 0:
            return (0.0, 0.0)
        ay, by = self.sigma_y
        az, bz = self.sigma_z
        return (ay * x ** by, az * x ** bz)

    def validar(self) -> None:
        if self.Q <= 0:
            raise ErrorDeConfiguracion('dispersion.Q debe ser > 0.')
        for nombre, (a, b) in (('sigma_y', self.sigma_y), ('sigma_z', self.sigma_z)):
            if a <= 0 or b <= 0:
                raise ErrorDeConfiguracion(
                    f'dispersion.{nombre}: a y b deben ser > 0 para que '
                    'sigma(x) crezca de forma continua con la distancia.')
        if not 0.0 <= self.sombra_atenuacion <= 1.0:
            raise ErrorDeConfiguracion(
                'dispersion.sombra.atenuacion debe estar en [0, 1].')
        if self.sombra_metodo not in METODOS_SOMBRA:
            raise ErrorDeConfiguracion(
                f'dispersion.sombra.metodo desconocido: {self.sombra_metodo!r} '
                f'(esperado uno de {METODOS_SOMBRA}).')
        if self.sombra_activa and self.sombra_longitud_estela <= 0:
            raise ErrorDeConfiguracion(
                'dispersion.sombra.longitud_estela debe ser > 0: con 0 la '
                'estela no tendria extension y la sombra no existiria.')
        if self.sombra_expansion_vertical < 0:
            raise ErrorDeConfiguracion(
                'dispersion.sombra.expansion_vertical no puede ser negativa: '
                'la estela se ensancha aguas abajo por mezcla turbulenta, no '
                'se angosta.')


@dataclass(frozen=True)
class Sensor:
    modo_ruido: str
    sigma_n: float
    c_referencia: object
    punto_referencia_downwind: float
    f_s: float
    satura_en_cero: bool

    def validar(self) -> None:
        if self.modo_ruido not in ('relativo', 'absoluto'):
            raise ErrorDeConfiguracion(f'sensor.ruido.modo invalido: {self.modo_ruido!r}')
        if self.sigma_n < 0:
            raise ErrorDeConfiguracion('sensor.ruido.sigma_n no puede ser negativo.')
        if self.f_s <= 0:
            raise ErrorDeConfiguracion('sensor.f_s debe ser > 0.')


@dataclass(frozen=True)
class Escenario:
    id: int
    nombre: str
    descripcion: str
    mundo_sdf: str
    densidad_objetivo: float
    obstaculos: List[Obstaculo]
    viento: Viento
    fuente: Fuente
    dispersion: Dispersion
    sensor: Sensor

    def obstaculos_bloqueantes(self, dominio: Dominio) -> List['Obstaculo']:
        """Obstaculos que obstruyen el plano de vuelo. Ver ``bloquea_navegacion``."""
        return [o for o in self.obstaculos
                if o.bloquea_navegacion(dominio.altitud_vuelo)]

    def obstaculos_sobrevolables(self, dominio: Dominio) -> List['Obstaculo']:
        """Obstaculos mas bajos que la altitud de vuelo.

        No entran en ``rho_obs`` ni en ``Omega_free``, pero SI perturban la
        pluma: existen fisicamente en Gazebo y proyectan estela quimica cerca
        del suelo. Ver ``sombra.py``.
        """
        return [o for o in self.obstaculos
                if not o.bloquea_navegacion(dominio.altitud_vuelo)]

    def densidad_real(self, dominio: Dominio) -> float:
        """rho_obs = sum(area(O_i)) / (Lx * Ly), SOLO sobre los bloqueantes.

        rho_obs caracteriza cuanto estorba el escenario a la NAVEGACION, que es
        el sentido con que se reporta en la tesis y con que la propuesta ordena
        los tres mapas por dificultad. Un obstaculo que el UAV sobrevuela no
        estorba, asi que no cuenta: incluirlo inflaria la dificultad declarada
        sin que exista.
        """
        return (sum(o.area for o in self.obstaculos_bloqueantes(dominio))
                / (dominio.Lx * dominio.Ly))

    # Presupuesto de aceleracion del controlador, en m/s^2. Es el valor de
    # <maximumLinearAcceleration> que llevan los tres SDF de mapa en el plugin
    # MulticopterVelocityControl. Se declara aqui como constante porque es el
    # techo contra el que se valida k_arrastre_uav; si alguna vez se cambia en
    # los SDF hay que cambiarlo tambien aca, o la validacion mentiria.
    #
    # >>> 2,0 -> 4,0 m/s^2 <<<
    # Con 2,0 el X3 perdia el control en las rafagas del Mapa 3. Medido con
    # scripts/medir_autoridad.py (sostener un punto 120 s bajo EXACTAMENTE las
    # mismas rafagas, 3 escenarios): con 2,0 el UAV se desplazaba hasta 5,3 m y
    # pasaba hasta el 29 % del tiempo a mas de 1 m; de 3,0 en adelante los
    # resultados son IDENTICOS digito a digito (el limite deja de intervenir).
    # Se adopta 4,0 por margen: deja la rafaga p99 del Mapa 3 en el 42 % del
    # presupuesto (ver COTA_RAFAGA). 4 m/s^2 equivale a inclinarse ~22 grados,
    # plausible para un cuadricoptero de 1,5 kg.
    ACELERACION_MAX_CONTROLADOR = 4.0

    # Cota de resolubilidad ante RAFAGAS: el viento en su
    # percentil PERCENTIL_RAFAGA no puede consumir mas de FRACCION_RAFAGA del
    # presupuesto; el resto queda para maniobrar. La cota vieja miraba solo el
    # viento nominal y dejaba pasar el Mapa 3 con 2,0 m/s^2, donde la rafaga
    # p99 consumia el 85 %.
    PERCENTIL_RAFAGA = 0.99
    FRACCION_RAFAGA = 0.5

    def validar(self, dominio: Dominio, tolerancia_densidad: float = 0.01,
                uav: Optional['UAV'] = None) -> None:
        for obstaculo in self.obstaculos:
            obstaculo.validar()
            if not dominio.contiene(obstaculo.centro):
                raise ErrorDeConfiguracion(
                    f'obstaculo centrado en {obstaculo.centro} esta fuera de Omega.')
        # >>> OBSTACULOS SOBREVOLABLES <<<
        # Antes esto rechazaba todo obstaculo mas bajo que la altitud de vuelo,
        # con el argumento de que "seria sobrevolado y no generaria sombra
        # quimica". La segunda mitad del argumento era FALSA: un obstaculo bajo
        # si perturba la pluma, porque la pluma se emite a ras de suelo (H=0) y
        # su masa vive justamente abajo. Lo que no hace es estorbar la
        # navegacion.
        #
        # Los obstaculos sobrevolables se admiten a proposito, como objeto de
        # estudio: permiten separar dos efectos que hasta ahora venian
        # pegados —estorbar el vuelo y ensuciar la lectura— y observar el
        # segundo en aislamiento. Lo que se hace en cambio es EXCLUIRLOS de
        # rho_obs, de Omega_free y de |C_free| (ver densidad_real y
        # occupancy_grid), y hacer que la sombra quimica dependa de la altura
        # (ver sombra.py), que antes se ignoraba por completo.
        xd, yd = dominio.punto_despegue
        for obstaculo in self.obstaculos:
            if obstaculo.intersecta_celda(xd, yd, dominio.LADO_DESPEGUE_LIBRE):
                raise ErrorDeConfiguracion(
                    f'mapa {self.id}: el obstaculo en {obstaculo.centro} tapa el '
                    f'punto de despegue {(xd, yd)}. En un servidor nuevo el X3 cae '
                    'hasta el suelo antes de volar; encima de un obstaculo queda '
                    'inmovil.')
        self.viento.validar()
        # Auditoria: dispersion.viento_no_estacionario es DESCRIPTIVO. El
        # retardo advectivo lo activa el tipo de viento (una SerieViento con
        # turbulencia), no este campo. Se exige que coincidan para que nadie lo
        # cambie creyendo que apaga o enciende algo.
        if self.dispersion.viento_no_estacionario != (self.viento.modelo != 'uniforme'):
            raise ErrorDeConfiguracion(
                f'mapa {self.id}: dispersion.viento_no_estacionario='
                f'{self.dispersion.viento_no_estacionario} no coincide con '
                f'viento.modelo={self.viento.modelo!r}. El campo es descriptivo: '
                'lo que hace no estacionaria a la pluma es el modelo de viento.')
        self.fuente.validar(dominio)
        self.dispersion.validar()
        self.sensor.validar()

        # OJO: COTA NECESARIA DE RESOLUBILIDAD: el UAV debe poder volar CONTRA el
        # viento. El plugin WindEffects acelera al vehiculo con
        #     a_viento = k * |v_viento - v_uav|
        # y el peor caso es volar de frente al viento a velocidad maxima, donde
        # la velocidad relativa vale (u + velocidad_max_horizontal). Si esa
        # aceleracion iguala o supera el presupuesto del controlador, el UAV
        # simplemente NO PUEDE avanzar contra el viento y el escenario deja de
        # ser resoluble por CUALQUIER estrategia.
        #
        # Se valida porque el modo de falla es traicionero: no hay excepcion ni
        # error en Gazebo, el UAV solo deriva aguas abajo. En los resultados
        # apareceria como que las seis estrategias fracasan por igual — un piso
        # artificial que se leeria como "el escenario es dificil" en vez de "el
        # escenario es imposible", y que invalidaria la comparacion sin dejar
        # rastro.
        #
        # OJO: ES NECESARIA, NO SUFICIENTE, Y NO ES LA COTA QUE MUERDE PRIMERO.
        # Medido sobre el X3 en Gazebo (con el presupuesto de
        # entonces, 2,0 m/s^2): con los tres k adoptados la cota nominal se
        # cumplia con holgura (9%, 28% y 55% del presupuesto), y sin
        # embargo el seguimiento de velocidad ya esta muy degradado, porque
        # MulticopterVelocityControl es PROPORCIONAL y no tiene accion integral:
        # el viento le deja un error permanente. Comandando 2 m/s contra el
        # viento se obtuvo
        #     Mapa 1: -1.594 m/s   Mapa 2: -1.274 m/s   Mapa 3: -0.864 m/s
        # o sea el 80%, 64% y 43% de lo pedido. El vuelo a favor del viento en
        # cambio se excede (+2.000, +2.240, +2.546), con lo que aparece una
        # ANISOTROPIA favor/contra de 1.25x, 1.76x y 2.95x.
        #
        # No se valida esa degradacion aqui porque no se deduce de la
        # configuracion: depende de la planta y solo se conoce midiendo
        # (scripts/verificar_viento_uav.py). Es un dato que el Modulo 2 tiene que tener a la vista: las
        # acciones NO producen desplazamientos
        # iguales en todas las direcciones cuando hay viento.
        if uav is not None and self.viento.aplicar_a_uav:
            # Cota por rafagas. Reemplaza a la cota NOMINAL anterior
            # (k*(u + v_max) < a_max), que queda subsumida: sin
            # turbulencia el percentil vale u, y el tope es la mitad del
            # presupuesto en vez del presupuesto entero.
            u_rafaga = self.viento.u_percentil(self.PERCENTIL_RAFAGA)
            a_rafaga = self.viento.k_arrastre_uav * (
                u_rafaga + uav.velocidad_max_horizontal)
            tope = self.FRACCION_RAFAGA * self.ACELERACION_MAX_CONTROLADOR
            if a_rafaga > tope:
                raise ErrorDeConfiguracion(
                    f'mapa {self.id}: las rafagas vencen al controlador. La '
                    f'rafaga p{self.PERCENTIL_RAFAGA * 100:.0f} vale '
                    f'{u_rafaga:.2f} m/s y exige {a_rafaga:.3f} m/s^2, mas del '
                    f'{self.FRACCION_RAFAGA:.0%} del presupuesto '
                    f'({self.ACELERACION_MAX_CONTROLADOR} m/s^2). Durante esas '
                    'rafagas el UAV pierde autoridad y ninguna estrategia '
                    'controla su trayectoria.')

        real = self.densidad_real(dominio)
        if abs(real - self.densidad_objetivo) > tolerancia_densidad:
            raise ErrorDeConfiguracion(
                f'mapa {self.id}: densidad real rho_obs={real:.4f} difiere de la '
                f'declarada {self.densidad_objetivo:.4f} en mas de '
                f'{tolerancia_densidad:.4f}. rho_obs se reporta en la tesis '
                'como caracterizacion del escenario y debe ser exacta.')

        n_componentes, n_libres = componentes_conexas(self, dominio)
        if n_libres == 0:
            raise ErrorDeConfiguracion(f'mapa {self.id}: no queda ninguna celda libre.')
        if n_componentes > 1:
            raise ErrorDeConfiguracion(
                f'mapa {self.id}: Omega_free tiene {n_componentes} componentes '
                'inconexas. Las celdas inalcanzables inflan |C_free| y sesgan a '
                'la baja la cobertura de muestreo (Ec. 8) de todos los '
                'algoritmos sin que el sesgo sea visible en los resultados.')


def cargar_escenario(ruta, entorno: Optional[EntornoComun] = None) -> Escenario:
    """Carga y valida un mapa. ``entorno`` se carga por defecto si se omite."""
    datos = _leer_yaml(_resolver(ruta))
    entorno = entorno or cargar_entorno_comun()

    m = datos['mapa']
    obs_cfg = datos['obstaculos']
    v = datos['viento']
    turb = v.get('turbulencia', {})
    f = datos['fuente']
    d = datos['dispersion']
    sombra = d.get('sombra_por_obstaculos', {})
    s = datos['sensor']
    ruido = s['ruido']

    obstaculos = []
    for item in obs_cfg.get('lista') or []:
        obstaculos.append(Obstaculo(
            tipo=str(item['tipo']),
            centro=tuple(float(c) for c in item['centro']),
            altura=float(item['altura']),
            dim=tuple(float(x) for x in item['dim']) if 'dim' in item else None,
            radio=float(item['radio']) if 'radio' in item else None,
        ))

    escenario = Escenario(
        id=int(m['id']),
        nombre=str(m['nombre']),
        descripcion=str(m['descripcion']),
        mundo_sdf=str(m['mundo_sdf']),
        densidad_objetivo=float(obs_cfg['densidad_objetivo']),
        obstaculos=obstaculos,
        viento=Viento(
            modelo=str(v['modelo']),
            u=float(v['u']),
            direccion=float(v['direccion']),
            sigma_u=float(turb.get('sigma_u', 0.0)),
            sigma_direccion=float(turb.get('sigma_direccion', 0.0)),
            tau_correlacion=float(turb.get('tau_correlacion', 0.0)),
            aplicar_a_uav=bool(v['aplicar_a_uav']),
            k_arrastre_uav=float(v.get('k_arrastre_uav', 0.0)),
        ),
        fuente=Fuente(
            posicion=str(f['posicion']),
            posicion_fija=tuple(float(c) for c in f['posicion_fija']),
            region_valida={
                'x': tuple(float(c) for c in f['region_valida']['x']),
                'y': tuple(float(c) for c in f['region_valida']['y']),
            },
            altura=float(f['altura']),
            rechazar_dentro_de_obstaculo=bool(
                f.get('rechazar_dentro_de_obstaculo', True)),
        ),
        dispersion=Dispersion(
            Q=float(d['Q']),
            sigma_y=(float(d['sigma_y']['a']), float(d['sigma_y']['b'])),
            sigma_z=(float(d['sigma_z']['a']), float(d['sigma_z']['b'])),
            c_minima=float(d['c_minima']),
            reflexion_suelo=bool(d.get('reflexion_suelo', True)),
            viento_no_estacionario=bool(d.get('viento_no_estacionario', False)),
            sombra_activa=bool(sombra.get('activo', False)),
            sombra_metodo=str(sombra.get('metodo', 'estela_viento')),
            sombra_atenuacion=float(sombra.get('atenuacion', 1.0)),
            sombra_longitud_estela=float(sombra.get('longitud_estela', 6.0)),
            sombra_expansion_vertical=float(
                sombra.get('expansion_vertical', 0.25)),
        ),
        sensor=Sensor(
            modo_ruido=str(ruido['modo']),
            sigma_n=float(ruido['sigma_n']),
            c_referencia=ruido['c_referencia'],
            punto_referencia_downwind=float(ruido['punto_referencia_downwind']),
            f_s=float(s['f_s']),
            satura_en_cero=bool(s['satura_en_cero']),
        ),
    )
    # Se pasa el UAV para que corra tambien el invariante de resolubilidad
    # (k_arrastre_uav contra el presupuesto de aceleracion del controlador),
    # que cruza escenario con entorno_comun y por eso no cabe en Viento.validar.
    escenario.validar(entorno.dominio, uav=entorno.uav)
    return escenario


# ---------------------------------------------------------------------------
# Occupancy grid y conectividad de Omega_free
# ---------------------------------------------------------------------------

def occupancy_grid(escenario: Escenario, dominio: Dominio) -> np.ndarray:
    """Grilla booleana ``(nx, ny)``; True = celda ocupada por un obstaculo.

    Es la base de ``C_free`` en la metrica de cobertura de muestreo (Ec. 8).
    """
    nx, ny = dominio.n_celdas
    x0, y0 = dominio.origen_gazebo
    delta = dominio.delta

    # Solo los obstaculos que BLOQUEAN el plano de vuelo. Los sobrevolables son
    # aire libre para el UAV; contarlos aqui sesgaria |C_free| y por lo tanto la
    # cobertura de muestreo (Ec. 8). Ver Obstaculo.bloquea_navegacion.
    bloqueantes = escenario.obstaculos_bloqueantes(dominio)

    ocupada = np.zeros((nx, ny), dtype=bool)
    centros_x = x0 + (np.arange(nx) + 0.5) * delta
    centros_y = y0 + (np.arange(ny) + 0.5) * delta
    for i, cx in enumerate(centros_x):
        for j, cy in enumerate(centros_y):
            for obstaculo in bloqueantes:
                if obstaculo.intersecta_celda(cx, cy, delta):
                    ocupada[i, j] = True
                    break
    return ocupada


def componentes_conexas(escenario: Escenario, dominio: Dominio) -> Tuple[int, int]:
    """Cuenta componentes conexas de ``Omega_free`` y celdas libres totales.

    Conectividad de 4 vecinos. Con las 8 acciones sigue siendo la
    correcta: las diagonales no cortan esquinas, asi que 4-conexo implica
    alcanzable, y es la condicion mas exigente de las dos.
    """
    ocupada = occupancy_grid(escenario, dominio)
    libre = ~ocupada
    nx, ny = libre.shape
    visitada = np.zeros_like(libre)
    componentes = 0

    for i0 in range(nx):
        for j0 in range(ny):
            if not libre[i0, j0] or visitada[i0, j0]:
                continue
            componentes += 1
            pila = [(i0, j0)]
            visitada[i0, j0] = True
            while pila:
                i, j = pila.pop()
                for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
                    ni, nj = i + di, j + dj
                    if 0 <= ni < nx and 0 <= nj < ny:
                        if libre[ni, nj] and not visitada[ni, nj]:
                            visitada[ni, nj] = True
                            pila.append((ni, nj))
    return componentes, int(libre.sum())


# ---------------------------------------------------------------------------
# Protocolo
# ---------------------------------------------------------------------------

@dataclass(frozen=True)
class EstrategiaCfg:
    id: str
    nombre: str
    usa_sensor: bool
    familia: Optional[str] = None
    es_referencia_estado_del_arte: bool = False
    #: Parametros propios de la estrategia (bloque ``parametros`` del YAML).
    #: Se guardan como tupla de pares para que la dataclass siga siendo
    #: inmutable y hasheable; usar :attr:`params` para leerlos.
    parametros: Tuple[Tuple[str, object], ...] = ()

    @property
    def params(self) -> Dict[str, object]:
        return dict(self.parametros)


@dataclass(frozen=True)
class Protocolo:
    delta: float
    t_max: float
    muestras_max: int
    reps_piloto: int
    reps_formal: int
    multiplicadores_ruido: Tuple[float, ...]
    ruido_solo_con_sensor: bool
    estrategias: Tuple[EstrategiaCfg, ...]
    mapas: Tuple[str, ...]
    semilla_maestra: int
    directorio_resultados: str
    guardar_trayectoria: bool
    guardar_mediciones: bool
    formato: str
    #: Sub-experimento de downwash: multiplicadores de ruido en que se corre.
    #: Vacio = sub-experimento inactivo.
    downwash_niveles: Tuple[float, ...] = ()
    downwash_solo_con_sensor: bool = True
    #: Distancia minima entre la pose inicial del UAV y la fuente (m).
    distancia_minima_inicio: float = 0.0
    #: Radios (m) > delta para la sensibilidad a posteriori.
    delta_sensibilidad: Tuple[float, ...] = ()
    #: El entorno corta la corrida al entrar en delta (restriccion (ii) de la
    #: Ec. 2). NO se lee del YAML: solo lo apaga el experimento adicional sin
    #: corte, via :meth:`sin_corte`.
    corte_al_llegar: bool = True

    def estrategia(self, id_estrategia: str) -> EstrategiaCfg:
        """La configuracion de una estrategia por su id."""
        for e in self.estrategias:
            if e.id == id_estrategia:
                return e
        raise KeyError(
            f'estrategia desconocida: {id_estrategia!r}. Declaradas: '
            f'{[e.id for e in self.estrategias]}')

    def con_t_max(self, t_max: float) -> 'Protocolo':
        """Copia del protocolo con otro presupuesto de tiempo (estudio de t_max).

        ``muestras_max`` se escala en la misma proporcion para conservar
        ``muestras_max = t_max * f_s``. Solo para el estudio de
        t_max: la matriz formal usa el t_max del YAML.
        """
        if t_max <= 0:
            raise ErrorDeConfiguracion(f't_max={t_max} debe ser > 0.')
        return dataclasses.replace(
            self, t_max=float(t_max),
            muestras_max=round(self.muestras_max * t_max / self.t_max))

    def sin_corte(self) -> 'Protocolo':
        """Copia del protocolo en que el entorno NO corta al entrar en delta.

        Solo para el experimento adicional sin corte: la corrida
        sigue hasta t_max y muestra que concluye la estrategia por si sola. El
        exito por alcance se recalcula a posteriori con ``d_min <= delta``.
        """
        return dataclasses.replace(self, corte_al_llegar=False)

    def total_corridas_downwash(self, fase: str = 'formal') -> int:
        """Corridas del sub-experimento de downwash."""
        reps = self.reps_formal if fase == 'formal' else self.reps_piloto
        estrategias = [e for e in self.estrategias
                       if e.usa_sensor or not self.downwash_solo_con_sensor]
        return len(estrategias) * len(self.mapas) * len(self.downwash_niveles) * reps

    def niveles_para(self, estrategia: EstrategiaCfg) -> Tuple[int, ...]:
        """Indices de nivel de ruido que corresponden a una estrategia.

        Las estrategias tradicionales no leen el sensor quimico: su desempeño
        es invariante al ruido por construccion, asi que solo se ejecutan en el
        nivel nominal. Ejecutarlas en todos los niveles triplicaria su costo de
        computo sin aportar informacion.
        """
        if self.ruido_solo_con_sensor and not estrategia.usa_sensor:
            return (0,)
        return tuple(range(len(self.multiplicadores_ruido)))

    def total_corridas(self, fase: str = 'formal') -> int:
        """Numero de corridas de la matriz experimental completa."""
        reps = self.reps_formal if fase == 'formal' else self.reps_piloto
        return sum(
            len(self.mapas) * len(self.niveles_para(e)) * reps
            for e in self.estrategias
        )

    def validar(self, dominio: Dominio) -> None:
        if self.delta <= dominio.delta:
            raise ErrorDeConfiguracion(
                f'convergencia.delta={self.delta} debe ser mayor que el lado de '
                f'celda ({dominio.delta}) para que la convergencia sea '
                'alcanzable con la discretizacion de la grilla.')
        if self.distancia_minima_inicio <= self.delta:
            raise ErrorDeConfiguracion(
                f'inicio.distancia_minima_fuente={self.distancia_minima_inicio} '
                f'debe ser mayor que delta={self.delta}: si no, una corrida '
                'puede empezar ya dentro del radio de exito.')
        if self.t_max <= 0 or self.muestras_max <= 0:
            raise ErrorDeConfiguracion('convergencia: t_max y muestras_max deben ser > 0.')
        for nivel in self.downwash_niveles:
            if nivel not in self.multiplicadores_ruido:
                raise ErrorDeConfiguracion(
                    f'subexperimentos.downwash.niveles_ruido: {nivel} no es uno '
                    f'de los niveles del protocolo {self.multiplicadores_ruido}; '
                    'sin su gemela en la matriz principal no hay pareo.')
        if self.reps_formal < 30:
            raise ErrorDeConfiguracion(
                f'repeticiones.formal={self.reps_formal}: la propuesta compromete '
                'un minimo de 30 repeticiones por algoritmo y escenario.')
        if not self.multiplicadores_ruido:
            raise ErrorDeConfiguracion('niveles_ruido.multiplicadores no puede estar vacio.')
        if self.multiplicadores_ruido[0] != 1.0:
            raise ErrorDeConfiguracion(
                'niveles_ruido.multiplicadores[0] debe ser 1.0 (nivel nominal del '
                'escenario): es el nivel de referencia contra el que se mide la '
                'degradacion relativa de la tasa de exito.')
        if list(self.multiplicadores_ruido) != sorted(self.multiplicadores_ruido):
            raise ErrorDeConfiguracion(
                'niveles_ruido.multiplicadores debe estar en orden creciente.')
        ids = [e.id for e in self.estrategias]
        if len(ids) != len(set(ids)):
            raise ErrorDeConfiguracion(f'ids de estrategia duplicados: {ids}')
        for r in self.delta_sensibilidad:
            if r <= self.delta:
                raise ErrorDeConfiguracion(
                    f'convergencia.delta_sensibilidad: {r} <= delta={self.delta}. '
                    'La corrida termina al entrar en delta: un radio menor no '
                    'se puede evaluar a posteriori.')
        if list(self.delta_sensibilidad) != sorted(set(self.delta_sensibilidad)):
            raise ErrorDeConfiguracion(
                'convergencia.delta_sensibilidad debe ser creciente y sin repetidos.')
        # Auditoria: el runner guarda SIEMPRE las series (Registro). Estos
        # campos son descriptivos; poner False no tendria efecto, asi que se
        # rechaza en vez de ignorarlo en silencio.
        if not (self.guardar_trayectoria and self.guardar_mediciones):
            raise ErrorDeConfiguracion(
                'registro.guardar_trayectoria y guardar_mediciones deben ser true: '
                'el runner guarda siempre las series completas (reproducibilidad).')
        if self.formato not in ('csv_npz',):
            raise ErrorDeConfiguracion(f'registro.formato invalido: {self.formato!r}')


def cargar_protocolo(ruta='protocolo.yaml',
                     entorno: Optional[EntornoComun] = None) -> Protocolo:
    datos = _leer_yaml(_resolver(ruta))
    entorno = entorno or cargar_entorno_comun()

    conv = datos['convergencia']
    reps = datos['repeticiones']
    ruido = datos['niveles_ruido']
    estr = datos['estrategias']
    sem = datos['semillas']
    reg = datos['registro']
    dw = (datos.get('subexperimentos') or {}).get('downwash') or {}

    estrategias = []
    for grupo in ('tradicionales', 'inteligentes'):
        for item in estr.get(grupo) or []:
            estrategias.append(EstrategiaCfg(
                id=str(item['id']),
                nombre=str(item['nombre']),
                usa_sensor=bool(item['usa_sensor']),
                familia=item.get('familia'),
                es_referencia_estado_del_arte=bool(
                    item.get('es_referencia_estado_del_arte', False)),
                parametros=tuple(sorted((item.get('parametros') or {}).items())),
            ))

    protocolo = Protocolo(
        delta=float(conv['delta']),
        t_max=float(conv['t_max']),
        distancia_minima_inicio=float(datos['inicio']['distancia_minima_fuente']),
        delta_sensibilidad=tuple(
            float(x) for x in conv.get('delta_sensibilidad') or ()),
        muestras_max=int(conv['muestras_max']),
        reps_piloto=int(reps['piloto']),
        reps_formal=int(reps['formal']),
        multiplicadores_ruido=tuple(float(x) for x in ruido['multiplicadores']),
        ruido_solo_con_sensor=bool(ruido['aplicar_solo_a_estrategias_con_sensor']),
        estrategias=tuple(estrategias),
        mapas=tuple(str(m) for m in datos['mapas']),
        semilla_maestra=int(sem['maestra']),
        directorio_resultados=str(reg['directorio']),
        guardar_trayectoria=bool(reg['guardar_trayectoria']),
        guardar_mediciones=bool(reg['guardar_mediciones']),
        formato=str(reg['formato']),
        downwash_niveles=(tuple(float(x) for x in dw['niveles_ruido'])
                          if dw.get('activo', False) else ()),
        downwash_solo_con_sensor=bool(dw.get('solo_estrategias_con_sensor', True)),
    )
    protocolo.validar(entorno.dominio)
    return protocolo
