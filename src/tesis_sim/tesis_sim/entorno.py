"""``UAVEnv``: el envoltorio que conecta el Modulo 1 con el Modulo 2.

Que es y que NO es
------------------
`UAVEnv` **no es** uno de los tres subcomponentes formales del Modulo 1 (UAV,
dispersion, sensor). Es la interfaz que los junta y se la ofrece a los
algoritmos como un entorno de decision secuencial: `reset()`, `step(accion)`.

Todo lo que aqui se decide condiciona por igual a las seis estrategias, asi que
cualquier asimetria que se cuele aca se convierte en un sesgo comun que ninguna
declara. Por eso las decisiones de abajo estan justificadas con mediciones y no
con intuiciones.

Las cuatro decisiones que lo definen
------------------------------------
1. **Un paso es un DESPLAZAMIENTO, no una duracion.**
   Se midio que el movimiento del UAV es anisotropo bajo viento: con el
   mismo comando de 2 m/s el X3 avanza a 2,55 m/s a favor y a 0,86 m/s en contra
   (Mapa 3), una razon de 2,95x. Si `step()` se definiera como "comandar
   velocidad durante dt", las acciones {N,S,E,O} producirian desplazamientos
   distintos segun la direccion del viento, y un agente sobre grilla —que las
   supone simetricas— quedaria sistematicamente equivocado.
   Aqui un paso lleva al UAV **al centro de la celda contigua**, y lo que varia
   es el TIEMPO que cuesta. Esa diferencia de costo es fisica real y la recogen
   las metricas (tiempo de localizacion, longitud de trayectoria).

2. **Control en LAZO CERRADO de posicion.**
   `MulticopterVelocityControl` es proporcional sin accion integral: el viento le
   deja error permanente y comandar velocidad cero no sostiene ni la posicion ni
   la altitud. Una prueba 2x2 lo cuantifico sobre la misma ruta:
   2,1 m de desvio en lazo cerrado contra 9,1 m en lazo abierto, donde ademas el
   UAV termina a 24-40 m de cada waypoint. No es una mejora: es lo que hace
   utilizable al entorno.

3. **`reset()` teletransporta, no reinicia el mundo.**
   El servicio `WorldControl reset` deja al controlador de velocidad sin
   responder a comandos (verificado con un
   experimento controlado: 0,00 m de desplazamiento despues del reset). Se usa
   `set_pose`, que si funciona y deja al controlador intacto (verificado: error
   de 0,13 m en el teletransporte y 10,64 m de desplazamiento despues).

4. **El entorno POSEE la serie de viento y la avanza.**
   Quedaba abierto quien lo hacia. La respuesta es `UAVEnv`, porque es
   el unico componente que ve a los dos consumidores del viento —la pluma que
   lee el sensor y el empuje fisico sobre el X3— y el unico que conoce el tiempo
   de simulacion transcurrido. Avanza la serie contra el reloj de SIMULACION y
   publica el viento instantaneo en el topico del mundo, de modo que el UAV
   siente exactamente la realizacion que dobla la pluma.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field
from enum import IntEnum
from typing import Dict, List, Optional, Tuple

import numpy as np

from .config import (
    Dominio,
    EntornoComun,
    Escenario,
    Protocolo,
    occupancy_grid,
)
from .semillas import ClaveCorrida, SemillasCorrida, derivar
from .sensor import SensorQuimico
from .viento import SerieViento, VientoInstantaneo, horizonte_advectivo

__all__ = [
    'Accion',
    'CARDINALES',
    'Observacion',
    'ResultadoPaso',
    'UAVEnv',
]


class Accion(IntEnum):
    """Acciones del agente. Mueven UNA celda de la grilla, en 8 direcciones.

    Al principio eran las cuatro cardinales que fija la propuesta. Primero
    se agregaron las diagonales para el DQN (Byun y Nam 2022, ec. 2) y luego
    se dieron a TODAS las estrategias (decision del autor): con el
    DQN en 8 y el resto en 4, una diferencia de rendimiento no se podria
    atribuir al algoritmo. Es una desviacion declarada de la propuesta.

    Las diagonales van al final para que los valores 0-3 no cambien. Una
    diagonal recorre sqrt(2) celdas y cuesta mas tiempo; eso lo recogen las
    metricas fisicas (tiempo y longitud), no el numero de pasos, que no es una
    metrica del benchmark. No puede cortar la esquina de un obstaculo.

    Deliberadamente NO hay accion de "quedarse quieto": se midio que
    sostener posicion bajo viento no es gratis (el UAV deriva 0,20/0,49/0,84
    m/s segun el mapa si no se lo corrige), de modo que "quieto" seria una
    accion con costo escondido.
    """

    NORTE = 0
    SUR = 1
    ESTE = 2
    OESTE = 3
    NORESTE = 4
    NOROESTE = 5
    SURESTE = 6
    SUROESTE = 7

    @property
    def desplazamiento(self) -> Tuple[int, int]:
        """Delta ``(di, dj)`` en celdas. +y es NORTE, +x es ESTE (marco Gazebo)."""
        return _DESPLAZAMIENTOS[self]

    @property
    def es_diagonal(self) -> bool:
        return self.value >= 4


_DESPLAZAMIENTOS = {
    Accion.NORTE: (0, 1),
    Accion.SUR: (0, -1),
    Accion.ESTE: (1, 0),
    Accion.OESTE: (-1, 0),
    Accion.NORESTE: (1, 1),
    Accion.NOROESTE: (-1, 1),
    Accion.SURESTE: (1, -1),
    Accion.SUROESTE: (-1, -1),
}

#: Las cuatro acciones de la propuesta original, en su orden. Hoy
#: todas las estrategias usan las ocho; esto queda para los tests y para
#: los patrones que por diseño solo van en lineas rectas (espiral).
CARDINALES: Tuple[Accion, ...] = (Accion.NORTE, Accion.SUR, Accion.ESTE,
                                  Accion.OESTE)


@dataclass(frozen=True)
class Observacion:
    """Lo que el agente ve tras un paso."""

    #: Posicion del UAV en coordenadas de Gazebo.
    posicion: Tuple[float, float, float]
    #: Celda de la grilla 30x30 que ocupa.
    celda: Tuple[int, int]
    #: Lectura del sensor quimico, z_t = C(p_t) + eps_t.
    lectura: float
    #: Viento instantaneo. Se entrega porque el rastreo de pluma inspirado en
    #: polillas necesita la direccion para el *surge upwind*: es el equivalente
    #: del anemometro que lleva un UAV real. Declararlo aqui evita que cada
    #: estrategia lo estime a su manera y con ello introduzca una asimetria.
    #: ``None`` solo cuando la estrategia no usa el sensor (ver
    #: :func:`tesis_sim.estrategia.filtrar_observacion`).
    viento: Optional[VientoInstantaneo]
    #: Tiempo de simulacion transcurrido DESDE EL INICIO DE LA CORRIDA.
    t: float
    #: Muestras ``(t, z)`` que el sensor tomo a f_s DURANTE el tramo que acaba
    #: de terminar (~15-20 por paso a 10 Hz; mediana ~17 en la formal). Decision del 2026-09-29: con solo
    #: ``lectura`` el parametro f_s no afectaria a ningun algoritmo, y cada uno
    #: veria un ruido efectivo mayor que el que el sensor realmente permite.
    #: Cada estrategia decide como usarlas (promedio, maximo, verosimilitud).
    muestras: Tuple[Tuple[float, float], ...] = ()


@dataclass
class ResultadoPaso:
    """Resultado de ``step``. Forma tipo Gym, sin depender de Gym."""

    observacion: Observacion
    #: La corrida termino con exito: el UAV entro en el radio de convergencia.
    terminado: bool
    #: La corrida se corto por presupuesto agotado, sin exito.
    truncado: bool
    info: Dict[str, object] = field(default_factory=dict)


# ---------------------------------------------------------------------------
# Entorno
# ---------------------------------------------------------------------------

class UAVEnv:
    """Entorno de decision secuencial sobre el Modulo 1.

    Args:
        escenario: mapa cargado (``cargar_escenario``).
        comun: configuracion invariante (``cargar_entorno_comun``).
        protocolo: presupuestos y convergencia (``cargar_protocolo``).
        piloto: quien mueve el UAV de verdad. Ver :mod:`tesis_sim.piloto`.
            Se inyecta para que toda la logica de esta clase se pueda testear
            sin levantar Gazebo.
        multiplicador_ruido: nivel de ruido del protocolo (1,0 / 2,5 / 5,0).
        aplicar_sombra: pasa al sensor; permite aislar en el analisis el efecto
            de la sombra quimica del de navegar entre obstaculos.
        aplicar_downwash: activa la atenuacion por la estela de los rotores
            (:mod:`tesis_sim.downwash`). Solo en el sub-experimento de
            downwash; el experimento principal corre sin ella.
    """

    def __init__(self,
                 escenario: Escenario,
                 comun: EntornoComun,
                 protocolo: Protocolo,
                 piloto,
                 *,
                 multiplicador_ruido: float = 1.0,
                 aplicar_sombra: bool = True,
                 aplicar_downwash: bool = False):
        if aplicar_downwash and comun.uav.downwash is None:
            raise ValueError(
                'aplicar_downwash=True pero entorno_comun.yaml no declara '
                'uav.downwash.')
        self.escenario = escenario
        self.comun = comun
        self.protocolo = protocolo
        self.piloto = piloto
        self.multiplicador_ruido = float(multiplicador_ruido)
        self.aplicar_sombra = aplicar_sombra
        self.aplicar_downwash = aplicar_downwash

        self.dominio: Dominio = comun.dominio
        #: Celdas ocupadas por obstaculos BLOQUEANTES. Los sobrevolables no
        #: entran: el UAV pasa por encima. Ver Obstaculo.bloquea_navegacion.
        self.ocupada: np.ndarray = occupancy_grid(escenario, self.dominio)

        # Estado de corrida. Todo esto se rehace en cada reset().
        self.semillas: Optional[SemillasCorrida] = None
        self.fuente: Optional[Tuple[float, float]] = None
        self.sensor: Optional[SensorQuimico] = None
        self.serie_viento: Optional[SerieViento] = None
        self._t0: float = 0.0
        self._t_sim: float = 0.0
        self._pasos: int = 0
        self.trayectoria: List[Tuple[float, float, float, float]] = []
        self.mediciones: List[Tuple[float, float]] = []
        self._proxima_muestra: float = 0.0
        self.ultimo_reset_estable: Optional[bool] = None
        #: Velocidad horizontal del UAV, estimada por diferencias sobre la
        #: trayectoria. La necesita el downwash.
        self._velocidad_uav: Tuple[float, float] = (0.0, 0.0)
        #: Visualizacion opcional (:class:`tesis_sim.visualizacion.VisorGazebo`).
        #: ``None`` en E6: solo la activa ``correr_corrida_e6.py --visual``.
        self.visor = None

    # -- utilidades del escenario -------------------------------------------

    @property
    def periodo_muestreo(self) -> float:
        """1 / f_s. El sensor muestrea a esta tasa DURANTE el vuelo, no solo al
        llegar: la trayectoria y las mediciones que se registran son las que
        pide el protocolo (``guardar_trayectoria`` / ``guardar_mediciones``) y
        las que alimentan la metrica de cobertura."""
        return 1.0 / self.escenario.sensor.f_s

    def celda_libre(self, i: int, j: int) -> bool:
        return self.dominio.celda_valida(i, j) and not bool(self.ocupada[i, j])

    def _celdas_libres(self) -> List[Tuple[int, int]]:
        nx, ny = self.dominio.n_celdas
        return [(i, j) for i in range(nx) for j in range(ny)
                if not self.ocupada[i, j]]

    # -- sorteo de la instancia ---------------------------------------------

    def _sortear_fuente(self, rng) -> Tuple[float, float]:
        """Posicion de la fuente dentro de la region valida y en Omega_free.

        La region valida es el tercio de barlovento: si la fuente se sorteara a
        sotavento, el contaminante saldria del dominio y la busqueda seria
        trivial o imposible.

        Con ``fuente.rechazar_dentro_de_obstaculo`` (por defecto, y en los tres
        mapas) se rechazan las celdas ocupadas por obstaculos BLOQUEANTES: alli
        el UAV no puede llegar. Dentro de un obstaculo SOBREVOLABLE la fuente si
        puede caer (0 / 6 / 13 de 90 instancias formales en los mapas 1/2/3):
        es una fuente dentro de una estructura baja, que el UAV sobrevuela
       . OJO: No cambiar esta regla: cambiaria la
        instancia que genera cada semilla y la formal dejaria de reproducirse.
        """
        region = self.escenario.fuente.region_valida
        if self.escenario.fuente.posicion == 'fija':
            return tuple(float(c) for c in self.escenario.fuente.posicion_fija)

        # Rechazo: la fuente no puede caer dentro de un obstaculo BLOQUEANTE.
        # Se acota el numero de intentos para que un YAML mal puesto falle
        # rapido y con un mensaje claro, en vez de colgar el experimento.
        for _ in range(1000):
            x = float(rng.uniform(*region['x']))
            y = float(rng.uniform(*region['y']))
            if not self.escenario.fuente.rechazar_dentro_de_obstaculo:
                if self.dominio.contiene((x, y)):
                    return (x, y)
            elif self._punto_libre(x, y):
                return (x, y)
        raise RuntimeError(
            f'mapa {self.escenario.id}: no se encontro posicion de fuente libre '
            f'en la region valida {region} tras 1000 intentos. Revisar que la '
            'region no este cubierta de obstaculos.')

    def _punto_libre(self, x: float, y: float) -> bool:
        if not self.dominio.contiene((x, y)):
            return False
        i, j = self.dominio.celda_de((x, y))
        return not bool(self.ocupada[i, j])

    def _sortear_celda_inicial(self, rng) -> Tuple[int, int]:
        """Celda de despegue: uniforme entre las libres a >= d_min de la fuente.

        Un UAV real no despega al lado de la fuga que busca (decision del
        2026-09-29). Se FILTRA y despues se sortea una sola vez, en vez de
        re-sortear hasta cumplir: asi el flujo ``pose_inicial`` consume siempre
        un unico numero, y la instancia no depende de cuantos rechazos hubo.
        """
        d_min = self.protocolo.distancia_minima_inicio
        candidatas = [c for c in self._celdas_libres()
                      if math.dist(self.dominio.centro_celda(*c), self.fuente)
                      >= d_min]
        if not candidatas:
            raise RuntimeError(
                f'mapa {self.escenario.id}: ninguna celda libre queda a '
                f'>= {d_min} m de la fuente {self.fuente}.')
        return candidatas[int(rng.integers(len(candidatas)))]

    # -- ciclo de vida -------------------------------------------------------

    #: Metros fuera de Omega a partir de los cuales se corta el episodio como
    #: falla de planta. Valor decidido por el autor: holgado
    #: sobre cualquier desvio normal (el borde se respeta a nivel de celda) y
    #: muy por debajo de las fugas observadas (167 m y 359 m).
    GEOCERCA = 20.0

    def reset(self, clave: ClaveCorrida) -> Observacion:
        """Prepara una corrida nueva y devuelve la primera observacion.

        OJO: NO usa el servicio ``WorldControl reset``: deja al controlador de
        velocidad sin responder a comandos.
        Se teletransporta el UAV con ``set_pose``, que si funciona.

        El orden importa: primero se sortea la fuente, porque de ella depende la
        escala del ruido del sensor.
        """
        self.semillas = derivar(self.protocolo.semilla_maestra, clave)

        self.fuente = self._sortear_fuente(self.semillas.rng('fuente'))
        self.sensor = SensorQuimico(
            self.escenario, self.dominio,
            fuente=self.fuente,
            rng=self.semillas.rng('sensor'),
            multiplicador_ruido=self.multiplicador_ruido,
            aplicar_sombra=self.aplicar_sombra,
            downwash=(self.comun.uav.downwash
                      if self.aplicar_downwash else None))

        self.serie_viento = SerieViento(
            self.escenario.viento,
            rng=self.semillas.rng('viento'),
            horizonte=horizonte_advectivo(self.dominio, self.escenario.viento))

        i0, j0 = self._sortear_celda_inicial(self.semillas.rng('pose_inicial'))
        x0, y0 = self.dominio.centro_celda(i0, j0)

        self.piloto.preparar()
        # Despegue en un punto despejado ANTES de ir a la partida:
        # en un servidor nuevo el X3 cae al suelo antes de volar, y sobre un
        # obstaculo sobrevolable quedaba inmovil todo el episodio.
        #: Si el UAV logro despegar en ``punto_despegue``.
        self.ultimo_despegue_estable = bool(self.piloto.despegar(
            *self.dominio.punto_despegue, self.dominio.altitud_vuelo))
        self.piloto.teletransportar(x0, y0, self.dominio.altitud_vuelo)
        #: Si el UAV quedo quieto antes de empezar (y despego bien). Se
        #: registra: una corrida que arranca sin estabilizar hereda un
        #: transitorio que no es del escenario, y el analisis tiene que poder
        #: identificarla como falla de PLANTA.
        self.ultimo_reset_estable = self.ultimo_despegue_estable and bool(
            self.piloto.estabilizar((x0, y0), self.dominio.altitud_vuelo))

        self._t0 = self.piloto.tiempo()
        self._t_sim = 0.0
        self._pasos = 0
        self.trayectoria = []
        self.mediciones = []
        self._proxima_muestra = 0.0
        self._velocidad_uav = (0.0, 0.0)   # recien estabilizado: quieto

        if self.visor is not None:
            # Con el mundo pausado: no avanza el reloj ni toca la fisica.
            self.visor.al_reiniciar(self)

        self._publicar_viento()
        return self._observar(registrar=True)

    # -- viento --------------------------------------------------------------

    def _publicar_viento(self) -> None:
        """Publica el viento instantaneo en el topico del mundo.

        Es lo que cierra la coherencia "un proceso estocastico, dos
        consumidores": el mismo valor que dobla la pluma empuja al X3.
        """
        v = self.serie_viento.actual()
        self.piloto.publicar_viento(v.u, v.direccion)

    def _avanzar_viento(self, t_sim: float) -> None:
        """Avanza la serie hasta el instante ``t_sim`` de la corrida.

        OJO: Contra el reloj de SIMULACION, no el de pared. Si se avanzara con el
        reloj de pared, el viento dependeria de la carga de la maquina y dos
        corridas con la misma semilla no verian el mismo viento.
        """
        self.serie_viento.avanzar_hasta(t_sim)
        self._publicar_viento()

    # -- observacion y registro ---------------------------------------------

    def _observar(self, *, registrar: bool,
                  muestras: Tuple[Tuple[float, float], ...] = ()) -> Observacion:
        x, y, z = self.piloto.pose()
        viento = self.serie_viento.actual()
        lectura = float(self.sensor.medir(x, y, z, viento=self.serie_viento,
                                          velocidad_uav=self._velocidad_uav))
        if registrar:
            self.mediciones.append((self._t_sim, lectura))
            muestras = ((self._t_sim, lectura),)
        return Observacion(
            posicion=(x, y, z),
            celda=self.dominio.celda_de((x, y)),
            lectura=lectura,
            viento=viento,
            t=self._t_sim,
            muestras=muestras)

    def _tick(self, t_absoluto: float, x: float, y: float, z: float) -> None:
        """Se llama en CADA iteracion del lazo de control del piloto.

        Hace tres cosas que tienen que ocurrir durante el vuelo y no solo al
        llegar: avanzar y publicar el viento, registrar la trayectoria, y
        muestrear el sensor a ``f_s``.
        """
        t_sim = t_absoluto - self._t0
        if self.trayectoria:
            # Diferencia hacia atras sobre un periodo de control: es la
            # velocidad MEDIA del ultimo ciclo, la misma para los dos pilotos.
            t_ant, x_ant, y_ant, _ = self.trayectoria[-1]
            dt = t_sim - t_ant
            if dt > 0:
                self._velocidad_uav = ((x - x_ant) / dt, (y - y_ant) / dt)
        self._t_sim = t_sim
        self._avanzar_viento(self._t_sim)
        self.trayectoria.append((self._t_sim, x, y, z))
        if self.visor is not None:
            # Solo LEE el estado (pluma limpia, sin tocar el generador del sensor).
            self.visor.al_tick(self, self._t_sim)

        # OJO: El muestreo va sobre una grilla FIJA de tiempo de simulacion
        # (multiplos de 1/f_s), no "una vez por iteracion del lazo". Si
        # dependiera de las iteraciones, la cantidad de muestras —y por lo tanto
        # cuantos numeros aleatorios consume el sensor— cambiaria con la carga
        # de la maquina, y la realizacion del ruido dejaria de ser reproducible.
        while self._t_sim + 1e-9 >= self._proxima_muestra:
            lectura = float(self.sensor.medir(
                x, y, z, viento=self.serie_viento,
                velocidad_uav=self._velocidad_uav))
            self.mediciones.append((self._proxima_muestra, lectura))
            self._proxima_muestra += self.periodo_muestreo

    # -- paso ----------------------------------------------------------------

    def step(self, accion: Accion) -> ResultadoPaso:
        """Ejecuta una accion: mover una celda.

        El paso termina cuando el UAV LLEGO al centro de la celda destino, no
        cuando paso un tiempo dado. Ver la decision 1 de la cabecera del modulo.
        """
        if self.sensor is None:
            raise RuntimeError('hay que llamar a reset() antes que a step().')
        accion = Accion(accion)

        i, j = self.dominio.celda_de(self.piloto.pose()[:2])
        di, dj = accion.desplazamiento
        destino = (i + di, j + dj)

        info: Dict[str, object] = {'accion': accion.name, 'bloqueado': False}
        #: Desde aqui, lo que _tick agregue a self.mediciones es el tramo.
        n_muestras_antes = len(self.mediciones)

        # Una diagonal pasa por la esquina que comparten sus dos celdas
        # cardinales: si cualquiera de ellas esta ocupada, el vuelo recto rozaria
        # el obstaculo. Se prohibe cortar esquinas (regla usual en grillas de 8
        # vecinos), y el intento cuenta como choque.
        corta_esquina = accion.es_diagonal and self.celda_libre(*destino) and not (
            self.celda_libre(i + di, j) and self.celda_libre(i, j + dj))

        if not self.celda_libre(*destino) or corta_esquina:
            # Frontera de Omega u obstaculo bloqueante. El movimiento no ocurre,
            # pero el intento SI cuesta tiempo: el UAV sostiene su posicion
            # durante un periodo de control. Regalar el intento convertiria
            # "chocar contra la pared" en una accion gratuita de espera.
            info['bloqueado'] = True
            if not self.dominio.celda_valida(*destino):
                info['motivo'] = 'fuera de Omega'
            elif corta_esquina:
                info['motivo'] = 'esquina de obstaculo'
            else:
                info['motivo'] = 'obstaculo bloqueante'
            # Sostiene en el CENTRO de su celda, no donde esta ahora:
            # si la referencia fuera la pose del momento, cada intento
            # partiria del punto ya corrido por el viento y la deriva se
            # acumularia con choques repetidos (un DQN sin entrenar salio por
            # la geocerca en Gazebo tras 122 seguidos).
            self.piloto.sostener(self.dominio.centro_celda(i, j),
                                 self.dominio.altitud_vuelo,
                                 duracion=self.piloto.periodo_control,
                                 en_cada_tick=self._tick)
        else:
            xd, yd = self.dominio.centro_celda(*destino)
            llego = self.piloto.ir_a(
                xd, yd, self.dominio.altitud_vuelo,
                tolerancia=self.tolerancia_llegada,
                limite=self.limite_para(accion),
                en_cada_tick=self._tick)
            info['llego'] = llego
            if not llego:
                # No es un fallo del algoritmo sino de la planta: el UAV no
                # consiguio alcanzar la celda contigua en el tiempo maximo. Se
                # marca para que el analisis pueda distinguirlo de una decision.
                info['motivo'] = 'no alcanzo la celda destino en el limite'

        self._pasos += 1
        observacion = self._observar(
            registrar=False,
            muestras=tuple(self.mediciones[n_muestras_antes:]))

        distancia_fuente = math.dist(observacion.posicion[:2], self.fuente)
        terminado = (self.protocolo.corte_al_llegar
                     and distancia_fuente <= self.protocolo.delta)
        truncado = (not terminado) and self._t_sim >= self.protocolo.t_max
        # Geocerca: un UAV a mas de GEOCERCA m fuera de Omega ya
        # no esta buscando nada; la planta perdio el control. Se corta y se
        # marca como falla de PLANTA, no como fracaso del algoritmo.
        fuera = self.dominio.distancia_fuera(observacion.posicion[:2])
        if not terminado and fuera > self.GEOCERCA:
            truncado = True
            info['falla_planta'] = 'geocerca'
            info['distancia_fuera'] = fuera

        info['distancia_a_la_fuente'] = distancia_fuente
        info['pasos'] = self._pasos
        info['t_sim'] = self._t_sim
        return ResultadoPaso(observacion, terminado, truncado, info)

    # -- parametros derivados del lazo --------------------------------------

    @property
    def tolerancia_llegada(self) -> float:
        """Radio para dar por alcanzada una celda: un cuarto del lado.

        Mas holgado que esto y el UAV podria "llegar" estando aun en la celda
        anterior, con lo que la trayectoria en celdas dejaria de corresponder a
        la trayectoria fisica.
        """
        return self.dominio.delta / 4.0

    @property
    def limite_por_paso(self) -> float:
        """Tope de tiempo de simulacion para un paso, en segundos.

        Cuanto tarda un paso depende de la direccion respecto del viento
       , asi que el tope se calcula para el PEOR
        caso —volar contra el viento— y con holgura. Sin tope, un UAV que no
        logra remontar quedaria colgado en vez de agotar su presupuesto.
        """
        v_efectiva = max(0.2, self.comun.uav.velocidad_max_horizontal
                         - self.escenario.viento.u * 0.5)
        return max(5.0, 4.0 * self.dominio.delta / v_efectiva)

    def limite_para(self, accion: Accion) -> float:
        """:attr:`limite_por_paso` escalado por la distancia de la accion.

        Una diagonal recorre sqrt(2) celdas; con el mismo tope que una cardinal
        tendria menos holgura y agotaria el limite antes, como si el UAV fuera
        mas lento. Para las cardinales devuelve exactamente el valor de siempre.
        """
        if Accion(accion).es_diagonal:
            return math.sqrt(2.0) * self.limite_por_paso
        return self.limite_por_paso

    # -- registro de la corrida ---------------------------------------------

    def como_registro(self) -> Dict[str, object]:
        """Datos de la corrida para el registro del Modulo 3."""
        registro: Dict[str, object] = {
            'mapa': self.escenario.id,
            'fuente': self.fuente,
            'pasos': self._pasos,
            't_sim': self._t_sim,
            'multiplicador_ruido': self.multiplicador_ruido,
            'n_muestras': len(self.mediciones),
            'n_puntos_trayectoria': len(self.trayectoria),
            'reset_estable': self.ultimo_reset_estable,
            'downwash': self.aplicar_downwash,
        }
        if self.semillas is not None:
            registro['semillas'] = self.semillas.como_registro()
        if self.sensor is not None:
            registro['sensor'] = self.sensor.como_registro()
        return registro
