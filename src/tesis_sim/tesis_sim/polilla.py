"""Grupo 2, familia bio-inspirada: seguimiento de pluma de la polilla.

Implementa el **algoritmo de gradiente** de Letheren et al. (2016), *Design and
flight testing of a bio-inspired plume tracking algorithm for unmanned aerial
vehicles* (IEEE), inspirado en la polilla *Manduca sexta*. Copia del articulo
en ``docs/referencias/``; la figura que manda es la **Fig. 2** (diagrama de
flujo), completada con las Figs. 3, 6 y 10 y el texto de las secciones 2.1-2.5.

Que hace (fiel al articulo)
---------------------------
En cada paso compara la lectura D con la anterior P::

    D > umbral y D >= P  ->  en la pluma: mantener el signo del giro
    D > umbral y D <  P  ->  saliendo de la pluma: INVERTIR el signo del giro
    D <= umbral          ->  sin deteccion: mantener el rumbo hasta acumular
                             ``buffer`` no-detecciones seguidas (Fig. 3); luego
                             la escalera de recuperacion:

    casting (zigzag cruzado al viento, cada tramo Delta d mas largo)
      -> tras ``casting_tramos`` tramos sin detectar: volver a la ultima
         deteccion (backtracking)
      -> vueltas alrededor de ella duplicando el radio, ``vueltas`` veces
      -> volver a casa (fracaso controlado: el algoritmo se rinde)

Cualquier deteccion durante la recuperacion devuelve al seguimiento. El rumbo
es siempre ``contra-el-viento + giro``, con giro en {0, +45, -45} grados: arranca
en 0 (la seccion 5 dice que el rumbo inicial es 0) y el primer paso en la pluma
lo lleva a +45 (Fig. 10: ``heading >= 0 -> +45``).

Adaptaciones al benchmark (decision del autor, 2026-09-30)
-----------------------------------------------------------
Todas declaradas, con el porque de cada una.

1. **Rumbo continuo sobre una grilla de 8 acciones.** El rumbo se guarda como
   angulo y se sigue con un acumulador de desplazamiento
   (:meth:`Polilla._hacia`). Con el viento sobre un eje (los tres mapas tienen
   direccion media 0) los rumbos del articulo —contra el viento y +-45 grados—
   son EXACTAMENTE acciones de la grilla; el acumulador solo trabaja cuando las
   rafagas tuercen el viento. (Antes, con 4 acciones, un rumbo de
   45 grados salia como O-N-O-N...: por eso se dieron las diagonales a todas las
   estrategias.)
2. **La referencia es contra el viento** (``obs.viento``, el anemometro). La
   Fig. 10 dice "Degrees North", pero la seccion 2.5 aclara que el algoritmo
   supone al UAV aguas abajo avanzando contra el viento, y la Fig. 15 muestra
   rumbos como 230 grados: el +-45 es relativo, no absoluto.
3. **Orden de las preguntas.** La Fig. 2 pregunta D < P antes que el umbral,
   lo que haria inalcanzables las ramas del umbral; se sigue el texto de la
   seccion 2.1, que pregunta primero por el umbral.
4. **Umbral.** El articulo usa T = 0 (pluma con huecos exactamente nulos y
   sensor sin ruido). Aqui: fondo + k errores del promedio (``FichaSensor``).
5. **D = promedio de las ~20 muestras del tramo**, no una lectura a 20 Hz.
6. **Busqueda vertical sin bajar de altura** (el benchmark vuela a 10 m fijos):
   se conservan las vueltas con radio creciente; se omite el descenso.
7. **Ultima deteccion** = ultima celda donde D supero el umbral Y a P. Si nunca
   hubo deteccion, es el punto de partida.
8. **Volver a casa es literal**: al llegar, el UAV oscila entre la celda de
   partida y una vecina hasta t_max (no hay accion "quieto"; ver ``Accion``).
9. s-sombrero = posicion final: la polilla no estima la fuente.

Memoria: el estado es de tamano CONSTANTE (lectura anterior, giro, contador,
ultima deteccion, modo), como destaca el articulo; los planes de ruta son
de a lo sumo unas decenas de celdas.
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Tuple

from .entorno import Accion, Observacion
from .estrategia import Celda, Estrategia, VistaMapa

__all__ = ['Polilla', 'PolillaSurge']

RASTREO = 'rastreo'
CASTING = 'casting'
REGRESO = 'regreso_ultima_deteccion'
VUELTAS = 'vueltas'
CASA = 'casa'
SURGE = 'surge'
MODOS = (RASTREO, CASTING, REGRESO, VUELTAS, CASA)


class Polilla(Estrategia):
    """Seguimiento de pluma por gradiente (Letheren et al., 2016)."""

    id = 'polilla'
    usa_sensor = True

    def __init__(self, buffer_no_detecciones: int = 5, giro_grados: float = 45.0,
                 k_umbral: float = 3.0, casting_delta_celdas: int = 1,
                 casting_tramos: int = 6, vueltas: int = 3,
                 radio_inicial_celdas: int = 1):
        enteros = {
            'buffer_no_detecciones': buffer_no_detecciones,
            'casting_delta_celdas': casting_delta_celdas,
            'casting_tramos': casting_tramos,
            'vueltas': vueltas,
            'radio_inicial_celdas': radio_inicial_celdas,
        }
        for nombre, valor in enteros.items():
            if int(valor) != valor or int(valor) < 1:
                raise ValueError(f'{nombre} debe ser un entero >= 1, se recibio {valor}')
        if not 0.0 < float(giro_grados) < 90.0:
            raise ValueError(f'giro_grados debe estar en (0, 90), se recibio {giro_grados}')
        if float(k_umbral) <= 0.0:
            raise ValueError(f'k_umbral debe ser > 0, se recibio {k_umbral}')
        self.buffer = int(buffer_no_detecciones)
        self.giro_max = math.radians(float(giro_grados))
        self.k = float(k_umbral)
        self.delta_casting = int(casting_delta_celdas)
        self.tramos_casting = int(casting_tramos)
        self.n_vueltas = int(vueltas)
        self.radio_inicial = int(radio_inicial_celdas)

    # -- ciclo de vida ------------------------------------------------------

    def reiniciar(self, mapa: VistaMapa, rng) -> None:
        super().reiniciar(mapa, rng)
        if mapa.sensor is None:
            raise ValueError(
                'la polilla necesita la ficha del sensor (VistaMapa.sensor) '
                'para fijar su umbral; llego None.')
        self.ficha = mapa.sensor
        self.modo = RASTREO
        #: P del articulo. Arranca en 0 (Fig. 2: "D = 0" antes del bucle).
        self.ultima_lectura = 0.0
        #: Giro respecto de contra-el-viento, en radianes: 0, +g o -g.
        self.giro = 0.0
        self.no_detecciones = 0
        self.inicio: Optional[Celda] = None
        self.ultima_deteccion: Optional[Celda] = None
        #: Pasos pasados en cada modo.
        self.pasos_por_modo: Dict[str, int] = {m: 0 for m in MODOS}
        self.detecciones = 0
        # Acumulador del rumbo (adaptacion 1) y la "clave" del rumbo vigente:
        # se reinicia solo cuando cambia el rumbo DECIDIDO, no cuando el
        # viento fluctua, para que la alternancia O-N-O-N no se rompa.
        self._error_lateral = 0.0
        self._clave_rumbo: Optional[tuple] = None
        # Casting.
        self._eje_cruzado = 0.0
        self._tramo = 0
        self._lado = 1
        self._pasos_restantes = 0
        # Seguidor de planes (regreso, vueltas, casa).
        self._plan: List[Celda] = []
        self._idx = 0
        self._ruta: List[Accion] = []
        self._esperada: Optional[Celda] = None
        self._vuelta = 0
        self._radio = 0

    def decidir(self, obs: Observacion) -> Accion:
        if obs.viento is None:
            raise ValueError('la polilla necesita el viento (obs.viento).')
        celda = tuple(obs.celda)
        if self.inicio is None:
            self.inicio = celda
            self.ultima_deteccion = celda      # adaptacion 7
        d, n = self._lectura(obs)
        detecta = d > self.ficha.umbral_promedio(n, self.k)
        contra = obs.viento.direccion + math.pi

        if detecta:
            self.detecciones += 1
            if d > self.ultima_lectura:
                self.ultima_deteccion = celda

        if self.modo == CASA:
            accion = self._paso_casa(celda)
        elif detecta:
            if self.modo != RASTREO:
                self.modo = RASTREO
            self.no_detecciones = 0
            saliendo = d < self.ultima_lectura
            positivo = self.giro >= 0.0
            # Fig. 10: en la pluma se conserva el signo; saliendo, se invierte.
            self.giro = self.giro_max if positivo != saliendo else -self.giro_max
            accion = self._hacia(celda, contra + self.giro, (RASTREO, self.giro))
        elif self.modo == RASTREO:
            self.no_detecciones += 1
            if self.no_detecciones < self.buffer:
                # Fig. 3: Actual_Heading = Last_Heading.
                accion = self._hacia(celda, contra + self.giro, (RASTREO, self.giro))
            else:
                accion = self._perder_pluma(celda, contra)
        else:
            accion = self._continuar_recuperacion(celda, contra)

        self.pasos_por_modo[self.modo] += 1
        self.ultima_lectura = d
        di, dj = accion.desplazamiento
        self._esperada = (celda[0] + di, celda[1] + dj)
        return accion

    def estado_modelo(self) -> object:
        return (self.modo, self.ultima_lectura, self.giro, self.no_detecciones,
                self.ultima_deteccion, self.inicio, tuple(self._plan))

    # -- percepcion ---------------------------------------------------------

    @staticmethod
    def _lectura(obs: Observacion) -> Tuple[float, int]:
        """D = promedio de las muestras del tramo (adaptacion 5)."""
        if obs.muestras:
            valores = [z for _, z in obs.muestras]
            return sum(valores) / len(valores), len(valores)
        return float(obs.lectura), 1

    # -- rumbo sobre la grilla ---------------------------------------------

    def _hacia(self, celda: Celda, angulo: float, clave: tuple) -> Accion:
        """Accion que mejor sigue ``angulo`` (adaptacion 1).

        Entre las acciones LIBRES que avanzan en la direccion del rumbo, elige
        la que deja el menor ERROR LATERAL acumulado (la distancia, en celdas,
        a la recta ideal del rumbo). Con 0 o 45 grados sale siempre la misma
        accion (el error es 0); con un rumbo intermedio se alternan las dos que
        lo rodean, en la proporcion justa.

        OJO: Por que error lateral y no un acumulador de desplazamiento (el de
        la version con 4 acciones): una diagonal avanza sqrt(2), y un
        acumulador de pasos unitarios se "pasa" y lo corrige con una cardinal
        (con 45 grados salia SO-O-S-SO...). El error lateral no mira cuanto
        se avanzo, solo cuanto se aparto de la recta.

        El error se reinicia solo cuando cambia el rumbo DECIDIDO (``clave``),
        no con cada fluctuacion del viento: asi un rumbo de 45 grados +- ruido
        sigue en promedio a 45 grados. Se acota a +-1,5 celdas para que un
        rodeo alrededor de un obstaculo no lo deje desbalanceado para siempre.
        """
        if clave != self._clave_rumbo:
            self._clave_rumbo = clave
            self._error_lateral = 0.0
        ux, uy = math.cos(angulo), math.sin(angulo)

        def lateral(a: Accion) -> float:
            di, dj = a.desplazamiento
            return self._error_lateral + (di * uy - dj * ux)

        def avance(a: Accion) -> float:
            di, dj = a.desplazamiento
            return (di * ux + dj * uy) / math.hypot(di, dj)

        opciones = self.mapa.vecinas_libres(celda)
        hacia_adelante = [a for a in opciones if avance(a) > 1e-9]
        if hacia_adelante:
            # min() devuelve la primera de las empatadas: determinista.
            mejor = min(hacia_adelante,
                        key=lambda a: (round(abs(lateral(a)), 9), -avance(a)))
        else:
            # Encajonado (borde u obstaculo al frente): la que menos retrocede.
            mejor = max(opciones, key=avance)
        self._error_lateral = max(-1.5, min(1.5, lateral(mejor)))
        return mejor

    # -- recuperacion: puntos de extension -------------------------------------

    def _perder_pluma(self, celda: Celda, contra: float) -> Accion:
        """Buffer agotado: empieza la escalera de recuperacion (Fig. 2)."""
        self._entrar_casting(contra)
        return self._paso_casting(celda)

    def _continuar_recuperacion(self, celda: Celda, contra: float) -> Accion:
        if self.modo == CASTING:
            return self._paso_casting(celda)
        if self.modo == REGRESO:
            return self._paso_regreso(celda)
        return self._paso_vueltas(celda)

    # -- recuperacion: casting ------------------------------------------------

    def _entrar_casting(self, contra: float) -> None:
        self.modo = CASTING
        # El eje se congela al entrar: con el viento fluctuando (Mapas 2 y 3),
        # un eje que girara en cada paso deformaria el zigzag.
        self._eje_cruzado = contra + math.pi / 2.0
        self._tramo = 1
        self._lado = 1
        self._pasos_restantes = self.delta_casting

    def _paso_casting(self, celda: Celda) -> Accion:
        if self._pasos_restantes == 0:
            self._tramo += 1
            if self._tramo > self.tramos_casting:
                self._entrar_regreso(celda)
                return self._paso_regreso(celda)
            # Fig. 2: Zigzag_distance + Delta d.
            self._lado = -self._lado
            self._pasos_restantes = self._tramo * self.delta_casting
        self._pasos_restantes -= 1
        angulo = self._eje_cruzado + (0.0 if self._lado > 0 else math.pi)
        return self._hacia(celda, angulo, (CASTING, self._tramo))

    # -- recuperacion: regreso, vueltas y casa ---------------------------------

    def _entrar_regreso(self, celda: Celda) -> None:
        self.modo = REGRESO
        self._fijar_plan([self.ultima_deteccion])

    def _paso_regreso(self, celda: Celda) -> Accion:
        accion = self._seguir_plan(celda)
        if accion is not None:
            return accion
        self._vuelta = 0
        self._radio = self.radio_inicial
        return self._siguiente_vuelta(celda)

    def _siguiente_vuelta(self, celda: Celda) -> Accion:
        """Arranca la vuelta siguiente, o se rinde si ya se hicieron todas."""
        while self._vuelta < self.n_vueltas:
            self._vuelta += 1
            if self._vuelta > 1:
                self._radio *= 2                 # Fig. 6: radius = radius*2
            anillo = self._anillo(self.ultima_deteccion, self._radio, celda)
            if anillo:
                self.modo = VUELTAS
                self._fijar_plan(anillo)
                accion = self._seguir_plan(celda)
                if accion is not None:
                    return accion
        self.modo = CASA
        self._fijar_plan([self.inicio])
        return self._paso_casa(celda)

    def _paso_vueltas(self, celda: Celda) -> Accion:
        accion = self._seguir_plan(celda)
        if accion is not None:
            return accion
        return self._siguiente_vuelta(celda)

    def _paso_casa(self, celda: Celda) -> Accion:
        accion = self._seguir_plan(celda)
        if accion is not None:
            return accion
        # En casa: ir a una vecina y volver (adaptacion 8).
        self._fijar_plan([self.inicio])
        return self.mapa.vecinas_libres(celda)[0]

    def _anillo(self, centro: Celda, radio: int, desde: Celda) -> List[Celda]:
        """Celdas libres del cuadrado de lado 2r alrededor de ``centro``,
        en orden antihorario, empezando por la mas cercana a ``desde`` y
        cerrando la vuelta en ella."""
        ci, cj = centro
        i, j = ci + radio, cj - radio
        borde: List[Celda] = []
        for di, dj in ((0, 1), (-1, 0), (0, -1), (1, 0)):
            for _ in range(2 * radio):
                borde.append((i, j))
                i, j = i + di, j + dj
        libres = [c for c in borde if self.mapa.celda_libre(c)]
        if not libres:
            return []
        k = min(range(len(libres)),
                key=lambda m: abs(libres[m][0] - desde[0]) + abs(libres[m][1] - desde[1]))
        return libres[k:] + libres[:k] + [libres[k]]

    def _fijar_plan(self, plan: List[Celda]) -> None:
        self._plan = list(plan)
        self._idx = 0
        self._ruta = []

    def _seguir_plan(self, celda: Celda) -> Optional[Accion]:
        """Siguiente accion del plan de celdas, o None si ya se cumplio."""
        while self._idx < len(self._plan) and self._plan[self._idx] == celda:
            self._idx += 1
            self._ruta = []
        if self._idx >= len(self._plan):
            return None
        if not self._ruta or self._esperada != celda:
            self._ruta = self.mapa.ruta_mas_corta(celda, self._plan[self._idx])
        return self._ruta.pop(0)


class PolillaSurge(Polilla):
    """VARIANTE B (no es la de Letheren): surge contra el viento al perder la pluma.

    Formulada A PARTIR DE LOS EXPERIMENTOS con la version fiel,
    no del articulo. Diagnostico que la motiva: cerca de la fuente hay un
    CRATER donde el ruido tapa la senal (x_det = 11,9 m en el
    Mapa 1). La version fiel sigue la pluma hasta ~10-11 m aguas abajo, la pierde, y
    su recuperacion solo barre CRUZADO al viento (casting) o en vueltas: nunca
    avanza contra el viento, y se queda a ~5 m de la fuente (mediana), fuera
    de delta = 3 m.

    El cambio, UNICO: al agotarse el buffer, antes del casting, vuela RECTO
    contra el viento ``surge_celdas`` celdas. Si detecta, vuelve al
    seguimiento; si no, sigue la escalera original desde donde quedo. Es el
    *surge* de la polilla real que el articulo describe (Fig. 1, seccion 2.1)
    pero que su algoritmo no implementa.

    ``surge_celdas`` = 6 (12 m) se fijo por el TAMANO DEL CRATER caracterizado
    previamente (11,9 m), no ajustandolo contra resultados de la polilla.

    Uso: comparacion con la version fiel y discusion de E7 ("lo que le faltaria").
    NO esta en la matriz de ``protocolo.yaml``.
    """

    id = 'polilla_surge'

    def __init__(self, surge_celdas: int = 6, **parametros):
        super().__init__(**parametros)
        if int(surge_celdas) != surge_celdas or int(surge_celdas) < 1:
            raise ValueError(f'surge_celdas debe ser un entero >= 1, se recibio {surge_celdas}')
        self.surge_celdas = int(surge_celdas)

    def reiniciar(self, mapa: VistaMapa, rng) -> None:
        super().reiniciar(mapa, rng)
        self.pasos_por_modo[SURGE] = 0
        self._surge_restante = 0

    def _perder_pluma(self, celda: Celda, contra: float) -> Accion:
        self.modo = SURGE
        self._surge_restante = self.surge_celdas
        return self._paso_surge(celda, contra)

    def _continuar_recuperacion(self, celda: Celda, contra: float) -> Accion:
        if self.modo == SURGE:
            return self._paso_surge(celda, contra)
        return super()._continuar_recuperacion(celda, contra)

    def _paso_surge(self, celda: Celda, contra: float) -> Accion:
        if self._surge_restante == 0:
            return super()._perder_pluma(celda, contra)
        self._surge_restante -= 1
        return self._hacia(celda, contra, (SURGE,))
