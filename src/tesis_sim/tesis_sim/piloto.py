"""Pilotos: quien mueve fisicamente al UAV para ``UAVEnv``.

Hay dos implementaciones de la misma interfaz:

* :class:`PilotoGazebo` — el real. Habla con Gazebo por ROS 2 y avanza la
  simulacion paso a paso.
* :class:`PilotoIdeal` — un doble de pruebas en Python puro, que integra una
  cinematica sencilla. Existe para que TODA la logica de ``UAVEnv`` (grilla,
  clamps, sorteo de la instancia, avance del viento, muestreo del sensor,
  condiciones de termino) se pueda testear sin levantar Gazebo. Es la misma
  estrategia que el resto del proyecto: funciones puras testeables + una capa
  fina que toca el simulador.

Por que la simulacion se avanza PASO A PASO
-------------------------------------------
El mundo corre **pausado** y el piloto pide explicitamente N pasos de fisica por
cada iteracion del lazo de control. Medido:

* el avance es **exacto** (``multi_step`` de 100/1000/5000 pasos da 0,100 /
  1,000 / 5,000 s de simulacion);
* llamado como **servicio ROS** cuesta **0,5 ms**, frente a los ~0,7 s del CLI
  ``ign service``, que rehace el discovery en cada invocacion.

Lo que se gana es **determinismo**: cuantos pasos de fisica ocurren entre dos
decisiones deja de depender del reloj de pared y de la carga de la maquina. Con
el mundo corriendo libre, dos corridas con la misma semilla NO dan la misma
trayectoria; asi, si.

OJO: Lo que NO se gana es velocidad: el factor de tiempo real se queda en 1,0
porque lo topa ``<real_time_factor>`` del SDF. Acelerar E6 exigiria ponerlo en 0
(sin tope), que es una decision aparte y con consecuencias sobre la metrica de
costo computacional.

OJO: El servicio responde al ACEPTAR la peticion, no al terminar de ejecutarla. Si
se encadenan llamadas sin esperar, se pisan y el mundo avanza menos de lo pedido
(medido: pedir 30x100 pasos avanzaba 0,54 s en vez de 3,0 s). Por eso
``_avanzar`` espera a que el reloj de simulacion llegue al objetivo.
"""
from __future__ import annotations

import math
import subprocess
import time
from typing import Callable, Optional, Tuple

__all__ = ['PilotoIdeal', 'PilotoGazebo']

#: Firma del callback que el entorno pasa al piloto. Se invoca en cada
#: iteracion del lazo de control con ``(t_simulacion, x, y, z)``.
Tick = Optional[Callable[[float, float, float, float], None]]


def _acotar(v: float, limite: float) -> float:
    return max(-limite, min(limite, v))


class _PilotoBase:
    """Logica de control comun a los dos pilotos.

    La ley es la misma en ambos: velocidad PROPORCIONAL-INTEGRAL al error de
    POSICION, saturada, mas un lazo proporcional de altitud. Tenerla en un solo
    lugar evita que el doble de pruebas y el real diverjan y que los tests
    validen algo que no es lo que corre.

    OJO: Por que INTEGRAL
    --------------------------------
    Antes, el lazo horizontal era solo proporcional. Bajo viento
    sostenido el controlador de velocidad del X3 deja una deriva (0,20 / 0,49 /
    0,84 m/s segun el mapa), y un lazo P se equilibra con un error
    permanente de posicion ~ deriva / ganancia: ~0,2 m en el Mapa 1, pero
    ~0,55 m en el Mapa 2 y ~0,9 m en el Mapa 3, por ENCIMA de la tolerancia de
    llegada (0,5 m). El UAV se quedaba flotando justo fuera de la celda hasta
    agotar el limite del paso: medido sobre Gazebo, en el Mapa 2 el 19 % de los
    pasos no llegaba y ningun reset lograba estabilizar. Antes no se
    vio porque UAVEnv solo se verifico sobre el Mapa 1.

    El termino integral acumula el error mientras el UAV esta CERCA del
    objetivo y asi aprende la compensacion del viento; el error permanente
    desaparece. Dos protecciones:

    * integra solo dentro de ``radio_integracion``: durante el transito de una
      celda a otra el error es grande por construccion y acumularlo produciria
      sobrepaso;
    * el aporte integral se acota a ``integral_max`` (anti-windup).

    La integral NO se reinicia entre pasos, porque lo que aprende —cuanto
    empuja el viento— sigue valiendo en la celda siguiente. Si se reinicia al
    teletransportar, porque ahi empieza una corrida nueva.
    """

    #: Ganancia proporcional del lazo horizontal, en s^-1.
    #:
    #: Ajustada con scripts/medir_autoridad.py sobre las
    #: rafagas del Mapa 3 (3 escenarios, mismas rafagas para cada variante):
    #: con 0,9 / 0,3 el error al sostener un punto (p95 0,50-0,61 m) superaba la
    #: tolerancia de llegada (0,5 m) y un paso de celda tardaba hasta 10 s; con
    #: 1,5 / 0,6 baja a p95 0,40-0,54 m y el peor paso a 4-6 s. Subir solo la
    #: integral empeoraba. No se sube mas porque el lazo de velocidad interno
    #: del X3 (<velocityGain> 2,7 s^-1) tiene que seguir siendo bastante mas
    #: rapido que este.
    ganancia_posicion = 1.5
    #: Ganancia integral del lazo horizontal, en s^-2. Con Kp = 1,5 da un
    #: amortiguamiento Kp / (2*sqrt(Ki)) = 0,97: sin sobrepaso apreciable.
    ganancia_integral = 0.6
    #: Radio (m) dentro del cual se integra el error. Tres cuartos de celda.
    radio_integracion = 1.5
    #: Tope del aporte integral, en m/s. Holgado sobre la mayor deriva medida
    #: (0,84 m/s, Mapa 3) para que alcance a compensar tambien las rafagas.
    integral_max = 1.5
    #: Ganancia del lazo de altitud, en s^-1.
    ganancia_altitud = 1.0
    #: Periodo del lazo de control, en segundos de SIMULACION.
    #:
    #: OJO: TIENE QUE SER MULTIPLO DEL PERIODO DE LA ODOMETRIA (20 ms a 50 Hz), y
    #: costo una tanda de depuracion descubrirlo. El piloto real avanza N pasos
    #: de fisica y espera a que el reloj de la odometria confirme el avance;
    #: si el salto pedido no es multiplo del periodo con que llega la
    #: odometria, el timestamp observado se queda CORTO del objetivo y la
    #: espera agota su timeout en cada iteracion. Con 50 ms el lazo tardaba
    #: 50 s de reloj en avanzar 0,4 s de simulacion (RTF 0,02).
    #:
    #: 0,1 s ademas coincide con el periodo de muestreo del sensor (f_s = 10 Hz),
    #: de modo que hay exactamente una muestra por ciclo de control.
    periodo_control = 0.1

    #: Periodo con que publica OdometryPublisher, en segundos de simulacion.
    #: Es el <odom_publish_frequency> de 50 Hz que ponen los SDF generados.
    periodo_odometria = 0.02

    def __init__(self, v_max_horizontal: float, v_max_vertical: float):
        self.v_max_h = float(v_max_horizontal)
        self.v_max_v = float(v_max_vertical)
        self._reiniciar_control()

    def _reiniciar_control(self) -> None:
        """Olvida la compensacion aprendida. Se llama al teletransportar."""
        #: Aporte integral actual, en m/s, por eje.
        self._integral = [0.0, 0.0]

    def _comando(self, objetivo_xy, z_objetivo) -> Tuple[float, float, float]:
        """Velocidad a comandar desde la pose actual. Ver la cabecera.

        Se llama exactamente una vez por ciclo de control, por eso integra con
        ``periodo_control`` como paso de tiempo.
        """
        x, y, z = self.pose()
        ex, ey = objetivo_xy[0] - x, objetivo_xy[1] - y
        if math.hypot(ex, ey) <= self.radio_integracion:
            paso = self.ganancia_integral * self.periodo_control
            self._integral = [
                _acotar(self._integral[0] + paso * ex, self.integral_max),
                _acotar(self._integral[1] + paso * ey, self.integral_max),
            ]
        vx = self.ganancia_posicion * ex + self._integral[0]
        vy = self.ganancia_posicion * ey + self._integral[1]
        modulo = math.hypot(vx, vy)
        if modulo > self.v_max_h:      # satura sin torcer la direccion
            vx, vy = vx * self.v_max_h / modulo, vy * self.v_max_h / modulo
        vz = _acotar(self.ganancia_altitud * (z_objetivo - z), self.v_max_v)
        return vx, vy, vz

    # -- lazos ---------------------------------------------------------------

    def ir_a(self, x: float, y: float, z: float, *,
             tolerancia: float, limite: float, en_cada_tick: Tick = None) -> bool:
        """Vuela hasta ``(x, y, z)``. ``limite`` en segundos de SIMULACION.

        OJO: En tiempo de simulacion y no de reloj: un limite de reloj se agotaria
        antes o despues segun la carga de la maquina, y el resultado del paso
        dejaria de ser reproducible.
        """
        t_ini = self.tiempo()
        while True:
            self._aplicar(self._comando((x, y), z))
            t, px, py, pz = self.tiempo(), *self.pose()
            if en_cada_tick is not None:
                en_cada_tick(t, px, py, pz)
            if math.dist((px, py), (x, y)) <= tolerancia:
                return True
            if t - t_ini >= limite:
                return False

    def sostener(self, objetivo_xy, z_objetivo: float, *,
                 duracion: float, en_cada_tick: Tick = None) -> None:
        """Mantiene la posicion durante ``duracion`` segundos de simulacion."""
        t_ini = self.tiempo()
        while True:
            self._aplicar(self._comando(objetivo_xy, z_objetivo))
            t, px, py, pz = self.tiempo(), *self.pose()
            if en_cada_tick is not None:
                en_cada_tick(t, px, py, pz)
            if t - t_ini >= duracion:
                return

    def despegar(self, x: float, y: float, z: float) -> bool:
        """Deja al UAV VOLANDO, quieto en ``(x, y, z)``. True si lo logro.

        >>> ENCENDIDO DE LOS MOTORES <<<
        En un servidor de Gazebo nuevo el X3 aparece con los motores apagados
        y cae hasta el suelo antes de que el controlador lo sostenga; luego
        despega solo. Antes, esa caida ocurria sobre la celda de
        partida, y si alli habia un obstaculo sobrevolable el UAV quedaba
        inmovil encima. Se hace en un punto despejado (``punto_despegue``)
        para que llegue a la partida ya en vuelo.
        """
        self.teletransportar(x, y, z)
        return self.estabilizar((x, y), z)

    def estabilizar(self, objetivo_xy, z_objetivo: float,
                    limite: float = 60.0) -> bool:
        """Sostiene hasta que el UAV este quieto y a la altura pedida.

        OJO: Imprescindible despues de teletransportar: el UAV llega con la
        velocidad que traia y hay que dejarlo asentar antes de empezar a medir,
        o el primer paso arrastra un transitorio que no es del escenario.
        """
        t_ini = self.tiempo()
        estable_desde = None
        while True:
            self._aplicar(self._comando(objetivo_xy, z_objetivo))
            t = self.tiempo()
            x, y, z = self.pose()
            cerca = (math.dist((x, y), objetivo_xy) < 0.5
                     and abs(z - z_objetivo) < 0.3)
            if cerca:
                estable_desde = t if estable_desde is None else estable_desde
                if t - estable_desde >= 1.0:
                    return True
            else:
                estable_desde = None
            if t - t_ini >= limite:
                return False


class PilotoIdeal(_PilotoBase):
    """Doble de pruebas: integra la cinematica en Python, sin Gazebo.

    NO pretende reproducir la dinamica del X3. Reproduce lo que a ``UAVEnv`` le
    importa de la planta: que el UAV tarda un tiempo finito en moverse, que el
    viento lo arrastra, y que el seguimiento de velocidad es imperfecto. Con eso
    alcanza para testear la logica del entorno.

    El arrastre del viento se modela con la MISMA forma que se midio en Gazebo,
    ``a = k*(v_viento - v_uav)``, para que la anisotropia que el entorno debe
    tolerar aparezca tambien aca.
    """

    def __init__(self, v_max_horizontal: float, v_max_vertical: float, *,
                 posicion=(0.0, 0.0, 10.0),
                 k_arrastre: float = 0.0,
                 viento: Tuple[float, float] = (0.0, 0.0),
                 seguimiento: float = 1.0):
        super().__init__(v_max_horizontal, v_max_vertical)
        self._p = [float(c) for c in posicion]
        self._v = [0.0, 0.0, 0.0]
        self._t = 0.0
        self.k_arrastre = float(k_arrastre)
        #: Viento como vector ``(vx, vy)`` en el marco de Gazebo.
        self.viento = (float(viento[0]), float(viento[1]))
        self._viento_inicial = self.viento
        #: Fraccion de la velocidad comandada que la planta alcanza de verdad.
        self.seguimiento = float(seguimiento)
        self.viento_publicado: list = []
        self.preparado = False

    # -- interfaz ------------------------------------------------------------

    def tiempo(self) -> float:
        return self._t

    def pose(self) -> Tuple[float, float, float]:
        return (self._p[0], self._p[1], self._p[2])

    def preparar(self) -> None:
        """Deja la planta como un servidor de Gazebo NUEVO.

        ``UAVEnv.reset`` lo llama al empezar cada episodio. Sin esto el episodio
        k dependia de los anteriores por tres vias: (1) el reloj seguia
        acumulando y ``t_sim = t - t0`` restaba numeros cada vez mas grandes, y
        el redondeo cambiaba en que tick avanzaba el viento (en el Mapa 2,
        hasta la recompensa del primer paso); (2) la estabilizacion del reset
        volaba con el viento del episodio anterior; (3) ``viento_publicado``
        crecia sin tope (~3000 entradas por episodio, 20 000 episodios). Es el
        analogo de lo que ocurre en Gazebo: un servidor nuevo por
        corrida.
        """
        self._t = 0.0
        self._v = [0.0, 0.0, 0.0]
        self.viento = self._viento_inicial
        self.viento_publicado = []
        self.preparado = True

    def teletransportar(self, x: float, y: float, z: float) -> None:
        self._p = [float(x), float(y), float(z)]
        self._v = [0.0, 0.0, 0.0]
        self._reiniciar_control()

    def despegar(self, x: float, y: float, z: float) -> bool:
        """No hace nada: la planta ideal no tiene motores que arrancar.

        Evita ademas encarecer los miles de resets del entrenamiento del DQN.
        """
        return True

    def publicar_viento(self, u: float, direccion: float) -> None:
        self.viento = (u * math.cos(direccion), u * math.sin(direccion))
        self.viento_publicado.append((self._t, u, direccion))

    def detener(self) -> None:
        self._v = [0.0, 0.0, 0.0]

    # -- planta --------------------------------------------------------------

    def _aplicar(self, comando) -> None:
        dt = self.periodo_control
        vx_cmd, vy_cmd, vz_cmd = comando
        # Seguimiento imperfecto + arrastre del viento, con la forma medida en
        # Gazebo: a = k*(v_viento - v_uav).
        vx = self.seguimiento * vx_cmd + self.k_arrastre * (self.viento[0] - self._v[0])
        vy = self.seguimiento * vy_cmd + self.k_arrastre * (self.viento[1] - self._v[1])
        vz = self.seguimiento * vz_cmd
        self._v = [vx, vy, vz]
        self._p[0] += vx * dt
        self._p[1] += vy * dt
        self._p[2] += vz * dt
        self._t += dt


class PilotoGazebo(_PilotoBase):
    """Piloto real: ROS 2 + Gazebo, con la simulacion avanzada paso a paso.

    Requiere que ya esten corriendo:

    * el mundo, **PAUSADO** (``ign gazebo -s -v 1 mapa_N.sdf``, sin ``-r``);
    * el puente, con el servicio de control incluido::

        ros2 run ros_gz_bridge parameter_bridge \\
          --ros-args -p config_file:=<...>/bridge_x3.yaml -- \\
          /world/<mundo>/control@ros_gz_interfaces/srv/ControlWorld

    OJO: El mundo tiene que arrancar pausado. Con ``-r`` corre libre desde el
    instante cero y, como el controlador nace deshabilitado, el UAV se cae antes
    de que ``preparar()`` alcance a habilitarlo.
    """

    #: <max_step_size> de los SDF generados, en segundos.
    paso_fisica = 0.001

    def __init__(self, mundo: str, v_max_horizontal: float,
                 v_max_vertical: float, *, nodo=None):
        super().__init__(v_max_horizontal, v_max_vertical)
        import rclpy
        from geometry_msgs.msg import Twist
        from nav_msgs.msg import Odometry
        from rclpy.node import Node
        from ros_gz_interfaces.srv import ControlWorld
        from geometry_msgs.msg import Vector3Stamped
        from rclpy.qos import QoSProfile, ReliabilityPolicy
        from std_msgs.msg import Bool

        self._rclpy = rclpy
        self._Twist = Twist
        self._Bool = Bool
        self._Vector3Stamped = Vector3Stamped
        self._ControlWorld = ControlWorld
        self.mundo = mundo

        if nodo is None:
            if not rclpy.ok():
                rclpy.init()
            nodo = Node('uav_env_piloto')
        self.nodo = nodo

        self._pub_vel = nodo.create_publisher(Twist, '/X3/cmd_vel', 10)
        self._pub_en = nodo.create_publisher(Bool, '/X3/enable', 10)
        nodo.create_subscription(Odometry, '/model/X3/odometry', self._odom, 20)
        # Viento via el nodo C++ puente_viento. Confiable: un
        # mensaje perdido es un ciclo con el viento equivocado.
        qos = QoSProfile(depth=10, reliability=ReliabilityPolicy.RELIABLE)
        self._pub_viento = nodo.create_publisher(
            Vector3Stamped, '/tesis/viento', qos)
        nodo.create_subscription(Vector3Stamped, '/tesis/viento/aplicado',
                                 self._eco_viento, qos)
        self._viento_enviado = 0
        self._viento_confirmado = 0
        self._cli_control = nodo.create_client(
            ControlWorld, f'/world/{mundo}/control')

        self._t = 0.0
        self._pose = (0.0, 0.0, 0.0)
        self._yaw = 0.0
        #: Pasos de fisica por iteracion del lazo. Con max_step_size = 1 ms,
        #: 100 pasos son los 0,1 s de `periodo_control`.
        self.pasos_por_ciclo = int(round(self.periodo_control / self.paso_fisica))
        #: Avances que agotaron su espera sin confirmarse. Tiene que quedar en
        #: cero en una corrida valida: el registro lo expone.
        self.esperas_agotadas = 0

    # -- ROS -----------------------------------------------------------------

    def _odom(self, msg) -> None:
        self._t = msg.header.stamp.sec + msg.header.stamp.nanosec * 1e-9
        p = msg.pose.pose.position
        self._pose = (p.x, p.y, p.z)
        q = msg.pose.pose.orientation
        #: Guiñada (yaw) del X3 en rad, en (-pi, pi]. Ver ``_aplicar``.
        self._yaw = math.atan2(2.0 * (q.w * q.z + q.x * q.y),
                               1.0 - 2.0 * (q.y * q.y + q.z * q.z))

    def _girar(self, segundos: float) -> None:
        fin = time.time() + segundos
        while time.time() < fin:
            self._rclpy.spin_once(self.nodo, timeout_sec=0.01)

    def tiempo(self) -> float:
        return self._t

    def pose(self) -> Tuple[float, float, float]:
        return self._pose

    # -- avance de la simulacion --------------------------------------------

    def _pedir_pasos(self, n: int) -> None:
        req = self._ControlWorld.Request()
        req.world_control.pause = True       # OJO: sin esto el mundo se despausa
        req.world_control.multi_step = int(n)
        self._cli_control.call_async(req)

    def _avanzar(self, n: Optional[int] = None, espera_max: float = 5.0) -> None:
        """Avanza ``n`` pasos de fisica y ESPERA a que hayan ocurrido TODOS.

        La confirmacion llega por el reloj de la ODOMETRIA, que publica cada
        ``periodo_odometria`` (20 ms). Por eso ``n`` pasos tienen que sumar un
        MULTIPLO de ese periodo: solo asi hay un mensaje de odometria sellado
        exactamente en el instante objetivo, y la espera puede ser estricta.

        OJO: La espera TIENE que ser estricta. Antes
        el objetivo se aflojaba en un periodo de odometria: se
        pedian 100 pasos pero el ciclo se daba por terminado al ver 80. Los 20
        restantes quedaban PENDIENTES en Gazebo, que los acumula, y el mundo
        corria por delante del controlador consumiendo esa deuda a su ritmo. Con
        el tope de tiempo real en 1 pasaba casi inadvertido (cada tick avanzaba
        0,08 s en vez de 0,10, y dos corridas identicas diferian en ~5 cm); sin
        tope, la deuda se consumia de golpe durante cualquier espera de reloj y
        el reset "ganaba" 12 s de simulacion fantasma.
        """
        n = self.pasos_por_ciclo if n is None else n
        salto = n * self.paso_fisica
        periodos = salto / self.periodo_odometria
        if abs(periodos - round(periodos)) > 1e-6:
            raise ValueError(
                f'{n} pasos = {salto:.3f} s, que no es multiplo del periodo de '
                f'la odometria ({self.periodo_odometria} s): la espera no '
                'podria confirmarse nunca con exactitud.')
        objetivo = self._t + salto - 1e-6
        self._pedir_pasos(n)
        limite = time.time() + espera_max
        while self._t < objetivo:
            if time.time() >= limite:
                # No se oculta: un avance no confirmado rompe el lock-step y
                # con el la reproducibilidad de la corrida.
                self.esperas_agotadas += 1
                return
            self._rclpy.spin_once(self.nodo, timeout_sec=0.001)

    # -- interfaz ------------------------------------------------------------

    def preparar(self) -> None:
        """Habilita el controlador y espera a tener odometria.

        OJO: El controlador nace DESHABILITADO y no procesa el `enable` con el
        mundo detenido, asi que hay que intercalar pasos de simulacion mientras
        se insiste.
        """
        if not self._cli_control.wait_for_service(timeout_sec=15.0):
            raise RuntimeError(
                f'no aparecio el servicio /world/{self.mundo}/control. '
                '¿Esta el puente corriendo con el servicio incluido?')
        self._avanzar(200)          # cebar el flujo de odometria
        self._girar(0.5)
        for _ in range(10):
            self._pub_en.publish(self._Bool(data=True))
            self._avanzar()         # un ciclo completo, no una fraccion

    def teletransportar(self, x: float, y: float, z: float) -> None:
        """Mueve el UAV con ``set_pose``.

        OJO: NO se usa ``WorldControl reset``: deja al controlador de velocidad
        sin responder a comandos. Verificado con un experimento
        controlado: tras el reset el UAV se desplazo 0,00 m ante un comando de
        2 m/s, mientras que tras ``set_pose`` se desplazo 10,64 m.
        """
        subprocess.run(
            ['ign', 'service', '-s', f'/world/{self.mundo}/set_pose',
             '--reqtype', 'ignition.msgs.Pose',
             '--reptype', 'ignition.msgs.Boolean', '--timeout', '5000',
             '--req', f'name: "X3", position: {{x: {x}, y: {y}, z: {z}}}, '
                      'orientation: {x:0, y:0, z:0, w:1}'],
            capture_output=True)
        self._reiniciar_control()
        self._avanzar(100)          # OJO: multiplo de 20 ms: ver _avanzar
        self._girar(0.2)

    def _eco_viento(self, msg) -> None:
        self._viento_confirmado = max(self._viento_confirmado,
                                      int(msg.header.stamp.sec))

    def publicar_viento(self, u: float, direccion: float,
                        espera_max: float = 10.0) -> None:
        """Publica el viento instantaneo y ESPERA a que llegue al mundo.

        Va por el nodo C++ ``puente_viento`` (``tesis_worlds``), que mantiene un
        publicador de ign-transport vivo: microsegundos por mensaje, contra los
        ~0,7 s del CLI ``ign topic -p`` que se usaba antes, y que
        hacia inviables los Mapas 2 y 3 (viento que cambia a 10 Hz).

        OJO: Espera el ECO antes de volver. El que llama avanza la fisica justo
        despues; si el viento pudiera llegar "cuando pueda", unas veces se
        aplicaria en este ciclo y otras en el siguiente, y dos corridas con la
        misma semilla dejarian de coincidir. Cada mensaje lleva un numero de
        secuencia en ``header.stamp.sec`` y el nodo lo devuelve tal cual.

        Si no hay eco se reintenta: los primeros mensajes se pierden mientras
        ROS descubre al nodo, y el nodo no emite eco mientras Gazebo no tenga
        suscriptor. Si nunca llega, se FALLA: correr sin viento seria un
        experimento distinto del declarado, sin ningun aviso.
        """
        if getattr(self, '_ultimo_viento', None) == (u, direccion):
            return
        self._viento_enviado += 1
        msg = self._Vector3Stamped()
        msg.header.stamp.sec = self._viento_enviado
        msg.vector.x = u * math.cos(direccion)
        msg.vector.y = u * math.sin(direccion)
        msg.vector.z = 0.0

        limite = time.time() + espera_max
        while True:
            self._pub_viento.publish(msg)
            reintento = time.time() + 0.1
            while time.time() < reintento:
                self._rclpy.spin_once(self.nodo, timeout_sec=0.001)
                if self._viento_confirmado >= self._viento_enviado:
                    self._ultimo_viento = (u, direccion)
                    return
            if time.time() >= limite:
                raise RuntimeError(
                    'el viento no se confirmo en '
                    f'{espera_max:.0f} s. ¿Corre `ros2 run tesis_worlds '
                    f'puente_viento --ros-args -p mundo:={self.mundo}`? '
                    '(lanzar_puente(..., mundo_viento=...) lo hace solo)')

    def detener(self) -> None:
        """OJO: El controlador no tiene watchdog: mantiene el ultimo comando
        indefinidamente si dejan de llegar mensajes. Hay que mandar cero."""
        self._aplicar((0.0, 0.0, 0.0))

    #: Ganancia (s^-1) y tope (rad/s) del lazo que sostiene la guinada en 0.
    ganancia_guinada = 1.0
    guinada_max = 0.5

    def _aplicar(self, comando) -> None:
        """Publica el comando, pasandolo del marco del MUNDO al del X3.

        >>> MARCO DE CMD_VEL (falla de planta 2) <<<
        OJO: ``MulticopterVelocityControl`` interpreta ``cmd_vel`` en el marco
        del CUERPO (girado con la guinada del X3), y el lazo PI calcula en el
        del mundo. Mientras la guinada es ~0 da lo mismo; pero nadie la
        controlaba: derivaba hasta ~20 grados en 70 s y, tras rozar una
        esquina de obstaculo, salto a 143 grados. Desde ahi cada comando salia
        girado, el PI pedia "al norte" y el UAV iba al sur: se fue a -359 m
       . Dos defensas: rotar el comando por la
        guinada MEDIDA, y sostener la guinada en 0 con un lazo proporcional.
        """
        vx, vy, vz = (float(c) for c in comando)
        c, s = math.cos(self._yaw), math.sin(self._yaw)
        msg = self._Twist()
        msg.linear.x = c * vx + s * vy        # R(-yaw) * v_mundo
        msg.linear.y = -s * vx + c * vy
        msg.linear.z = vz
        msg.angular.z = _acotar(-self.ganancia_guinada * self._yaw,
                                self.guinada_max)
        self._pub_vel.publish(msg)
        self._avanzar()
