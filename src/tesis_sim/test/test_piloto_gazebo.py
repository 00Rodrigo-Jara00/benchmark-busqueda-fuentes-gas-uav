"""Tests del avance en LOCK-STEP de ``PilotoGazebo`` y del puente.

En el desarrollo se encontraron dos defectos que rompian el lock-step sin dar ningun
error, y que solo se vieron al medir el RTF sin tope:

1. ``_avanzar`` pedia 100 pasos de fisica pero se daba por satisfecho al ver
   80 (aflojaba el objetivo en un periodo de odometria). Los 20 restantes
   quedaban pendientes en Gazebo y el mundo corria por delante del
   controlador.
2. Los puentes ``parameter_bridge`` quedaban huerfanos entre corridas, y cada
   peticion de pasos se ejecutaba una vez por puente vivo.

Tras corregir ambos, dos corridas con la misma semilla dan trayectorias
IDENTICAS bit a bit, con tope de tiempo real y sin el. Estos tests fijan las
correcciones sin levantar Gazebo: al piloto se le inyecta un "mundo" falso que
publica odometria cada 20 ms de simulacion, como el real.
"""

import pytest

from tesis_sim import puente
from tesis_sim.piloto import PilotoGazebo


class _MundoFalso:
    """Imita a Gazebo pausado + OdometryPublisher a 50 Hz.

    ``pedir(n)`` acumula pasos pendientes (Gazebo los SUMA, no los reemplaza).
    Cada ``spin_once`` ejecuta 20 pasos si hay pendientes y entrega el
    mensaje de odometria sellado al final de esos 20.
    """

    def __init__(self, piloto):
        self.piloto = piloto
        self.pasos_hechos = 0
        self.pendientes = 0

    def pedir(self, n):
        self.pendientes += n

    def spin_once(self, nodo, timeout_sec=0.0):
        if self.pendientes >= 20:
            self.pendientes -= 20
            self.pasos_hechos += 20
            self.piloto._odom(_odometria(self.pasos_hechos * 0.001))


def _odometria(t, yaw=0.0):
    import math as _m

    class _Stamp:
        sec = int(t)
        nanosec = int(round((t - int(t)) * 1e9))

    class _Msg:
        class header:
            stamp = _Stamp

        class pose:
            class pose:
                class position:
                    x = y = 0.0
                    z = 10.0

                class orientation:
                    x = y = 0.0
                    z = _m.sin(yaw / 2.0)
                    w = _m.cos(yaw / 2.0)

    return _Msg


@pytest.fixture
def piloto():
    p = PilotoGazebo.__new__(PilotoGazebo)   # sin ROS
    p._t = 0.0
    p._pose = (0.0, 0.0, 10.0)
    p._yaw = 0.0
    p.pasos_por_ciclo = 100
    p.esperas_agotadas = 0
    mundo = _MundoFalso(p)
    p._rclpy = mundo
    p.nodo = None
    p._pedir_pasos = mundo.pedir
    p.mundo_falso = mundo
    return p


def test_avanzar_espera_TODOS_los_pasos_pedidos(piloto):
    """Pedir 100 pasos = 0,1 s de simulacion, ni uno menos.

    Con la espera aflojada de una version anterior, ``_avanzar`` volvia a los 0,08 s
    y dejaba 20 pasos pendientes en el mundo.
    """
    piloto._avanzar()
    assert piloto.tiempo() == pytest.approx(0.1, abs=1e-9)
    assert piloto.mundo_falso.pendientes == 0


def test_no_se_acumula_deuda_de_pasos_entre_ciclos(piloto):
    """Tras N ciclos el reloj vale exactamente N*0,1 s y no queda NADA
    pendiente: es la condicion del lock-step."""
    for _ in range(50):
        piloto._avanzar()
    assert piloto.tiempo() == pytest.approx(5.0, abs=1e-9)
    assert piloto.mundo_falso.pendientes == 0
    assert piloto.esperas_agotadas == 0


def test_salto_no_multiplo_de_la_odometria_se_rechaza(piloto):
    """50 pasos = 50 ms, que no es multiplo de 20 ms: no hay mensaje de
    odometria que pueda confirmar el objetivo exacto. Antes se toleraba
    aflojando la espera; ahora se rechaza de entrada."""
    with pytest.raises(ValueError, match='multiplo'):
        piloto._avanzar(50)


def test_espera_agotada_queda_registrada(piloto):
    """Si el mundo no confirma, no se oculta: se cuenta."""
    piloto._pedir_pasos = lambda n: None      # el mundo ignora la peticion
    piloto._avanzar(100, espera_max=0.05)
    assert piloto.esperas_agotadas == 1


def test_lanzar_puente_se_niega_si_hay_huerfanos(monkeypatch):
    """Con un puente huerfano vivo cada peticion al mundo se ejecuta dos
    veces. Mejor fallar al principio que medir mal en silencio."""
    monkeypatch.setattr(puente, 'puentes_vivos', lambda: [4242])
    with pytest.raises(RuntimeError, match='4242'):
        puente.lanzar_puente(espera_arranque=0.0)


class _Twist:
    class _V:
        x = y = z = 0.0

    def __init__(self):
        self.linear, self.angular = self._V(), self._V()


def _publicado(piloto, comando):
    enviados = []
    piloto._Twist = _Twist
    piloto._pub_vel = type('P', (), {'publish': lambda _, m: enviados.append(m)})()
    piloto._avanzar = lambda *a, **k: None
    piloto._aplicar(comando)
    return enviados[-1]


def test_odometria_entrega_la_guinada(piloto):
    import math
    piloto._odom(_odometria(0.02, yaw=math.radians(143.0)))
    assert math.degrees(piloto._yaw) == pytest.approx(143.0)


def test_comando_se_rota_al_marco_del_cuerpo(piloto):
    """Falla de planta 2: MulticopterVelocityControl lee cmd_vel en
    el marco del CUERPO. Con el X3 girado 90 grados, "ir al este" del mundo
    es "ir a la derecha" (-y) del cuerpo. MUTACION: sin la rotacion el UAV
    iria al norte, y con 143 grados (el caso real) casi al reves."""
    import math
    piloto._yaw = math.pi / 2
    m = _publicado(piloto, (1.0, 0.0, 0.3))
    assert (m.linear.x, m.linear.y) == pytest.approx((0.0, -1.0), abs=1e-12)
    assert m.linear.z == 0.3


def test_con_guinada_nula_el_comando_no_cambia(piloto):
    m = _publicado(piloto, (1.2, -0.7, 0.0))
    assert (m.linear.x, m.linear.y) == (1.2, -0.7)
    assert m.angular.z == 0.0


def test_la_guinada_se_corrige_hacia_cero_con_tope(piloto):
    import math
    piloto._yaw = math.radians(10.0)
    assert _publicado(piloto, (0, 0, 0)).angular.z == pytest.approx(
        -piloto.ganancia_guinada * math.radians(10.0))
    piloto._yaw = math.radians(143.0)
    assert _publicado(piloto, (0, 0, 0)).angular.z == -piloto.guinada_max
