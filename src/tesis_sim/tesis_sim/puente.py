"""Lanzar y, sobre todo, MATAR bien los puentes ROS 2 <-> Gazebo.

Son dos procesos: ``parameter_bridge`` (odometria, comandos, servicio de
control) y ``puente_viento``, el nodo C++ propio que republica el viento
porque ``ros_gz_bridge`` no soporta ``ignition.msgs.Wind``.

Por que existe este modulo
--------------------------------------
Al principio, cada script lanzaba el puente con
``subprocess.Popen(['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge', ...])``
y lo cerraba con ``terminate()``. Eso mata al envoltorio ``ros2 run``, pero
**no al proceso ``parameter_bridge`` que el envoltorio lanzo**, que queda
huerfano y sigue vivo.

Con un puente huerfano de mas, cada peticion al servicio de control del mundo la
atienden DOS puentes y Gazebo la ejecuta DOS veces: pedir 100 pasos de fisica
avanza 200. No hay ningun error visible; el sintoma es que la simulacion avanza
mas de lo pedido, y cada vez mas con cada corrida (medido: +0,2 s por corrida
en ``preparar()``, hasta que el UAV se estrello contra el suelo durante un
teletransporte). Es la misma familia de trampa que los servidores de Gazebo
huerfanos.

La correccion tiene dos partes:

1. El puente se lanza en su PROPIO GRUPO DE PROCESOS y se mata el grupo
   entero, con lo que el hijo muere junto con el envoltorio.
2. Antes de lanzarlo se exige que no haya NINGUN otro vivo, igual que se hace
   con Gazebo. Mejor fallar al principio con un mensaje claro que medir mal en
   silencio.
"""
from __future__ import annotations

import os
import signal
import subprocess
import time
from contextlib import contextmanager
from pathlib import Path
from typing import Iterator, List, Optional, Sequence

__all__ = ['PATRON_PUENTE', 'PATRON_VIENTO', 'puentes_vivos', 'lanzar_puente',
           'cerrar_puente', 'puente_gazebo']

#: Patron ANCLADO del ejecutable real del puente. Sin el ancla ``^`` empareja
#: tambien la linea de comando de cualquier shell que lo mencione.
PATRON_PUENTE = '^[^ ]*/ros_gz_bridge/parameter_bridge'
#: Idem para el nodo C++ que republica el viento. Un huerfano de
#: este tambien duplica: cada mensaje de viento llegaria dos veces al mundo.
PATRON_VIENTO = '^[^ ]*/tesis_worlds/puente_viento'

#: Configuracion YAML del puente.
CONFIG_PUENTE = (Path(__file__).resolve().parents[1].parent
                 / 'tesis_worlds' / 'config' / 'bridge_x3.yaml')


def puentes_vivos() -> List[int]:
    """PIDs de los puentes vivos: ``parameter_bridge`` y ``puente_viento``."""
    pids: List[int] = []
    for patron in (PATRON_PUENTE, PATRON_VIENTO):
        salida = subprocess.run(['pgrep', '-f', patron],
                                capture_output=True, text=True)
        pids += [int(p) for p in salida.stdout.split()]
    return pids


def _config_puente() -> Path:
    """Ruta al YAML del puente, desde el fuente o desde ``install/``."""
    if CONFIG_PUENTE.exists():
        return CONFIG_PUENTE
    from ament_index_python.packages import get_package_share_directory
    return Path(get_package_share_directory('tesis_worlds')) / 'config' / 'bridge_x3.yaml'


def _lanzar(comando: Sequence[str]) -> subprocess.Popen:
    # Grupo de procesos PROPIO: es lo que permite matar al hijo que lanza
    # `ros2 run` junto con el envoltorio.
    return subprocess.Popen(list(comando), stdout=subprocess.DEVNULL,
                            stderr=subprocess.DEVNULL, start_new_session=True)


def lanzar_puente(extras: Sequence[str] = (), *,
                  mundo_viento: Optional[str] = None,
                  espera_arranque: float = 6.0) -> List[subprocess.Popen]:
    """Lanza el puente con la configuracion del X3 mas ``extras``.

    ``extras`` son entradas en la forma corta de ``parameter_bridge``; se usa
    para los servicios, que el YAML no admite, p. ej.
    ``/world/mapa_1/control@ros_gz_interfaces/srv/ControlWorld``.

    ``mundo_viento``: si se da, lanza tambien ``puente_viento`` para ese mundo.
    Es obligatorio para ``UAVEnv``, que publica el viento en cada ciclo.

    OJO: Cerrarlo SIEMPRE con :func:`cerrar_puente`, nunca con ``terminate()``.
    Donde se pueda, usar :func:`puente_gazebo`, que lo hace solo.
    """
    vivos = puentes_vivos()
    if vivos:
        raise RuntimeError(
            f'hay {len(vivos)} puente(s) vivos (PIDs {vivos}). Con mas de uno, '
            'cada peticion al mundo se ejecuta varias veces. Matarlos con: '
            f"pkill -f '{PATRON_PUENTE}'; pkill -f '{PATRON_VIENTO}'")

    comando = ['ros2', 'run', 'ros_gz_bridge', 'parameter_bridge',
               '--ros-args', '-p', f'config_file:={_config_puente()}']
    if extras:
        comando += ['--', *extras]
    procesos = [_lanzar(comando)]
    if mundo_viento is not None:
        procesos.append(_lanzar(
            ['ros2', 'run', 'tesis_worlds', 'puente_viento',
             '--ros-args', '-p', f'mundo:={mundo_viento}']))
    time.sleep(espera_arranque)
    return procesos


def cerrar_puente(procesos: List[subprocess.Popen]) -> None:
    """Mata el GRUPO de procesos de cada puente: envoltorio e hijo."""
    for proceso in procesos:
        _matar_grupo(proceso)


@contextmanager
def puente_gazebo(extras: Sequence[str] = (), *,
                  mundo_viento: Optional[str] = None,
                  espera_arranque: float = 6.0) -> Iterator[List[subprocess.Popen]]:
    """``with puente_gazebo([...]):`` — lanza los puentes y los mata al salir."""
    procesos = lanzar_puente(extras, mundo_viento=mundo_viento,
                             espera_arranque=espera_arranque)
    try:
        yield procesos
    finally:
        cerrar_puente(procesos)


def _matar_grupo(proceso: subprocess.Popen) -> None:
    try:
        grupo = os.getpgid(proceso.pid)
    except ProcessLookupError:
        return
    for senal, espera in ((signal.SIGINT, 5.0), (signal.SIGKILL, 2.0)):
        try:
            os.killpg(grupo, senal)
        except ProcessLookupError:
            return
        try:
            proceso.wait(timeout=espera)
        except subprocess.TimeoutExpired:
            continue
        # El envoltorio murio; el hijo puede tardar un poco mas.
        fin = time.time() + espera
        while time.time() < fin:
            try:
                os.killpg(grupo, 0)
            except ProcessLookupError:
                return
            time.sleep(0.05)
