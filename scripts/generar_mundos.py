#!/usr/bin/env python3
"""
Genera los mundos SDF del benchmark a partir de la configuracion YAML.

POR QUE EXISTE ESTE SCRIPT
==========================
Antes, los mundos se escribian a mano. Eso duplicaba datos que ya
vivian en los YAML, sin que nada verificara que las dos copias coincidieran:

  - `viento.k_arrastre_uav`  <->  <force_approximation_scaling_factor>
  - la lista de obstaculos   <->  los <model> del SDF
  - la aceleracion maxima del controlador, que config.py necesita para validar
    la cota de resolubilidad  <->  <maximumLinearAcceleration>

El modo de falla era traicionero y de la misma familia que las trampas de
Gazebo ya documentadas: alguien recalibra `k` en el YAML, los tests
pasan (leen el YAML), Gazebo arranca sin error (el SDF sigue siendo valido) y el
experimento corre con el valor viejo. La tesis reportaria un numero y la
simulacion usaria otro, sin que nada lo delate.

El caso grave no era `k` sino los OBSTACULOS. El Mapa 2 declara 9 y el Mapa 3
declara 15. config.py calcula sobre esa lista tres cosas que se reportan o que
protegen metricas: rho_obs, la conectividad de Omega_free y |C_free|. Si el SDF
tuviera obstaculos distintos, esas validaciones estarian verificando muy
rigurosamente un escenario que no es el que corre.

Con este generador el YAML es la UNICA fuente de verdad y el problema
desaparece en vez de vigilarse.

USO
===
    python3 scripts/generar_mundos.py              # regenera los tres mundos
    python3 scripts/generar_mundos.py --verificar  # no escribe; falla si el
                                                   # repositorio esta desfasado

El SDF generado SE COMITEA, para que `ign gazebo mapa_2.sdf` funcione sin un
paso de generacion previo. El test `test_mundos.py` corre `--verificar` y falla
si alguien edito un SDF a mano.
"""
from __future__ import annotations

import argparse
import re
import sys
from pathlib import Path

from tesis_sim.config import (
    Dominio,
    EntornoComun,
    Escenario,
    Obstaculo,
    cargar_entorno_comun,
    cargar_escenario,
)

#: Mapas del benchmark: (archivo YAML, nombre del mundo/SDF).
MAPAS = [('mapa_1.yaml', 'mapa_1'),
         ('mapa_2.yaml', 'mapa_2'),
         ('mapa_3.yaml', 'mapa_3')]

#: Destino de los SDF generados.
DIRECTORIO_MUNDOS = (Path(__file__).resolve().parent.parent
                     / 'src' / 'tesis_worlds' / 'worlds')

#: Parametros del X3 que NO salen del YAML: son la planta fisica del vehiculo,
#: identica en los tres mapas. Verificados end-to-end.
ROTORES = [
    # (numero, sentido, direccion_en_rotorConfiguration)
    (0, 'ccw', 1),
    (1, 'ccw', 1),
    (2, 'cw', -1),
    (3, 'cw', -1),
]
CONSTANTE_MOTOR = '8.54858e-06'
CONSTANTE_MOMENTO = '0.016'


def _num(v: float) -> str:
    """Formatea un numero sin ceros ni puntos sobrantes, para diffs estables."""
    s = f'{float(v):.6f}'.rstrip('0').rstrip('.')
    return s if s not in ('', '-0') else '0'


# ---------------------------------------------------------------------------
# Bloques del SDF
# ---------------------------------------------------------------------------

def _cabecera(nombre_mundo: str, escenario: Escenario) -> str:
    return f'''<?xml version="1.0" ?>
<!--
  ===========================================================================
  {nombre_mundo.upper()} — GENERADO AUTOMATICAMENTE. NO EDITAR A MANO.
  ===========================================================================
  Fuente de verdad: src/tesis_sim/config/mapa_{escenario.id}.yaml
  Generador:        scripts/generar_mundos.py

  Cualquier edicion manual de este archivo se pierde en la proxima generacion,
  y ademas hace fallar el test que verifica que el repositorio este al dia
  (test/test_mundos.py). Si necesitas cambiar algo:

    - un parametro del escenario  -> editalo en el YAML y regenera
    - la planta del UAV o la
      estructura del mundo        -> editalo en scripts/generar_mundos.py

  Escenario: {escenario.nombre} — {escenario.descripcion}
  ===========================================================================
-->
'''


def _mundo_apertura(nombre_mundo: str, entorno: EntornoComun) -> str:
    sim = entorno.simulacion
    return f'''<sdf version="1.6">
  <world name="{nombre_mundo}">

    <physics name="paso_fijo" type="ignored">
      <max_step_size>{_num(sim.max_step_size)}</max_step_size>
      <real_time_factor>{_num(sim.rtf_objetivo)}</real_time_factor>
    </physics>

    <plugin filename="ignition-gazebo-physics-system"
            name="ignition::gazebo::systems::Physics"></plugin>
    <plugin filename="ignition-gazebo-user-commands-system"
            name="ignition::gazebo::systems::UserCommands"></plugin>
    <plugin filename="ignition-gazebo-scene-broadcaster-system"
            name="ignition::gazebo::systems::SceneBroadcaster"></plugin>
'''


def _viento(escenario: Escenario) -> str:
    """Bloque de viento: valor inicial + plugin WindEffects.

    El plugin va SIN <sin> y SIN <noise> a proposito: toda la variabilidad la
    genera el proceso de Ornstein-Uhlenbeck de tesis_sim/viento.py y llega por
    el topico /world/<mundo>/wind. Si se activaran aqui habria dos procesos
    aleatorios independientes y el UAV sentiria un viento mientras la pluma se
    dobla con otro.
    """
    import math
    v = escenario.viento
    vx = v.u * math.cos(v.direccion)
    vy = v.u * math.sin(v.direccion)
    return f'''
    <!-- ===================================================================
         VIENTO — u = {_num(v.u)} m/s, direccion {_num(v.direccion)} rad
         =================================================================== -->
    <wind>
      <linear_velocity>{_num(vx)} {_num(vy)} 0</linear_velocity>
    </wind>

    <plugin filename="ignition-gazebo-wind-effects-system"
            name="gz::sim::systems::WindEffects">
      <!-- k en s^-1. La fuerza del plugin es F = k*m*(v_viento - v_eslabon),
           MEDIDA en Gazebo, de modo que k es el inverso de la constante de
           tiempo con que el cuerpo relaja hacia el viento. El criterio que fija
           su valor (igualar el arrastre cuadratico real a la velocidad nominal
           de viento de este mapa) esta documentado en mapa_1.yaml. -->
      <force_approximation_scaling_factor>{_num(v.k_arrastre_uav)}</force_approximation_scaling_factor>
      <horizontal>
        <!-- OJO: time_for_rise NO admite 0: el plugin aborta su configuracion con
             [Err] WindEffects.cc:197 pero el mundo arranca igual, SIN VIENTO.
             Ademas filtra tambien el viento publicado por topico. Se usa 0.1 s,
             el periodo de muestreo de SerieViento y 20x mas rapido que el tau
             mas corto del benchmark. -->
        <magnitude><time_for_rise>0.1</time_for_rise></magnitude>
        <direction><time_for_rise>0.1</time_for_rise></direction>
      </horizontal>
    </plugin>
'''


def _escena(dominio: Dominio) -> str:
    x_min, x_max, y_min, y_max = dominio.limites_gazebo
    # El suelo se hace mas grande que Omega para que el UAV no "caiga" del
    # mundo si un algoritmo lo lleva al borde antes de que actue el clamp.
    lado_suelo = _num(max(dominio.Lx, dominio.Ly) + 20.0)
    lx, ly = _num(dominio.Lx), _num(dominio.Ly)
    return f'''
    <light type="directional" name="sun">
      <cast_shadows>true</cast_shadows>
      <pose>0 0 20 0 0 0</pose>
      <diffuse>0.8 0.8 0.8 1</diffuse>
      <specular>0.2 0.2 0.2 1</specular>
      <direction>-0.5 0.1 -0.9</direction>
    </light>

    <model name="suelo">
      <static>true</static>
      <link name="link">
        <collision name="collision">
          <geometry><plane><normal>0 0 1</normal><size>{lado_suelo} {lado_suelo}</size></plane></geometry>
        </collision>
        <visual name="visual">
          <geometry><plane><normal>0 0 1</normal><size>{lado_suelo} {lado_suelo}</size></plane></geometry>
          <material><ambient>0.3 0.3 0.3 1</ambient><diffuse>0.5 0.5 0.5 1</diffuse></material>
        </visual>
      </link>
    </model>

    <!-- Frontera visual de Omega ({lx} x {ly}). SIN COLISION a proposito: la
         frontera del benchmark es LOGICA, se impone por clamp de p_t en el
         controlador. Paredes fisicas meterian dinamica de colision en J(tau)
         que no seria atribuible al algoritmo. Esto es solo guia visual. -->
    <model name="frontera_omega">
      <static>true</static>
      <link name="link">
        <visual name="borde_norte">
          <pose>0 {_num(y_max)} 0.05 0 0 0</pose>
          <geometry><box><size>{lx} 0.3 0.1</size></box></geometry>
          <material><ambient>0.9 0.1 0.1 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse></material>
        </visual>
        <visual name="borde_sur">
          <pose>0 {_num(y_min)} 0.05 0 0 0</pose>
          <geometry><box><size>{lx} 0.3 0.1</size></box></geometry>
          <material><ambient>0.9 0.1 0.1 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse></material>
        </visual>
        <visual name="borde_este">
          <pose>{_num(x_max)} 0 0.05 0 0 0</pose>
          <geometry><box><size>0.3 {ly} 0.1</size></box></geometry>
          <material><ambient>0.9 0.1 0.1 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse></material>
        </visual>
        <visual name="borde_oeste">
          <pose>{_num(x_min)} 0 0.05 0 0 0</pose>
          <geometry><box><size>0.3 {ly} 0.1</size></box></geometry>
          <material><ambient>0.9 0.1 0.1 1</ambient><diffuse>0.9 0.1 0.1 1</diffuse></material>
        </visual>
      </link>
    </model>
'''


def _geometria_obstaculo(obstaculo: Obstaculo) -> str:
    if obstaculo.tipo == 'caja':
        dx, dy = obstaculo.dim
        return (f'<box><size>{_num(dx)} {_num(dy)} '
                f'{_num(obstaculo.altura)}</size></box>')
    return (f'<cylinder><radius>{_num(obstaculo.radio)}</radius>'
            f'<length>{_num(obstaculo.altura)}</length></cylinder>')


def _obstaculos(escenario: Escenario, dominio: Dominio) -> str:
    if not escenario.obstaculos:
        return '''
    <!-- ============ OBSTACULOS ============
         NINGUNO. rho_obs = 0 por definicion de este escenario. Este comentario
         existe para que la ausencia se lea como deliberada, no como un olvido. -->
'''

    bloqueantes = escenario.obstaculos_bloqueantes(dominio)
    sobrevolables = escenario.obstaculos_sobrevolables(dominio)
    partes = [f'''
    <!-- ============ OBSTACULOS ============
         {len(bloqueantes)} bloqueantes (mas altos que la altitud de vuelo de
         {_num(dominio.altitud_vuelo)} m) y {len(sobrevolables)} sobrevolables.

         Solo los BLOQUEANTES cuentan en rho_obs, en la conectividad de
         Omega_free y en |C_free|: el UAV pasa por encima de los otros. Los
         SOBREVOLABLES existen igual porque si perturban la pluma, que se emite
         a ras de suelo. Ver Obstaculo.bloquea_navegacion en config.py.

         rho_obs = {escenario.densidad_real(dominio):.4f} (declarado {escenario.densidad_objetivo:.4f}) -->
''']

    for i, obstaculo in enumerate(escenario.obstaculos, start=1):
        bloquea = obstaculo.bloquea_navegacion(dominio.altitud_vuelo)
        clase = 'bloqueante' if bloquea else 'sobrevolable'
        # Se colorean distinto para que la diferencia se vea en el GUI: azul los
        # que obstruyen, verde los que el UAV sobrevuela.
        color = '0.2 0.2 0.7' if bloquea else '0.2 0.6 0.25'
        cx, cy = obstaculo.centro
        partes.append(f'''    <model name="obstaculo_{i}">
      <static>true</static>
      <pose>{_num(cx)} {_num(cy)} {_num(obstaculo.pose_z)} 0 0 0</pose>
      <!-- {clase}: altura {_num(obstaculo.altura)} m -->
      <link name="link">
        <collision name="collision"><geometry>{_geometria_obstaculo(obstaculo)}</geometry></collision>
        <visual name="visual">
          <geometry>{_geometria_obstaculo(obstaculo)}</geometry>
          <material><ambient>{color} 1</ambient><diffuse>{color} 1</diffuse></material>
        </visual>
      </link>
    </model>
''')
    return ''.join(partes)


def _motor(numero: int, sentido: str) -> str:
    return f'''      <plugin filename="ignition-gazebo-multicopter-motor-model-system"
              name="gz::sim::systems::MulticopterMotorModel">
        <robotNamespace>X3</robotNamespace>
        <jointName>X3/rotor_{numero}_joint</jointName>
        <linkName>X3/rotor_{numero}</linkName>
        <turningDirection>{sentido}</turningDirection>
        <timeConstantUp>0.0125</timeConstantUp>
        <timeConstantDown>0.025</timeConstantDown>
        <maxRotVelocity>800.0</maxRotVelocity>
        <motorConstant>{CONSTANTE_MOTOR}</motorConstant>
        <momentConstant>{CONSTANTE_MOMENTO}</momentConstant>
        <commandSubTopic>gazebo/command/motor_speed</commandSubTopic>
        <motorNumber>{numero}</motorNumber>
        <rotorDragCoefficient>8.06428e-05</rotorDragCoefficient>
        <rollingMomentCoefficient>1e-06</rollingMomentCoefficient>
        <motorSpeedPubTopic>motor_speed/{numero}</motorSpeedPubTopic>
        <rotorVelocitySlowdownSim>10</rotorVelocitySlowdownSim>
        <motorType>velocity</motorType>
      </plugin>
'''


def _uav(dominio: Dominio, entorno: EntornoComun) -> str:
    # Pose de aparicion = punto de despegue: UAVEnv.reset despega
    # ahi y recien despues lleva al UAV a la celda de partida sorteada.
    xd, yd = dominio.punto_despegue
    pose = f'{_num(xd)} {_num(yd)} {_num(dominio.altitud_vuelo)} 0 0 0'
    a_max = _num(Escenario.ACELERACION_MAX_CONTROLADOR)

    motores = ''.join(_motor(n, s) for n, s, _ in ROTORES)
    rotores_cfg = ''.join(f'''          <rotor>
            <jointName>X3/rotor_{n}_joint</jointName>
            <forceConstant>{CONSTANTE_MOTOR}</forceConstant>
            <momentConstant>{CONSTANTE_MOMENTO}</momentConstant>
            <direction>{d}</direction>
          </rotor>
''' for n, _, d in ROTORES)

    return f'''
    <!-- ============ UAV: X3 quadrotor ============
         Copia local vendorizada (models/X3_tesis), NO la URL de Fuel:
         <enable_wind> se ignora EN SILENCIO dentro de un <include>, asi que la
         unica forma de que el UAV sienta el viento es tener el modelo en el
         workspace. Ademas elimina la dependencia de red (reproducibilidad). -->
    <include>
      <uri>model://X3_tesis</uri>
      <name>X3</name>
      <pose>{pose}</pose>

{motores}
      <!-- Controlador de velocidad.
           OJO: Nace DESHABILITADO: ignora todo comando hasta recibir `true` en
           X3/enable. Y no tiene watchdog: mantiene el ultimo comando
           indefinidamente si dejan de llegar mensajes.
           OJO: Los topicos NO llevan barra inicial: este plugin arma el string a
           mano como robotNamespace + "/" + subTopic.
             {entorno.uav.topicos['cmd_twist']}   (ignition.msgs.Twist)
             {entorno.uav.topicos['enable']}                 (ignition.msgs.Boolean)

           <maximumLinearAcceleration> es el presupuesto con el que el
           controlador debe vencer al viento, y la cota contra la que config.py
           valida k_arrastre_uav. Se emite desde
           Escenario.ACELERACION_MAX_CONTROLADOR para que las dos copias no
           puedan desincronizarse.

           OJO: Es PROPORCIONAL, sin accion integral: el
           viento le deja error permanente, el movimiento resulta anisotropo y
           comandar velocidad cero no sostiene la posicion. UAVEnv debe cerrar
           el lazo de POSICION. -->
      <plugin filename="ignition-gazebo-multicopter-control-system"
              name="gz::sim::systems::MulticopterVelocityControl">
        <robotNamespace>X3</robotNamespace>
        <commandSubTopic>gazebo/command/twist</commandSubTopic>
        <enableSubTopic>enable</enableSubTopic>
        <comLinkName>X3/base_link</comLinkName>
        <velocityGain>2.7 2.7 2.7</velocityGain>
        <attitudeGain>2 3 0.15</attitudeGain>
        <angularRateGain>0.4 0.52 0.18</angularRateGain>
        <maximumLinearAcceleration>{a_max} {a_max} {a_max}</maximumLinearAcceleration>
        <rotorConfiguration>
{rotores_cfg}        </rotorConfiguration>
      </plugin>

      <!-- Publicador de odometria. Este plugin SI usa scope de modelo
           automatico: {entorno.uav.topicos['odometria']}, {entorno.uav.topicos['pose']}. -->
      <plugin filename="ignition-gazebo-odometry-publisher-system"
              name="gz::sim::systems::OdometryPublisher">
        <odom_frame>odom</odom_frame>
        <robot_base_frame>X3/base_link</robot_base_frame>
        <dimensions>3</dimensions>
        <odom_publish_frequency>50</odom_publish_frequency>
      </plugin>
    </include>

  </world>
</sdf>
'''


def generar_mundo(escenario: Escenario, entorno: EntornoComun,
                  nombre_mundo: str) -> str:
    """Devuelve el texto completo del SDF de un mapa."""
    dominio = entorno.dominio
    return (_cabecera(nombre_mundo, escenario)
            + _mundo_apertura(nombre_mundo, entorno)
            + _viento(escenario)
            + _escena(dominio)
            + _obstaculos(escenario, dominio)
            + _uav(dominio, entorno))


def main(argv=None) -> int:
    parser = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    parser.add_argument('--verificar', action='store_true',
                        help='no escribe; falla si algun SDF esta desfasado '
                             'respecto de su YAML')
    parser.add_argument('--tiempo-real', type=Path, metavar='DIR',
                        help='escribe en DIR copias con <real_time_factor>1, '
                             'para la GUI y para los scripts historicos que '
                             'corren el mundo libre contra el reloj de pared '
                             '(demo_zigzag_mapa1, verificar_viento_uav). NO '
                             'toca los mundos del repositorio.')
    args = parser.parse_args(argv)

    entorno = cargar_entorno_comun()
    desfasados = []

    for archivo_yaml, nombre_mundo in MAPAS:
        escenario = cargar_escenario(archivo_yaml, entorno)
        texto = generar_mundo(escenario, entorno, nombre_mundo)
        destino = DIRECTORIO_MUNDOS / f'{nombre_mundo}.sdf'

        if args.tiempo_real is not None:
            # Los mundos del benchmark van SIN tope (rtf_objetivo 0)
            # porque UAVEnv los avanza en lock-step. Un script que los
            # corre libres y mide contra el reloj de pared necesita el tope.
            args.tiempo_real.mkdir(parents=True, exist_ok=True)
            copia = args.tiempo_real / destino.name
            copia.write_text(re.sub(r'<real_time_factor>[^<]*</real_time_factor>',
                                    '<real_time_factor>1</real_time_factor>',
                                    texto))
            print(f'  {copia}  (copia a tiempo real)')
            continue

        if args.verificar:
            actual = destino.read_text() if destino.exists() else None
            if actual != texto:
                desfasados.append(destino.name)
                estado = 'DESFASADO' if actual is not None else 'NO EXISTE'
            else:
                estado = 'al dia'
            print(f'  {destino.name:14s} {estado}')
        else:
            destino.write_text(texto)
            n_obs = len(escenario.obstaculos)
            n_sobre = len(escenario.obstaculos_sobrevolables(entorno.dominio))
            print(f'  {destino.name:14s} escrito  '
                  f'({n_obs} obstaculos, {n_sobre} sobrevolables, '
                  f'k={escenario.viento.k_arrastre_uav})')

    if desfasados:
        print(f'\nERROR: {len(desfasados)} mundo(s) desfasados: '
              f'{", ".join(desfasados)}\n'
              'Corre `python3 scripts/generar_mundos.py` y comitea el '
              'resultado.', file=sys.stderr)
        return 1
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
