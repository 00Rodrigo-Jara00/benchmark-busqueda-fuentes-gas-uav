#!/usr/bin/env python3
"""
Verificacion empirica del viento fisico sobre el X3 en mapa_1.sdf.

Responde tres preguntas que NO se pueden contestar leyendo el SDF:

  1. ¿El X3 siente el viento? (el <include> de Fuel NO lo sentia)
  2. ¿Puede sostener posicion con viento en contra?
  3. ¿Puede volar CONTRA el viento a velocidad_max_horizontal?

La tercera es la que valida el invariante de resolubilidad de config.py: si
k*(u + v_max) alcanzara el presupuesto de aceleracion del controlador, el UAV
no podria avanzar contra el viento y el escenario seria irresoluble para
CUALQUIER estrategia. El modo de falla no lanza ninguna excepcion — el UAV
simplemente deriva aguas abajo — asi que hay que medirlo.

METODOLOGIA: un solo proceso comanda y registra, sin
comandos manuales intercalados, para no repetir el artefacto del "salto
vertical" observado al comandar a mano.

Uso:
    # OJO: los mundos del benchmark van SIN tope de tiempo
    # real. Este script corre el mundo libre y mide contra el reloj de pared,
    # asi que necesita una copia CON tope:
    python3 scripts/generar_mundos.py --tiempo-real /tmp/mundos_rt
    ign gazebo -s -v 1 /tmp/mundos_rt/mapa_1.sdf &     # PAUSADO (sin -r)
    python3 scripts/verificar_viento_uav.py
"""
import math
import re
import subprocess
import sys
import tempfile
import time

MUNDO = 'mapa_1'
TOPICO_ENABLE = 'X3/enable'
TOPICO_TWIST = 'X3/gazebo/command/twist'
TOPICO_ODOM = '/model/X3/odometry'

# Por defecto, condiciones del Mapa 1. Se pueden sobreescribir por linea de
# comandos para medir tambien las condiciones de los Mapas 2 y 3 sin construir
# sus SDF todavia:  python3 verificar_viento_uav.py <u> <k> [nombre_mundo]
U_VIENTO = 2.0          # m/s, Mapa 1
K_ARRASTRE = 0.046      # s^-1, mapa_1.yaml
if len(sys.argv) >= 3:
    U_VIENTO = float(sys.argv[1])
    K_ARRASTRE = float(sys.argv[2])
if len(sys.argv) >= 4:
    MUNDO = sys.argv[3]
V_MAX_HORIZONTAL = 2.0  # m/s, entorno_comun.yaml
A_MAX_CONTROLADOR = 2.0  # m/s^2, <maximumLinearAcceleration> del SDF


def ign(*args, **kw):
    return subprocess.run(['ign', *args], capture_output=True, text=True, **kw)


def publicar(topico, tipo, mensaje, veces=1, pausa=0.05):
    """Publica en loop: un `ign topic -p` de un solo disparo puede morir antes
    de completar el handshake de discovery y perderse SIN error visible."""
    for _ in range(veces):
        ign('topic', '-t', topico, '-m', tipo, '-p', mensaje)
        time.sleep(pausa)


def comandar_velocidad(vx, vy, vz, veces=3):
    publicar(TOPICO_TWIST, 'ignition.msgs.Twist',
             f'linear: {{x:{vx}, y:{vy}, z:{vz}}}', veces=veces)


# OJO: SOSTEN DE ALTITUD. Comandar vz=0 NO mantiene la altura: para acelerar en
# horizontal el multirrotor se inclina, con lo que la componente vertical del
# empuje cae y el vehiculo se hunde. Como el controlador es de VELOCIDAD y no
# tiene realimentacion de posicion, esa perdida no se recupera nunca: en la
# primera version de esta medicion el X3 bajo de 11.0 a 6.3 m en 20 s.
#
# Eso contamina la medicion (a otra altura el estado del vehiculo es otro) y
# ademas rompe un invariante del benchmark: la altitud de vuelo es FIJA en 10 m
# (entorno_comun.yaml). Se cierra el lazo aqui con un proporcional sobre el
# error de altura. Es tambien lo que tendra que hacer UAVEnv.
ALTITUD_OBJETIVO = 10.0
GANANCIA_ALTITUD = 1.0          # s^-1
V_MAX_VERTICAL = 1.0            # m/s, entorno_comun.yaml


def vz_sosten(z_actual):
    """Velocidad vertical para sostener ALTITUD_OBJETIVO, acotada."""
    v = GANANCIA_ALTITUD * (ALTITUD_OBJETIVO - z_actual)
    return max(-V_MAX_VERTICAL, min(V_MAX_VERTICAL, v))


def parsear_odometria(texto):
    """Devuelve [(t, x, y, z, vx, vy, vz)] de un volcado de ign topic -e."""
    muestras = []
    for bloque in texto.split('header {'):
        m_sec = re.search(r'(?<!n)sec:\s*(\d+)', bloque)
        m_nsec = re.search(r'nsec:\s*(\d+)', bloque)
        m_pos = re.search(r'pose\s*{.*?position\s*{(.*?)}', bloque, re.S)
        m_vel = re.search(r'twist\s*{.*?linear\s*{(.*?)}', bloque, re.S)
        if not (m_sec and m_pos and m_vel):
            continue
        t = int(m_sec.group(1)) + (int(m_nsec.group(1)) if m_nsec else 0) * 1e-9

        def comp(txt, eje):
            m = re.search(rf'{eje}:\s*(-?[\d.eE+-]+)', txt)
            return float(m.group(1)) if m else 0.0

        muestras.append((
            t,
            comp(m_pos.group(1), 'x'), comp(m_pos.group(1), 'y'),
            comp(m_pos.group(1), 'z'),
            comp(m_vel.group(1), 'x'), comp(m_vel.group(1), 'y'),
            comp(m_vel.group(1), 'z'),
        ))
    return muestras


class Grabador:
    """Suscriptor de odometria en background."""

    def __init__(self):
        self.f = tempfile.NamedTemporaryFile('w+', suffix='.txt', delete=False)
        self.p = subprocess.Popen(
            ['ign', 'topic', '-e', '-t', TOPICO_ODOM],
            stdout=self.f, stderr=subprocess.DEVNULL, text=True)

    def leer(self):
        self.f.flush()
        with open(self.f.name) as fh:
            return parsear_odometria(fh.read())

    def ultima(self):
        """Ultima muestra, leyendo solo la cola del archivo (barato, se llama
        dentro del lazo de control a 5 Hz)."""
        self.f.flush()
        with open(self.f.name) as fh:
            try:
                fh.seek(0, 2)
                fh.seek(max(0, fh.tell() - 8000))
            except OSError:
                pass
            muestras = parsear_odometria(fh.read())
        return muestras[-1] if muestras else None

    def cerrar(self):
        self.p.terminate()
        self.p.wait(timeout=5)
        self.f.close()


def mantener(grabador, vx, duracion):
    """Comanda vx durante `duracion` segundos de reloj, sosteniendo altitud."""
    t_ini = time.time()
    while time.time() - t_ini < duracion:
        ultima = grabador.ultima()
        z = ultima[3] if ultima else ALTITUD_OBJETIVO
        comandar_velocidad(vx, 0.0, vz_sosten(z), veces=1)
        time.sleep(0.2)


def resumen(muestras, etiqueta):
    if not muestras:
        print(f'  {etiqueta}: SIN DATOS')
        return None
    t, x, y, z, vx, vy, vz = muestras[-1]
    print(f'  {etiqueta}: pos=({x:7.2f},{y:6.2f},{z:6.2f})  '
          f'vel=({vx:6.3f},{vy:6.3f},{vz:6.3f})')
    return muestras[-1]


def promedio_ventana(muestras, t_desde, t_hasta, indice):
    vals = [m[indice] for m in muestras if t_desde <= m[0] <= t_hasta]
    return sum(vals) / len(vals) if vals else float('nan')


def main():
    print('=' * 72)
    print('VERIFICACION DEL VIENTO FISICO SOBRE EL X3 — mapa_1.sdf')
    print('=' * 72)
    print(f'  viento u = {U_VIENTO} m/s en +x     k = {K_ARRASTRE} s^-1')
    print(f'  cota de resolubilidad: k*(u+v_max) = '
          f'{K_ARRASTRE * (U_VIENTO + V_MAX_HORIZONTAL):.3f} m/s^2 '
          f'< {A_MAX_CONTROLADOR} m/s^2 del controlador')
    print()

    grabador = Grabador()
    time.sleep(3)  # discovery

    # El controlador nace DESHABILITADO. Hay que habilitarlo ANTES de comandar.
    publicar(TOPICO_ENABLE, 'ignition.msgs.Boolean', 'data: true', veces=15)
    comandar_velocidad(0.0, 0.0, 0.0, veces=5)

    ign('service', '-s', f'/world/{MUNDO}/control',
        '--reqtype', 'ignition.msgs.WorldControl',
        '--reptype', 'ignition.msgs.Boolean', '--timeout', '3000',
        '--req', 'pause: false')

    # ---- FASE 1: hover con viento -----------------------------------------
    print('FASE 1 — hover (velocidad comandada cero) durante 20 s')
    print('  Esperado: el controlador es de VELOCIDAD, no de posicion, asi que')
    print('  debe llevar v -> 0 pese al viento. Sin realimentacion de posicion,')
    print('  la deriva del transitorio inicial no se corrige nunca.')
    mantener(grabador, 0.0, 20)
    m1 = grabador.leer()
    fin1 = resumen(m1, 'tras 20 s de hover')
    if not fin1:
        grabador.cerrar()
        sys.exit('FALLO: no llego odometria. ¿Esta corriendo mapa_1.sdf?')
    t_fin1 = fin1[0]
    vx_hover = promedio_ventana(m1, t_fin1 - 5, t_fin1, 4)
    print(f'  vx medio de los ultimos 5 s: {vx_hover:+.4f} m/s')

    # ---- FASE 2: volar CONTRA el viento -----------------------------------
    print()
    print(f'FASE 2 — volar contra el viento a {V_MAX_HORIZONTAL} m/s (-x), 20 s')
    print('  Es la prueba dura: aqui la velocidad relativa al aire es maxima')
    print(f'  ({U_VIENTO + V_MAX_HORIZONTAL} m/s) y el viento exige el maximo al')
    print('  controlador.')
    mantener(grabador, -V_MAX_HORIZONTAL, 20)
    m2 = grabador.leer()
    fin2 = resumen(m2, 'tras 20 s contra el viento')
    t_fin2 = fin2[0]
    vx_contra = promedio_ventana(m2, t_fin2 - 8, t_fin2, 4)
    print(f'  vx medio de los ultimos 8 s: {vx_contra:+.4f} m/s '
          f'(objetivo {-V_MAX_HORIZONTAL:+.1f})')

    # ---- FASE 3: volar A FAVOR del viento ---------------------------------
    print()
    print(f'FASE 3 — volar a favor del viento a {V_MAX_HORIZONTAL} m/s (+x), 15 s')
    print('  Control de simetria: a favor el viento AYUDA, asi que el error de')
    print('  seguimiento deberia ser menor o igual que en la fase 2.')
    mantener(grabador, +V_MAX_HORIZONTAL, 15)
    m3 = grabador.leer()
    fin3 = resumen(m3, 'tras 15 s a favor')
    t_fin3 = fin3[0]
    vx_favor = promedio_ventana(m3, t_fin3 - 6, t_fin3, 4)
    print(f'  vx medio de los ultimos 6 s: {vx_favor:+.4f} m/s '
          f'(objetivo {+V_MAX_HORIZONTAL:+.1f})')

    comandar_velocidad(0.0, 0.0, 0.0, veces=5)  # el plugin no tiene watchdog
    grabador.cerrar()

    # ---- VEREDICTO ---------------------------------------------------------
    print()
    print('=' * 72)
    print('VEREDICTO')
    print('=' * 72)
    err_contra = abs(vx_contra - (-V_MAX_HORIZONTAL))
    err_favor = abs(vx_favor - V_MAX_HORIZONTAL)
    print(f'  deriva en hover        {vx_hover:+.4f} m/s')
    print(f'  contra el viento       {vx_contra:+.4f} m/s  (error {err_contra:.4f})')
    print(f'  a favor del viento     {vx_favor:+.4f} m/s  (error {err_favor:.4f})')
    if abs(vx_contra) > 1e-6:
        print(f'  anisotropia favor/contra  {abs(vx_favor / vx_contra):.2f}x')
    print()

    # CRITERIO 1 — el unico que decide si el escenario es RESOLUBLE.
    # Basta con que el UAV logre avanzar contra el viento; cuanto, es
    # dificultad del escenario, no imposibilidad. Se exige un margen del 20% de
    # la velocidad comandada para no declarar viable un avance que el ruido de
    # medicion podria estar inventando.
    puede_avanzar = vx_contra < -0.2 * V_MAX_HORIZONTAL
    print(f'  [{"OK " if puede_avanzar else "FALLA"}] avanza contra el viento '
          f'({abs(vx_contra) / V_MAX_HORIZONTAL * 100:.0f}% de lo comandado)')

    # CRITERIO 2 — NO es un criterio de aprobacion, es una CARACTERIZACION.
    # Comandar velocidad cero no sostiene posicion, porque el controlador es de
    # velocidad y no tiene accion integral: queda un error permanente igual a la
    # deriva de arriba. Se reporta cuanto se iria el UAV en una corrida completa
    # para dimensionar el problema.
    T_MAX = 300.0   # s, protocolo.yaml
    LADO_OMEGA = 60.0
    deriva_total = abs(vx_hover) * T_MAX
    print(f'  [INFO] con velocidad comandada cero el UAV derivaria '
          f'{deriva_total:.0f} m en los {T_MAX:.0f} s de una corrida '
          f'({deriva_total / LADO_OMEGA:.1f} veces el lado de Omega)')
    print()
    if puede_avanzar:
        print('  => Escenario RESOLUBLE: el viento perturba sin impedir el vuelo.')
    else:
        print('  => Escenario IRRESOLUBLE: el UAV no puede remontar el viento. '
              'Ninguna estrategia podria resolverlo. Revisar k_arrastre_uav.')
    print('  => OJO: UAVEnv NO puede sostener posicion comandando velocidad cero: '
          'necesita lazo cerrado de POSICION, igual que el sosten de altitud '
          'de este script.')


if __name__ == '__main__':
    main()
