#!/usr/bin/env python3
"""Barrido numerico para calibrar el modelo de dispersion del Mapa 1.

Cerro las decisiones de modelado 1 y 2 que quedaban abiertas:
los coeficientes de dispersion y la altura de la fuente.
La calibracion se hizo con evidencia numerica y no a ojo, para que los valores
adoptados sean defendibles en el texto de la tesis.

VALORES ADOPTADOS:

* ``sigma_y = 0.22*x^0.90``, ``sigma_z = 0.20*x^1.10``, declarados parametro de
  diseño del benchmark bajo el criterio de que ``x*`` mas la region valida de
  la fuente quede contenida en Omega;
* ``fuente.altura = 0.0`` (emision superficial);
* ``dispersion.reflexion_suelo = true``, que con ``H = 0`` equivale a la
  Ecuacion 7 multiplicada por 2 y conserva la masa.

El script se conserva porque es lo que produce la evidencia citable en el
documento final y porque cualquier recalibracion futura debe volver a pasar por
el mismo tamiz. Los tests de ``test_dispersion.py`` fijan las conclusiones.

El criterio de calibracion NO es "que la pluma se vea bonita", sino que el
escenario sea **informativo como problema de busqueda**:

* si la region detectable es demasiado pequeña, el problema degenera en una
  busqueda a ciegas y las seis estrategias empatan cerca de cero: el benchmark
  pierde poder para discriminar entre familias, que es exactamente lo que la
  hipotesis afirma que puede hacer;
* si es demasiado grande, cualquier ascenso de gradiente resuelve el escenario
  y vuelve a empatarlas, ahora cerca de uno.

Uso::

    python3 scripts/calibracion_dispersion.py            # tablas
    python3 scripts/calibracion_dispersion.py --figura   # + figura en docs/figuras/
"""

from __future__ import annotations

import argparse
import math
import sys
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(RAIZ / 'src' / 'tesis_sim'))

from tesis_sim.config import cargar_entorno_comun, cargar_escenario  # noqa: E402
from tesis_sim.dispersion import (  # noqa: E402
    VientoInstantaneo,
    campo_en_plano,
    concentracion,
    viento_nominal,
)

# Numero de desviaciones de ruido por encima del cual una lectura se considera
# detectable. k=3 es el criterio habitual de limite de deteccion instrumental:
# con ruido gaussiano, la probabilidad de superarlo por azar es ~0.13%.
K_DETECCION = 3.0

# Posiciones de fuente que se examinan dentro de la region valida de barlovento.
# El caso critico es x_s = -5: deja solo 35 m de recorrido aguas abajo dentro de
# Omega, asi que es el que acota el diseño.
X_FUENTE_EXAMINADAS = (-25.0, -15.0, -5.0)


def perfil_en_eje(x_downwind, *, altura_fuente, dispersion, viento,
                  reflexion_suelo, altitud_vuelo):
    """C(x) sobre el eje de la pluma, a la altitud de vuelo."""
    return concentracion(x_downwind, 0.0, altitud_vuelo,
                         fuente=(0.0, 0.0),
                         altura_fuente=altura_fuente,
                         dispersion=dispersion,
                         viento=viento,
                         reflexion_suelo=reflexion_suelo)


def diagnostico_altura(h, *, escenario, dominio, reflexion_suelo):
    """Metricas de calibracion para una altura de fuente dada."""
    disp = escenario.dispersion
    viento = viento_nominal(escenario.viento)
    z_vuelo = dominio.altitud_vuelo

    # Perfil fino sobre el eje, hasta la maxima distancia util del dominio.
    xs = np.linspace(0.1, dominio.Lx, 4000)
    perfil = perfil_en_eje(xs, altura_fuente=h, dispersion=disp, viento=viento,
                           reflexion_suelo=reflexion_suelo,
                           altitud_vuelo=z_vuelo)

    # c_referencia del sensor y umbral de deteccion derivado de ella.
    d_ref = escenario.sensor.punto_referencia_downwind
    c_ref = float(perfil_en_eje(d_ref, altura_fuente=h, dispersion=disp,
                                viento=viento, reflexion_suelo=reflexion_suelo,
                                altitud_vuelo=z_vuelo))
    sigma_n = escenario.sensor.sigma_n * c_ref
    umbral = K_DETECCION * sigma_n

    i_max = int(np.argmax(perfil))
    x_max = float(xs[i_max])
    c_max = float(perfil[i_max])

    # Zona muerta: tramo aguas abajo, sobre el propio eje, donde la pluma aun no
    # ha difundido hasta el plano de vuelo y la lectura es indistinguible del
    # ruido. Es el defecto que hace fracasar al seguimiento de gradiente.
    sobre_umbral = perfil >= umbral
    x_deteccion = float(xs[np.argmax(sobre_umbral)]) if sobre_umbral.any() else math.nan

    # Fraccion del dominio detectable, evaluada en los centros de celda de la
    # grilla 30x30 que usa el benchmark, para cada posicion de fuente.
    fracciones = []
    for x_s in X_FUENTE_EXAMINADAS:
        _, _, campo = campo_en_plano(dominio,
                                     fuente=(x_s, 0.0),
                                     altura_fuente=h,
                                     dispersion=disp,
                                     viento=viento,
                                     reflexion_suelo=reflexion_suelo)
        fracciones.append(float((campo >= umbral).mean()))

    return {
        'h': h,
        'c_ref': c_ref,
        'umbral': umbral,
        'x_max': x_max,
        'c_max': c_max,
        'razon_max_ref': c_max / c_ref if c_ref > 0 else math.nan,
        'x_deteccion': x_deteccion,
        'fracciones': fracciones,
    }


def imprimir_tabla(filas, titulo, reflexion_suelo):
    print()
    print('=' * 100)
    print(f'{titulo}   (reflexion_suelo={reflexion_suelo})')
    print('=' * 100)
    encabezado = (f"{'H [m]':>6} {'c_ref':>11} {'umbral 3σ':>11} "
                  f"{'x* [m]':>8} {'C(x*)':>11} {'C*/c_ref':>9} "
                  f"{'x_det [m]':>10} " +
                  ' '.join(f'{f"det@xs={x:.0f}":>13}' for x in X_FUENTE_EXAMINADAS))
    print(encabezado)
    print('-' * len(encabezado))
    for r in filas:
        detecciones = ' '.join(f'{100 * f:12.1f}%' for f in r['fracciones'])
        x_det = f"{r['x_deteccion']:10.1f}" if not math.isnan(r['x_deteccion']) else f"{'--':>10}"
        print(f"{r['h']:6.1f} {r['c_ref']:11.4e} {r['umbral']:11.4e} "
              f"{r['x_max']:8.1f} {r['c_max']:11.4e} {r['razon_max_ref']:9.2f} "
              f"{x_det} {detecciones}")


def analisis_gradiente(escenario, dominio, h, reflexion_suelo):
    """Verifica si el gradiente sobre el eje apunta hacia la fuente.

    Con la fuente por debajo del plano de vuelo, C sobre el eje NO decrece de
    forma monotona con la distancia: crece hasta que la pluma difunde hasta la
    altitud de vuelo y solo despues decae. En el tramo inicial el gradiente
    apunta en sentido contrario a la fuente, de modo que un algoritmo de ascenso
    de gradiente es empujado AGUAS ABAJO, alejandose. No es un defecto numerico:
    es fisica de pluma elevada, y define una dificultad real del escenario que
    debe quedar documentada como propiedad del benchmark.
    """
    disp = escenario.dispersion
    viento = viento_nominal(escenario.viento)
    xs = np.linspace(0.1, dominio.Lx, 4000)
    perfil = perfil_en_eje(xs, altura_fuente=h, dispersion=disp, viento=viento,
                           reflexion_suelo=reflexion_suelo,
                           altitud_vuelo=dominio.altitud_vuelo)
    x_max = float(xs[int(np.argmax(perfil))])

    d_ref = escenario.sensor.punto_referencia_downwind
    c_ref = float(perfil_en_eje(d_ref, altura_fuente=h, dispersion=disp,
                                viento=viento, reflexion_suelo=reflexion_suelo,
                                altitud_vuelo=dominio.altitud_vuelo))
    umbral = K_DETECCION * escenario.sensor.sigma_n * c_ref

    detectable = perfil >= umbral
    x_det = float(xs[np.argmax(detectable)]) if detectable.any() else math.nan
    # Tramo con señal utilizable pero gradiente que apunta al reves.
    engañoso = float(max(0.0, x_max - x_det)) if not math.isnan(x_det) else math.nan

    print()
    print('-' * 100)
    print(f'Estructura del gradiente sobre el eje (H = {h:.1f} m, '
          f'reflexion_suelo={reflexion_suelo})')
    print('-' * 100)
    print(f'  Primer punto detectable aguas abajo   x_det = {x_det:.1f} m')
    print(f'  Maximo de concentracion al vuelo      x*    = {x_max:.1f} m')
    print(f'  Tramo con gradiente ENGAÑOSO          Δx    = {engañoso:.1f} m')
    print('  En [x_det, x*] la señal es detectable pero crece aguas abajo: el')
    print('  ascenso de gradiente se aleja de la fuente. Es una dificultad real')
    print('  del escenario, no un artefacto numerico.')


def barrido_sigma(escenario, dominio, h, reflexion_suelo):
    """Sensibilidad de la detectabilidad a los coeficientes de dispersion.

    Sostiene la decision 1: si se declaran los coeficientes como parametro de
    diseño del benchmark en vez de copiarlos de una tabla de Pasquill-Gifford
    extrapolada, hace falta un criterio explicito de calibracion. El criterio
    adoptado es la **fraccion detectable del dominio**, y este barrido muestra
    a que es y a que no es sensible.
    """
    from dataclasses import replace

    disp_base = escenario.dispersion
    viento = viento_nominal(escenario.viento)
    d_ref = escenario.sensor.punto_referencia_downwind

    print()
    print('=' * 100)
    print(f'Sensibilidad a los coeficientes de dispersion   '
          f'(H={h:.1f} m, reflexion_suelo={reflexion_suelo})')
    print('=' * 100)
    encabezado = (f"{'a_z':>6} {'b_z':>6} {'σ_z(30m)':>10} {'x* [m]':>8} "
                  f"{'x_det [m]':>10} " +
                  ' '.join(f'{f"det@xs={x:.0f}":>13}' for x in X_FUENTE_EXAMINADAS))
    print(encabezado)
    print('-' * len(encabezado))

    for a_z, b_z in ((0.10, 1.10), (0.15, 1.10), (0.20, 1.10), (0.30, 1.10),
                     (0.40, 1.10), (0.20, 0.90), (0.20, 1.30)):
        disp = replace(disp_base, sigma_z=(a_z, b_z))
        sz30 = disp.sigma(30.0)[1]

        xs = np.linspace(0.1, dominio.Lx, 4000)
        perfil = perfil_en_eje(xs, altura_fuente=h, dispersion=disp,
                               viento=viento, reflexion_suelo=reflexion_suelo,
                               altitud_vuelo=dominio.altitud_vuelo)
        x_max = float(xs[int(np.argmax(perfil))])
        c_ref = float(perfil_en_eje(d_ref, altura_fuente=h, dispersion=disp,
                                    viento=viento, reflexion_suelo=reflexion_suelo,
                                    altitud_vuelo=dominio.altitud_vuelo))
        umbral = K_DETECCION * escenario.sensor.sigma_n * c_ref
        detectable = perfil >= umbral
        x_det = float(xs[np.argmax(detectable)]) if detectable.any() else math.nan

        fracciones = []
        for x_s in X_FUENTE_EXAMINADAS:
            _, _, campo = campo_en_plano(dominio, fuente=(x_s, 0.0),
                                         altura_fuente=h, dispersion=disp,
                                         viento=viento,
                                         reflexion_suelo=reflexion_suelo)
            fracciones.append(float((campo >= umbral).mean()))

        det = ' '.join(f'{100 * f:12.1f}%' for f in fracciones)
        x_det_s = f'{x_det:10.1f}' if not math.isnan(x_det) else f"{'--':>10}"
        marca = '  <- actual' if (a_z, b_z) == tuple(disp_base.sigma_z) else ''
        print(f'{a_z:6.2f} {b_z:6.2f} {sz30:10.2f} {x_max:8.1f} {x_det_s} {det}{marca}')


def comparacion_mapas(entorno, h, reflexion_suelo):
    """Comparabilidad entre escenarios bajo la definicion relativa de sigma_n.

    El ruido se especifica como fraccion de ``c_ref`` justamente para que la
    relacion señal/ruido sea comparable entre mapas pese a que ``u`` cambie.
    Esta tabla verifica que la construccion hace lo que promete: la
    detectabilidad debe degradarse por el aumento de ``sigma_n``, NO por el
    cambio de viento.

    Advertencia: se evalua sin obstaculos ni sombra quimica (aun no
    implementadas), de modo que para los Mapas 2 y 3 esto es una **cota
    superior** de la detectabilidad, no su valor final.
    """
    dominio = entorno.dominio
    print()
    print('=' * 100)
    print(f'Comparabilidad entre mapas   (H={h:.1f} m, '
          f'reflexion_suelo={reflexion_suelo}, SIN obstaculos ni sombra)')
    print('=' * 100)
    encabezado = (f"{'mapa':>5} {'u [m/s]':>8} {'σ_n':>7} {'c_ref':>11} "
                  f"{'umbral':>11} {'x* [m]':>8} {'x_det':>8} " +
                  ' '.join(f'{f"det@xs={x:.0f}":>13}' for x in X_FUENTE_EXAMINADAS))
    print(encabezado)
    print('-' * len(encabezado))

    for nombre in ('mapa_1.yaml', 'mapa_2.yaml', 'mapa_3.yaml'):
        esc = cargar_escenario(nombre, entorno)
        # Viento nominal sin la componente estocastica: aisla el efecto de u.
        viento = VientoInstantaneo(u=esc.viento.u, direccion=esc.viento.direccion)
        disp = esc.dispersion
        d_ref = esc.sensor.punto_referencia_downwind

        xs = np.linspace(0.1, dominio.Lx, 4000)
        perfil = perfil_en_eje(xs, altura_fuente=h, dispersion=disp,
                               viento=viento, reflexion_suelo=reflexion_suelo,
                               altitud_vuelo=dominio.altitud_vuelo)
        x_max = float(xs[int(np.argmax(perfil))])
        c_ref = float(perfil_en_eje(d_ref, altura_fuente=h, dispersion=disp,
                                    viento=viento, reflexion_suelo=reflexion_suelo,
                                    altitud_vuelo=dominio.altitud_vuelo))
        umbral = K_DETECCION * esc.sensor.sigma_n * c_ref
        detectable = perfil >= umbral
        x_det = float(xs[np.argmax(detectable)]) if detectable.any() else math.nan

        fracciones = []
        for x_s in X_FUENTE_EXAMINADAS:
            _, _, campo = campo_en_plano(dominio, fuente=(x_s, 0.0),
                                         altura_fuente=h, dispersion=disp,
                                         viento=viento,
                                         reflexion_suelo=reflexion_suelo)
            fracciones.append(float((campo >= umbral).mean()))

        det = ' '.join(f'{100 * f:12.1f}%' for f in fracciones)
        x_det_s = f'{x_det:8.1f}' if not math.isnan(x_det) else f"{'--':>8}"
        print(f'{esc.id:5d} {esc.viento.u:8.1f} {esc.sensor.sigma_n:7.2f} '
              f'{c_ref:11.4e} {umbral:11.4e} {x_max:8.1f} {x_det_s} {det}')


def figura(escenario, dominio, h, reflexion_suelo, destino: Path):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt

    disp = escenario.dispersion
    viento = viento_nominal(escenario.viento)
    x_s = -15.0

    # Campo continuo, mas fino que la grilla, solo para la figura.
    xs = np.linspace(*dominio.limites_gazebo[:2], 600)
    ys = np.linspace(*dominio.limites_gazebo[2:], 600)
    X, Y = np.meshgrid(xs, ys, indexing='ij')
    C = concentracion(X, Y, dominio.altitud_vuelo,
                      fuente=(x_s, 0.0), altura_fuente=h,
                      dispersion=disp, viento=viento,
                      reflexion_suelo=reflexion_suelo)

    d_ref = escenario.sensor.punto_referencia_downwind
    c_ref = float(concentracion(x_s + d_ref, 0.0, dominio.altitud_vuelo,
                                fuente=(x_s, 0.0), altura_fuente=h,
                                dispersion=disp, viento=viento,
                                reflexion_suelo=reflexion_suelo))
    umbral = K_DETECCION * escenario.sensor.sigma_n * c_ref

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2))

    im = ax1.pcolormesh(X, Y, C, shading='auto', cmap='viridis')
    ax1.contour(X, Y, C, levels=[umbral], colors='white', linewidths=1.4)
    ax1.plot(x_s, 0.0, marker='*', color='red', markersize=16,
             markeredgecolor='white', label='fuente $s^*$')
    ax1.set_xlabel('x [m] (Gazebo)')
    ax1.set_ylabel('y [m] (Gazebo)')
    ax1.set_title(f'$C(x,y,z={dominio.altitud_vuelo:.0f}\\,$m$)$, '
                  f'$H={h:.0f}$ m, $u={viento.u:.0f}$ m/s')
    ax1.set_aspect('equal')
    ax1.legend(loc='upper left')
    fig.colorbar(im, ax=ax1, label='C [mol/m$^3$]')

    xd = np.linspace(0.1, dominio.Lx, 2000)
    perfil = concentracion(x_s + xd, 0.0, dominio.altitud_vuelo,
                           fuente=(x_s, 0.0), altura_fuente=h,
                           dispersion=disp, viento=viento,
                           reflexion_suelo=reflexion_suelo)
    ax2.plot(xd, perfil, color='#2b6cb0', linewidth=2, label='$C$ sobre el eje')
    ax2.axhline(umbral, color='crimson', linestyle='--', linewidth=1.2,
                label=f'umbral de deteccion ({K_DETECCION:.0f}$\\sigma_n$)')
    x_max = float(xd[int(np.argmax(perfil))])
    ax2.axvline(x_max, color='gray', linestyle=':', linewidth=1.2,
                label=f'maximo al vuelo ($x^*={x_max:.0f}$ m)')
    ax2.set_xlabel('distancia aguas abajo de la fuente [m]')
    ax2.set_ylabel('C [mol/m$^3$]')
    ax2.set_title('Perfil longitudinal en el plano de vuelo')
    ax2.legend()
    ax2.grid(alpha=0.3)

    fig.tight_layout()
    destino.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(destino, dpi=150)
    print(f'\nFigura guardada en {destino}')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--mapa', default='mapa_1.yaml')
    parser.add_argument('--figura', action='store_true',
                        help='genera la figura de calibracion')
    parser.add_argument('--h-figura', type=float, default=0.0,
                        help='altura de fuente para la figura y los analisis '
                             'de detalle (por defecto, la adoptada)')
    args = parser.parse_args()

    entorno = cargar_entorno_comun()
    escenario = cargar_escenario(args.mapa, entorno)
    dominio = entorno.dominio

    print(f'Escenario: mapa {escenario.id} ({escenario.nombre})')
    print(f'  Omega = {dominio.Lx:.0f} x {dominio.Ly:.0f} m, '
          f'grilla {dominio.n_celdas[0]}x{dominio.n_celdas[1]}, '
          f'altitud de vuelo {dominio.altitud_vuelo:.0f} m')
    print(f'  viento u = {escenario.viento.u:.1f} m/s, '
          f'Q = {escenario.dispersion.Q:.1f} mol/s')
    print(f'  sigma_y = {escenario.dispersion.sigma_y[0]}*x^{escenario.dispersion.sigma_y[1]}, '
          f'sigma_z = {escenario.dispersion.sigma_z[0]}*x^{escenario.dispersion.sigma_z[1]}')
    print(f'  sigma_n = {100 * escenario.sensor.sigma_n:.0f}% de c_ref '
          f'(c_ref a {escenario.sensor.punto_referencia_downwind:.0f} m aguas abajo)')

    alturas = [0.0, 1.0, 2.0, 3.0, 4.0, 5.0, 6.0, 8.0, 10.0]
    for reflexion in (False, True):
        filas = [diagnostico_altura(h, escenario=escenario, dominio=dominio,
                                    reflexion_suelo=reflexion)
                 for h in alturas]
        imprimir_tabla(filas, 'Barrido de altura de fuente H', reflexion)

    barrido_sigma(escenario, dominio, args.h_figura, True)
    comparacion_mapas(entorno, args.h_figura, True)
    analisis_gradiente(escenario, dominio, args.h_figura, True)

    if args.figura:
        figura(escenario, dominio, args.h_figura, True,
               RAIZ / 'docs' / 'figuras' / 'calibracion_dispersion_mapa1.png')
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
