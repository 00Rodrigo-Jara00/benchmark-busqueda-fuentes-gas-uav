"""Proceso hijo que mide la memoria de una estrategia (``python -m``).

La cifra tiene que depender SOLO de la estrategia, no de quien pide medirla.
La primera version (``multiprocessing`` en modo ``spawn`` + ``ru_maxrss``) daba
~35 MB llamada desde un script sin ROS y ~61 MB desde uno con ROS 2, para
TODAS las estrategias. Se sumaban dos causas:

1. ``spawn`` re-importa en el hijo el programa que lo llamo (con rclpy, si es
   un script sobre Gazebo). Por eso ahora el hijo es un programa aparte
   (``python -m``) que recibe los datos por la entrada estandar.
2. ``ru_maxrss`` (ver abajo).

OJO: La cifra es ``VmHWM`` de ``/proc/self/status``, NO ``ru_maxrss``. En Linux
``ru_maxrss`` sobrevive al ``exec``: el hijo hereda como "maximo" la RSS que
tenia el PADRE al crearlo. Medido: la misma estrategia daba 31,2 MB llamada
desde un script sin ROS y 38,7 MB desde uno con ROS. ``VmHWM`` es el pico del
espacio de memoria del propio programa, que nace con el ``exec``.

Protocolo: lee por la entrada estandar un pickle con
``(cfg, clave, observaciones, acciones, mapa, semilla_maestra)``, reproduce la
corrida y escribe UNA linea JSON en la salida estandar:
``{"tipo": "ok", "rss": <bytes>}`` o ``{"tipo": "reproduccion"|"error", ...}``.
"""
import json
import pickle
import sys


def rss_pico_propio() -> int:
    """Pico de memoria fisica de ESTE programa (VmHWM), en bytes."""
    with open('/proc/self/status') as f:
        for linea in f:
            if linea.startswith('VmHWM:'):
                return int(linea.split()[1]) * 1024   # viene en kB
    raise RuntimeError('/proc/self/status no informa VmHWM (¿no es Linux?)')


def main() -> None:
    datos = pickle.load(sys.stdin.buffer)
    # Importar DESPUES de leer los datos no cambia nada (el pickle ya obliga a
    # cargar tesis_sim.config/entorno); lo que importa es que aqui no se cargue
    # nada que la estrategia no necesite.
    from tesis_sim.episodio import (
        ErrorDeReproduccion,
        crear_estrategia,
        reproducir,
    )
    cfg, clave, observaciones, acciones, mapa, maestra = datos
    try:
        reproducir(crear_estrategia(cfg), clave, observaciones, acciones,
                   mapa, maestra)
    except ErrorDeReproduccion as e:
        print(json.dumps({'tipo': 'reproduccion', 'mensaje': str(e)}))
        return
    except Exception as e:   # noqa: BLE001 — se re-lanza en el padre
        print(json.dumps({'tipo': 'error',
                          'mensaje': f'{type(e).__name__}: {e}'}))
        return
    print(json.dumps({'tipo': 'ok', 'rss': rss_pico_propio()}))


if __name__ == '__main__':
    main()
