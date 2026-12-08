#!/usr/bin/env python3
"""Reproduce, sin Gazebo, las decisiones de una corrida formal a partir de su
serie .npz. Reconstruye cada Observacion con
las posiciones al final de cada paso, las lecturas del paso y el viento
regenerado desde la semilla del escenario, y exige que la estrategia tome las
MISMAS acciones (si no, la reconstruccion es incorrecta y se aborta).
Sirve para obtener la estimacion final del KLD y para cronometrar cada decision."""
import csv
import sys
import time
from pathlib import Path

import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "src" / "tesis_sim"))
from tesis_sim.config import cargar_entorno_comun, cargar_escenario, cargar_protocolo  # noqa
from tesis_sim.entorno import UAVEnv, Observacion  # noqa
from tesis_sim.piloto import PilotoIdeal  # noqa
from tesis_sim.semillas import ClaveCorrida, derivar  # noqa
from tesis_sim.estrategia import VistaMapa, filtrar_observacion  # noqa
from tesis_sim.episodio import crear_estrategia  # noqa

COMUN = cargar_entorno_comun()
PROTO = cargar_protocolo()
SERIES = RAIZ / "resultados/e6/formal/series"
_ENVS = {}


def entorno(m):
    if m not in _ENVS:
        esc = cargar_escenario(f"mapa_{m}.yaml", COMUN)
        _ENVS[m] = UAVEnv(esc, COMUN, PROTO, PilotoIdeal(COMUN.uav.velocidad_max_horizontal,
                                                           COMUN.uav.velocidad_max_vertical))
    return _ENVS[m]


def cfg_de(est):
    for c in PROTO.estrategias:
        if c.id == est:
            return c
    raise KeyError(est)


def reproducir(est, m, nivel, rep, *, cronometrar=False, carpeta=SERIES, sufijo="", tolerante=False):
    """Devuelve (estrategia ya reproducida, tiempos_por_decision, n_lecturas_acumuladas)."""
    ident = f"formal__mapa{m}__ruido{nivel}__{est}__rep{rep:03d}{sufijo}"
    d = np.load(carpeta / f"{ident}.npz")
    pasos, med, tr, acc = d["pasos"], d["mediciones"], d["trayectoria"], d["acciones"]
    env = entorno(m)
    clave = ClaveCorrida(estrategia=est, mapa_id=m, nivel_ruido_idx=nivel, repeticion=rep, fase="formal")
    env.reset(clave)
    assert np.allclose(env.fuente, d["fuente"]), "instancia distinta"
    cfg = cfg_de(est)
    estr = crear_estrategia(cfg)
    vista = VistaMapa.de_entorno(env, con_sensor=estr.usa_sensor)
    t0 = time.perf_counter()
    estr.reiniciar(vista, derivar(PROTO.semilla_maestra, clave).rng("politica"))
    estr.t_reinicio = time.perf_counter() - t0
    zt = {round(t, 6): z for t, _, _, z in tr}
    tiempos, nacum = [], []
    usadas = 1   # la lectura de partida (t = 0) es la primera fila de mediciones
    for k, a in enumerate(acc):
        t, x, y = pasos[k]
        if k == 0:
            muestras = ((float(med[0, 0]), float(med[0, 1])),)
            lectura = float(med[0, 1])
        else:
            t_prev = pasos[k - 1, 0]
            sel = (med[:, 0] > t_prev + 1e-9) & (med[:, 0] <= t + 1e-9)
            idx = np.flatnonzero(sel)
            # la primera fila de cada paso puede compartir instante con el fin del anterior
            muestras = tuple((float(a_), float(b_)) for a_, b_ in med[usadas:usadas + 0])
            muestras = tuple((float(a_), float(b_)) for a_, b_ in med[idx])
            lectura = muestras[-1][1] if muestras else float("nan")
        env.serie_viento.avanzar_hasta(float(t))
        z = zt.get(round(float(t), 6), COMUN.dominio.altitud_vuelo)
        obs = Observacion(posicion=(float(x), float(y), float(z)),
                          celda=env.dominio.celda_de((float(x), float(y))),
                          lectura=lectura, viento=env.serie_viento.actual(),
                          t=float(t), muestras=muestras)
        obs = filtrar_observacion(obs, estr.usa_sensor)
        t0 = time.perf_counter()
        r = int(estr.decidir(obs))
        tiempos.append(time.perf_counter() - t0)
        nacum.append(int(np.sum(med[:, 0] <= t + 1e-9)))
        if r != int(a):
            if tolerante:
                estr.discrepa_en = k
                return estr, np.array(tiempos[:-1]), np.array(nacum[:-1])
            raise RuntimeError(f"{ident}: decision {k} distinta ({r} vs {a})")
    return estr, np.array(tiempos), np.array(nacum)


if __name__ == "__main__":
    e, t, n = reproducir("kld_clustering", 2, 0, 1, cronometrar=True)
    print("ok", len(t), e.estimar_fuente())
    e, t, n = reproducir("polilla", 2, 0, 1)
    print("ok polilla", len(t))
    e, t, n = reproducir("dqn", 2, 0, 1)
    print("ok dqn", len(t))
