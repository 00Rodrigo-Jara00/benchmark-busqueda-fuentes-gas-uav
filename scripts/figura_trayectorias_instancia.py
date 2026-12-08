#!/usr/bin/env python3
"""Figura de las seis estrategias sobre una
MISMA instancia formal, con trayectorias reales leidas de las series .npz.
Regla de seleccion (declarada en el pie): Mapa 2, ruido nominal, instancias
con al menos dos exitos y dos fracasos entre las seis estrategias (16 de 30);
se toma la de distancia inicial mediana (la menor de las dos centrales):
repeticion 3, 28,0 m.
Fondo: concentracion media a 10 m durante los 300 s (viento variable), en
unidades de sigma_eps. Puntos naranjas: pasos cuyo promedio de lecturas supera
el umbral de deteccion de la polilla, eta (Ec. umbral_promedio)."""
import csv
import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.colors import LogNorm
from matplotlib.patches import Rectangle, Circle, Patch
from matplotlib.lines import Line2D

RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from reproducir_desde_series import reproducir, entorno, PROTO, COMUN  # noqa
from tesis_sim.semillas import ClaveCorrida  # noqa
from tesis_sim.estrategia import FichaSensor  # noqa

plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom",
                     "mathtext.rm": "Arial", "mathtext.it": "Arial:italic",
                     "pdf.fonttype": 42, "font.size": 7})
MAPA, REP = 2, 3
SALIDA = RAIZ / "resultados" / "figuras_resultados"
SALIDA.mkdir(parents=True, exist_ok=True)
SER = RAIZ / "resultados/e6/formal/series"
tabla = {f["identificador"]: f for f in csv.DictReader(open(RAIZ / "resultados/e6/formal/tabla.csv"))}
dom = COMUN.dominio
x0, y0 = dom.origen_gazebo
x1, y1 = x0 + dom.Lx, y0 + dom.Ly
delta = PROTO.delta
env = entorno(MAPA)
esc = env.escenario
env.reset(ClaveCorrida(estrategia="polilla", mapa_id=MAPA, nivel_ruido_idx=0, repeticion=REP, fase="formal"))
ficha = FichaSensor.de_sensor(env.sensor)
sig = env.sensor.sigma
fuente = np.array(env.fuente)

# campo medio de los 300 s
xs = np.linspace(x0 + 0.1, x1 - 0.1, 200)
X, Y = np.meshgrid(xs, xs, indexing="ij")
acum = np.zeros_like(X)
ts = np.arange(0.0, 300.01, 5.0)
for t in ts:
    env.serie_viento.avanzar_hasta(float(t))
    acum += np.asarray(env.sensor.concentracion_en(X, Y, viento=env.serie_viento))
c = acum / len(ts) / sig
for o in esc.obstaculos:   # dentro de un bloqueante no se vuela: sin color
    if o.bloquea_navegacion(dom.altitud_vuelo):
        if o.tipo == "caja":
            c[(np.abs(X - o.centro[0]) <= o.dim[0] / 2) & (np.abs(Y - o.centro[1]) <= o.dim[1] / 2)] = np.nan
        else:
            c[np.hypot(X - o.centro[0], Y - o.centro[1]) <= o.radio] = np.nan

ESTR = [("lawnmower", "Cobertura sistemática"), ("trayectoria_predefinida", "Trayectoria predefinida"),
        ("random_walk", "Búsqueda aleatoria"), ("polilla", "Polilla"), ("dqn", "DQN"),
        ("kld_clustering", "KLD con clustering")]
fig, axs = plt.subplots(2, 3, figsize=(6.3, 4.75))
fig.subplots_adjust(left=0.02, right=0.98, top=0.95, bottom=0.13, wspace=0.05, hspace=0.17)
norm = LogNorm(0.5, 30)
info = []
for k, (ax, (est, nombre)) in enumerate(zip(axs.ravel(), ESTR)):
    ident = f"formal__mapa{MAPA}__ruido0__{est}__rep{REP:03d}"
    f = tabla[ident]
    d = np.load(SER / f"{ident}.npz")
    tr, med, pasos = d["trayectoria"], d["mediciones"], d["pasos"]
    cm = np.where(c >= 0.5, c, np.nan)
    ax.pcolormesh(xs, xs, np.clip(cm, 0.5, 30).T, cmap="Greys", norm=norm, shading="auto",
                  rasterized=True, zorder=0, alpha=0.85)
    ax.contour(xs, xs, np.nan_to_num(c).T, levels=[3.0], colors="#777777", linewidths=0.4, zorder=1)
    for o in esc.obstaculos:
        bloq = o.bloquea_navegacion(dom.altitud_vuelo)
        e = dict(facecolor="#4a5563" if bloq else "none", edgecolor="#4a5563", lw=0.5,
                 zorder=2, hatch=None if bloq else "//////")
        if o.tipo == "caja":
            ax.add_patch(Rectangle((o.centro[0] - o.dim[0] / 2, o.centro[1] - o.dim[1] / 2), o.dim[0], o.dim[1], **e))
        else:
            ax.add_patch(Circle(o.centro, o.radio, **e))
    ax.add_patch(Circle(fuente, delta, facecolor="#f6d5d1", edgecolor="#c0392b", lw=0.7, zorder=3))
    ax.plot(tr[:, 1], tr[:, 2], color="#1f5fa8", lw=0.6, zorder=4)
    usa = est in ("polilla", "dqn", "kld_clustering")
    ndet = 0
    if usa:
        for j in range(1, len(pasos)):
            sel = (med[:, 0] > pasos[j - 1, 0] + 1e-9) & (med[:, 0] <= pasos[j, 0] + 1e-9)
            z = med[sel, 1]
            if len(z) and z.mean() > ficha.umbral_promedio(len(z)):
                ax.plot(pasos[j, 1], pasos[j, 2], "o", ms=2.2, color="#e67e22", mec="none", zorder=5)
                ndet += 1
    ax.plot(tr[0, 1], tr[0, 2], "o", ms=4, color="#2e8b3e", zorder=6)
    ax.plot(tr[-1, 1], tr[-1, 2], "s", ms=3.2, color="#1f5fa8", zorder=6)
    ax.plot(*fuente, "*", ms=7, color="#c0392b", zorder=7)
    est_txt = ""
    if est == "kld_clustering":
        e_, _, _ = reproducir(est, MAPA, 0, REP)
        sx, sy = e_.estimar_fuente()
        ax.plot(sx, sy, "X", ms=5.5, color="#8e44ad", mec="white", mew=0.4, zorder=8)
        est_txt = f", estimación a {np.hypot(sx - fuente[0], sy - fuente[1]):.1f} m"
    exito = f["exito"] == "True"
    res = f"éxito en {float(f['t_loc']):.0f} s" if exito else "fracaso (300 s)"
    ax.set_title(f"({'abcdef'[k]}) {nombre}: {res}", fontsize=6.8, pad=2)
    ax.set_xlim(x0, x1); ax.set_ylim(y0, y1); ax.set_aspect("equal")
    ax.set_xticks([]); ax.set_yticks([])
    for s_ in ax.spines.values():
        s_.set_linewidth(0.5); s_.set_color("#5f6b7a")
    info.append((est, exito, f["t_final"], f["longitud"], f["cobertura"], f["distancia_final"], ndet, est_txt))
# flecha del viento medio
axs[0, 2].annotate("", xy=(-17, 26), xytext=(-27, 26), arrowprops=dict(arrowstyle="-|>", color="#2f5d8a", lw=1.0), zorder=9)
axs[0, 2].text(-27, 22.5, "viento", fontsize=5.5, color="#2f5d8a", zorder=9)
ley = [Line2D([], [], color="#1f5fa8", lw=0.8),
       Line2D([], [], marker="o", ls="", color="#2e8b3e", ms=4),
       Line2D([], [], marker="s", ls="", color="#1f5fa8", ms=3.2),
       Line2D([], [], marker="*", ls="", color="#c0392b", ms=7),
       Patch(facecolor="#f6d5d1", edgecolor="#c0392b"),
       Line2D([], [], marker="o", ls="", color="#e67e22", ms=3),
       Line2D([], [], marker="X", ls="", color="#8e44ad", ms=5),
       Patch(facecolor="#4a5563"), Patch(facecolor="none", edgecolor="#4a5563", hatch="//////"),
       Patch(facecolor="#8a8a8a"), Line2D([], [], color="#777777", lw=0.5)]
fig.legend(ley, ["trayectoria", "partida", "posición final", "fuente", r"región de éxito ($\delta$ = 3 m)",
                 r"paso con detección ($> \eta$)", "estimación del KLD", "obstáculo bloqueante",
                 "obstáculo sobrevolable", r"concentración media ($\geq 0{,}5\sigma_\varepsilon$)", r"$3\sigma_\varepsilon$"],
           loc="lower center", ncol=4, frameon=False, fontsize=6.3, handlelength=1.6, columnspacing=1.0)
fig.savefig(SALIDA / "trayectorias_instancia.pdf", dpi=300)
for i in info:
    print(i)
