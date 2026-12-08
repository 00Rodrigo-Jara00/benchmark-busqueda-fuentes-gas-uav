#!/usr/bin/env python3
"""Figura de la tasa de exito en funcion del radio delta,
continua, con la distancia minima a la fuente en los puntos donde el entorno
evalua el exito (inicio y fin de cada paso) de las corridas SIN CORTE. Con
2, 3, 4 y 5 m reproduce exactamente la Tabla de sensibilidad a delta."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "font.size": 7})
T = list(csv.DictReader(open(RAIZ / "resultados/e7_sin_corte/formal/tabla.csv")))
COL = {"lawnmower": "#1f5fa8", "dqn": "#c0392b", "kld_clustering": "#8e44ad",
       "trayectoria_predefinida": "#2e8b3e", "polilla": "#e67e22", "random_walk": "#7f7f7f"}
NOM = {"lawnmower": "Cobertura sistemática", "dqn": "DQN", "kld_clustering": "KLD",
       "trayectoria_predefinida": "Trayectoria predefinida", "polilla": "Polilla",
       "random_walk": "Búsqueda aleatoria"}
r = np.linspace(0.5, 8, 151)
def curva(est, niv):
    d = np.array([float(f["d_min"]) for f in T if f["estrategia"] == est and f["nivel_ruido_idx"] == niv])
    assert len(d) == 90
    return 100 * (d[None, :] <= r[:, None]).mean(axis=1)
fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.5), gridspec_kw=dict(width_ratios=[1.25, 1]))
fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.17, wspace=0.22)
ax = axs[0]
for est in ["lawnmower", "dqn", "kld_clustering", "trayectoria_predefinida", "polilla", "random_walk"]:
    ax.plot(r, curva(est, "0"), color=COL[est], lw=1.1, label=NOM[est])
ax.set_title(r"(a) Nivel nominal, seis estrategias", fontsize=7)
ax2 = axs[1]
for est in ["dqn", "kld_clustering", "polilla"]:
    for niv, ls in (("0", "-"), ("1", "--"), ("2", ":")):
        ax2.plot(r, curva(est, niv), color=COL[est], lw=1.0, ls=ls)
ax2.set_title(r"(b) Estrategias con sensor, tres niveles de ruido", fontsize=7)
from matplotlib.lines import Line2D
ax2.legend([Line2D([], [], color="k", ls=s, lw=1) for s in ("-", "--", ":")],
           [r"$\times 1$", r"$\times 2{,}5$", r"$\times 5$"], fontsize=6, frameon=False, loc="upper left")
for a in axs:
    a.axvline(3, color="#999999", lw=0.6, ls=(0, (3, 2)), zorder=0)
    for v in (2, 4, 5):
        a.axvline(v, color="#dddddd", lw=0.5, zorder=0)
    a.set_xlim(0.5, 8); a.set_ylim(0, 90)
    a.set_xlabel(r"radio de éxito $\delta$ (m)", fontsize=7)
    a.tick_params(labelsize=6, length=2)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
axs[0].set_ylabel("tasa de éxito (%)", fontsize=7)
axs[0].legend(fontsize=6, frameon=False, loc="upper left", ncol=1)
SAL = RAIZ / "resultados/figuras_resultados"
fig.savefig(SAL / "sensibilidad_delta.pdf")
for est in COL:
    c = curva(est, "0"); print(est, [round(c[np.argmin(abs(r - v))], 1) for v in (1, 2, 3, 4, 5, 6, 8)])
