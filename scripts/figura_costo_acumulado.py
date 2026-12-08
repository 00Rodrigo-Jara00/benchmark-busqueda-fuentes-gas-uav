#!/usr/bin/env python3
"""Figura del costo: tiempo por decision segun las lecturas
acumuladas, con los datos de costo_kld_acumulado.py (reproduccion sin Gazebo de
las corridas sin corte del nivel nominal)."""
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
RAIZ = Path(__file__).resolve().parents[1]
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "font.size": 7})
res = json.load(open(RAIZ / "resultados/figuras_resultados/costo_acumulado.json"))
COL = {"kld_clustering": "#8e44ad", "dqn": "#c0392b", "polilla": "#e67e22"}
NOM = {"kld_clustering": "KLD", "dqn": "DQN", "polilla": "Polilla"}
fig, ax = plt.subplots(figsize=(6.3, 2.1))
fig.subplots_adjust(left=0.08, right=0.99, top=0.95, bottom=0.2)
bordes = np.arange(0, 3101, 200)
for est in ["kld_clustering", "dqn", "polilla"]:
    T = np.concatenate([np.array(f[3]) for f in res[est]]) * 1e3
    N = np.concatenate([np.array(f[4]) for f in res[est]])
    ax.scatter(N, T, s=0.6, color=COL[est], alpha=0.06, lw=0, rasterized=True)
    cen, med, p90 = [], [], []
    for a, b in zip(bordes[:-1], bordes[1:]):
        s = (N >= a) & (N < b)
        if s.sum() > 50:
            cen.append((a + b) / 2); med.append(np.median(T[s])); p90.append(np.percentile(T[s], 90))
    ax.plot(cen, med, color=COL[est], lw=1.2, label=f"{NOM[est]} (mediana)")
    ax.plot(cen, p90, color=COL[est], lw=0.8, ls="--", label=f"{NOM[est]} (percentil 90)")
    print(est, [f"{c:.0f}:{m:.2f}/{p:.2f}" for c, m, p in zip(cen, med, p90)])
ax.axvline(1800, color="#999999", lw=0.6, ls=(0, (3, 2)))
ax.text(1770, 13, r"fin de la exploración del KLD ($0{,}6\,t_{\max}$)", fontsize=5.8, color="#777777", ha="right")
ax.set_yscale("log"); ax.set_ylim(0.01, 20); ax.set_xlim(0, 3050)
ax.set_xlabel("lecturas acumuladas en la corrida")
ax.set_ylabel("tiempo por decisión (ms)")
ax.legend(fontsize=5.8, frameon=False, ncol=3, loc="center right", bbox_to_anchor=(1.0, 0.42))
ax.tick_params(labelsize=6, length=2)
for s in ("top", "right"):
    ax.spines[s].set_visible(False)
fig.savefig(RAIZ / "resultados/figuras_resultados/costo_acumulado.pdf", dpi=300)
