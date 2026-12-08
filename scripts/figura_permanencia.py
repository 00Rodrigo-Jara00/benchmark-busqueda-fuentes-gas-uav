#!/usr/bin/env python3
"""Figura de pasar cerca de la fuente, permanecer en
su region o converger. Corridas SIN CORTE del nivel nominal que llegan a delta.
(a) distancia a la fuente (trayectoria fisica, 10 Hz) desde la primera llegada:
mediana y rango intercuartil entre las corridas que siguen activas.
(b) desenlace de cada corrida: nunca llega, pasa una vez (una sola entrada a
delta), vuelve a pasar (dos o mas entradas) o termina a delta o menos."""
import csv
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

RAIZ = Path(__file__).resolve().parents[1]
R = RAIZ / "resultados/e7_sin_corte/formal"
plt.rcParams.update({"font.family": "Arial", "mathtext.fontset": "custom", "mathtext.rm": "Arial",
                     "mathtext.it": "Arial:italic", "pdf.fonttype": 42, "font.size": 7})
COL = {"lawnmower": "#1f5fa8", "dqn": "#c0392b", "kld_clustering": "#8e44ad",
       "trayectoria_predefinida": "#2e8b3e", "polilla": "#e67e22", "random_walk": "#7f7f7f"}
NOM = {"lawnmower": "Cobertura\nsistemática", "dqn": "DQN", "kld_clustering": "KLD",
       "trayectoria_predefinida": "Trayectoria\npredefinida", "polilla": "Polilla",
       "random_walk": "Búsqueda\naleatoria"}
ORDEN = ["lawnmower", "dqn", "kld_clustering", "trayectoria_predefinida", "polilla", "random_walk"]
T = [f for f in csv.DictReader(open(R / "tabla.csv")) if f["nivel_ruido_idx"] == "0"]
DELTA = 3.0
tg = np.arange(0, 200.01, 1.0)
curvas, desen = {e: [] for e in ORDEN}, {e: [0, 0, 0, 0] for e in ORDEN}
for f in T:
    e = f["estrategia"]
    if float(f["d_min"]) > DELTA:
        desen[e][0] += 1
        continue
    d = np.load(R / "series" / f"{f['identificador']}.npz")
    P, fu, tr = d["pasos"], d["fuente"], d["trayectoria"]
    dp = np.hypot(P[:, 1] - fu[0], P[:, 2] - fu[1])
    ta = P[np.argmax(dp <= DELTA), 0]
    m = tr[:, 0] >= ta
    dd = np.hypot(tr[m, 1] - fu[0], tr[m, 2] - fu[1])
    t2 = tr[m, 0] - ta
    dentro = dd <= DELTA
    entradas = 1 + int(np.sum(np.diff(dentro.astype(int)) == 1))
    if dp[-1] <= DELTA:
        desen[e][3] += 1
    elif entradas >= 2:
        desen[e][2] += 1
    else:
        desen[e][1] += 1
    c = np.full(tg.shape, np.nan)
    ok = tg <= t2[-1]
    c[ok] = np.interp(tg[ok], t2, dd)
    curvas[e].append(c)

fig, axs = plt.subplots(1, 2, figsize=(6.3, 2.6), gridspec_kw=dict(width_ratios=[1.2, 1]))
fig.subplots_adjust(left=0.08, right=0.99, top=0.9, bottom=0.2, wspace=0.25)
ax = axs[0]
ax.axhspan(0, DELTA, color="#f6d5d1", zorder=0)
for e in ORDEN:
    C = np.array(curvas[e])
    if len(C) < 10:
        continue
    act = np.sum(~np.isnan(C), axis=0)
    ok = act >= 10
    med = np.nanmedian(C, axis=0); q1 = np.nanpercentile(C, 25, axis=0); q3 = np.nanpercentile(C, 75, axis=0)
    ax.plot(tg[ok], med[ok], color=COL[e], lw=1.1, label=NOM[e].replace("\n", " ") + f" ({len(C)})")
    ax.fill_between(tg[ok], q1[ok], q3[ok], color=COL[e], alpha=0.12, lw=0)
ax.set_xlim(0, 200); ax.set_ylim(0, 50)
ax.set_xlabel("tiempo desde la primera llegada (s)")
ax.set_ylabel("distancia a la fuente (m)")
ax.text(196, 1.5, r"región de éxito ($\leq\delta$)", ha="right", fontsize=5.8, color="#c0392b")
ax.legend(fontsize=5.8, frameon=False, loc="upper left", ncol=2)
ax.set_title("(a) Distancia tras la primera llegada (mediana y RIC)", fontsize=7)
ax2 = axs[1]
CAT = ["nunca llega", "pasa una vez", "vuelve a pasar", r"termina a $\leq\delta$"]
CC = ["#e8e8e8", "#9fb7d6", "#f0a35e", "#c0392b"]
x = np.arange(len(ORDEN)); base = np.zeros(len(ORDEN))
for k in range(4):
    v = np.array([desen[e][k] for e in ORDEN])
    ax2.bar(x, v, bottom=base, color=CC[k], width=0.7, label=CAT[k], edgecolor="white", lw=0.3)
    for i, vi in enumerate(v):
        if vi >= 5:
            ax2.text(x[i], base[i] + vi / 2, str(vi), ha="center", va="center", fontsize=5.5)
    base += v
ax2.set_xticks(x); ax2.set_xticklabels([NOM[e] for e in ORDEN], fontsize=5.5)
ax2.set_ylim(0, 108); ax2.set_yticks(range(0, 91, 15)); ax2.set_ylabel("corridas (de 90)")
ax2.legend(fontsize=5.8, frameon=False, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.0), handlelength=1.2, columnspacing=0.8)
ax2.set_title("(b) Desenlace de cada corrida", fontsize=7)
for a in axs:
    a.tick_params(labelsize=6, length=2)
    for s in ("top", "right"):
        a.spines[s].set_visible(False)
SAL = RAIZ / "resultados/figuras_resultados"
fig.savefig(SAL / "permanencia_sin_corte.pdf")
for e in ORDEN:
    print(e, desen[e])
