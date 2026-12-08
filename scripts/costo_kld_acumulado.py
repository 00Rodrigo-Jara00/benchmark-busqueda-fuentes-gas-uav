#!/usr/bin/env python3
"""Costo: tiempo de cada decision en funcion de las
lecturas acumuladas, reproduciendo sin Gazebo las corridas SIN CORTE (300 s)
del nivel nominal. Ademas, el costo de preparacion al reiniciar (K-Means y
Held-Karp en el KLD). Los tiempos se miden fuera del simulador: sirven para la
forma del crecimiento, no reemplazan el costo medido durante la ejecucion."""
import sys, csv, json
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(RAIZ / "scripts"))
from reproducir_desde_series import reproducir  # noqa
CARP = RAIZ / "resultados/e7_sin_corte/formal/series"
res = {}
for est in ["kld_clustering", "dqn", "polilla"]:
    filas = []
    for m in (1, 2, 3):
        for rep in range(30):
            e, t, n = reproducir(est, m, 0, rep, carpeta=CARP, sufijo="__sin_corte", tolerante=True)
            if hasattr(e, "discrepa_en"): print("  discrepa", est, m, rep, e.discrepa_en, "de", len(t) + 1)
            filas.append((m, rep, e.t_reinicio, t.tolist(), n.tolist()))
    res[est] = filas
    T = np.concatenate([np.array(f[3]) for f in filas]) * 1e3
    N = np.concatenate([np.array(f[4]) for f in filas])
    ini = np.array([f[2] for f in filas]) * 1e3
    tramos = [(0, 500), (500, 1000), (1000, 1500), (1500, 2000), (2000, 2500), (2500, 3100)]
    med = [np.median(T[(N >= a) & (N < b)]) if np.any((N >= a) & (N < b)) else np.nan for a, b in tramos]
    pend = np.polyfit(N, T, 1)[0] * 1000
    print(est, "reinicio med %.1f ms [%.1f; %.1f]" % (np.median(ini), ini.min(), ini.max()),
          "| decision por tramo de lecturas:", [round(x, 2) for x in med], "| pendiente %.3f ms por 1000 lecturas" % pend,
          "| decisiones", len(T))
json.dump(res, open(RAIZ / "resultados/figuras_resultados/costo_acumulado.json", "w"))
