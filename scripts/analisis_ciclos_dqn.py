#!/usr/bin/env python3
"""Frecuencia de ciclos en el DQN (y polilla y KLD como
contraste), con las series de la fase formal, sin simulaciones nuevas.
Por corrida: celdas de fin de paso; ciclo = secuencia de celdas que se repite
con periodo p (2..12 pasos) durante al menos 3 periodos seguidos; tiempo en
ciclo; mayor tramo sin celda nueva; pasos con deteccion (promedio > eta)
antes y durante el ciclo."""
import sys, csv, json
from pathlib import Path
import numpy as np
RAIZ = Path(__file__).resolve().parents[1]; sys.path.insert(0, str(RAIZ / "scripts"))
from reproducir_desde_series import entorno  # noqa
from tesis_sim.semillas import ClaveCorrida
from tesis_sim.estrategia import FichaSensor
R = RAIZ / "resultados/e6/formal"
F = [f for f in csv.DictReader(open(R / "tabla.csv")) if f["downwash"] == "False"
     and f["estrategia"] in ("dqn", "polilla", "kld_clustering")]
out = []
for f in F:
    m, n, rep = int(f["mapa_id"]), int(f["nivel_ruido_idx"]), int(f["repeticion"])
    env = entorno(m)
    env.reset(ClaveCorrida(estrategia=f["estrategia"], mapa_id=m, nivel_ruido_idx=n, repeticion=rep, fase="formal"))
    ficha = FichaSensor.de_sensor(env.sensor)
    d = np.load(R / "series" / f"{f['identificador']}.npz")
    P, med = d["pasos"], d["mediciones"]
    c = np.clip(np.floor((P[:, 1:3] + 30) / 2).astype(int), 0, 29); cod = c[:, 0] * 30 + c[:, 1]
    t = P[:, 0]; N = len(cod)
    det = np.zeros(N, bool)
    for j in range(1, N):
        z = med[(med[:, 0] > t[j - 1] + 1e-9) & (med[:, 0] <= t[j] + 1e-9), 1]
        det[j] = len(z) > 0 and z.mean() > (1.0, 2.5, 5.0)[n] * ficha.umbral_promedio(len(z))
    # ciclos
    enciclo = np.zeros(N, bool); inicio = None; per = None
    for p in range(2, 13):
        k = p
        while k < N:
            if cod[k] == cod[k - p]:
                s = k
                while k < N and cod[k] == cod[k - p]:
                    k += 1
                if k - s >= 2 * p:      # (s-p .. k) cubre >= 3 periodos
                    enciclo[s - p:k] = True
                    if inicio is None or s - p < inicio:
                        inicio, per = s - p, p
            else:
                k += 1
    nuevo = np.zeros(N, bool); vis = set()
    for j, x in enumerate(cod):
        nuevo[j] = x not in vis; vis.add(x)
    tn = t[nuevo]; tn = np.r_[tn, t[-1]]
    sin_nuevo = float(np.max(np.diff(tn))) if len(tn) > 1 else 0.0
    dt = np.diff(t, prepend=t[0])
    out.append(dict(est=f["estrategia"], m=m, n=n, rep=rep, exito=f["exito"] == "True",
                    ciclo=bool(enciclo.any()), periodo=per, t_inicio=float(t[inicio]) if inicio is not None else None,
                    t_ciclo=float(dt[enciclo].sum()), frac_ciclo=float(dt[enciclo].sum() / t[-1]),
                    revisita=float(1 - nuevo.mean()), sin_nuevo=sin_nuevo,
                    det_total=int(det.sum()), det_en_ciclo=int(det[enciclo].sum()),
                    det_30s_antes=int(det[(t >= (t[inicio] - 30)) & (t < t[inicio])].sum()) if inicio is not None else None,
                    termina_en_ciclo=bool(enciclo[-1])))
json.dump(out, open(RAIZ / "resultados/figuras_resultados/ciclos.json", "w"))
import collections
for est in ("dqn", "polilla", "kld_clustering"):
    for n in (0, 1, 2):
        g = [o for o in out if o["est"] == est and o["n"] == n]
        fal = [o for o in g if not o["exito"]]; cic = [o for o in g if o["ciclo"]]
        print(est, n, "corridas", len(g), "con ciclo", len(cic), "| fallidas", len(fal), "fallidas con ciclo", sum(o["ciclo"] for o in fal),
              "terminan en ciclo", sum(o["termina_en_ciclo"] for o in g), "| exitosas con ciclo", sum(o["ciclo"] for o in g if o["exito"]))
        if cic:
            print("   periodo", collections.Counter(o["periodo"] for o in cic).most_common(4),
                  "inicio med %.0f s" % np.median([o["t_inicio"] for o in cic]),
                  "frac tiempo en ciclo med %.2f" % np.median([o["frac_ciclo"] for o in cic]),
                  "sin det en ciclo", sum(o["det_en_ciclo"] == 0 for o in cic),
                  "sin det 30s antes", sum(o["det_30s_antes"] == 0 for o in cic),
                  "nunca detecta", sum(o["det_total"] == 0 for o in cic))
        print("   revisita med fall %.2f exit %.2f | sin celda nueva med fall %.0f s exit %.0f s" % (
            np.median([o["revisita"] for o in fal]) if fal else np.nan,
            np.median([o["revisita"] for o in g if o["exito"]]) if len(fal) < len(g) else np.nan,
            np.median([o["sin_nuevo"] for o in fal]) if fal else np.nan,
            np.median([o["sin_nuevo"] for o in g if o["exito"]]) if len(fal) < len(g) else np.nan))
d = [o for o in out if o["est"] == "dqn"]
for m in (1, 2, 3):
    g = [o for o in d if o["m"] == m]; print("dqn mapa", m, "ciclo", sum(o["ciclo"] for o in g), "de", len(g), "fallidas", sum(not o["exito"] for o in g))
