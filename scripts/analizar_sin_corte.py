#!/usr/bin/env python3
"""
Analisis del experimento adicional SIN CORTE, pareado con la formal.

Cada corrida ``<id>__sin_corte`` es la gemela de ``<id>`` en la formal: mismas
semillas, pero el entorno no la detiene al entrar en delta y sigue hasta t_max.

1. VERIFICACION (debe dar 100 %): la trayectoria fisica de la formal es un
   PREFIJO bit a bit de la gemela, el alcance a posteriori (d_min <= delta)
   coincide con el exito de la formal y el primer ingreso en delta ocurre en
   el mismo instante que su t_loc. Si falla, la gemela no voló lo
   mismo hasta llegar y los numeros de abajo no son comparables.
2. METRICAS:
   alcance      paso a <= delta en algun momento (= exito de la formal)
   termina      la posicion FINAL (t_max) queda a <= delta
   estima       la estimacion final s-sombrero queda a <= delta
                (= termina para las que no estiman; el KLD usa su mapa)
   retencion    termina / alcance, entre las que alcanzaron
   permanencia  fraccion del tiempo, desde el primer ingreso, dentro de delta

Uso:
  python3 scripts/analizar_sin_corte.py                       # resultados/e7_sin_corte
  python3 scripts/analizar_sin_corte.py --sin-corte resultados/e7_sin_corte_prueba
Solo lee; escribe el informe en <sin-corte>/formal/analisis.txt.
"""
import argparse
import csv
import math
from collections import defaultdict
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
SUFIJO = '__sin_corte'


def leer(ruta: Path):
    with open(ruta, newline='') as f:
        return {r['identificador']: r for r in csv.DictReader(f)}


def metricas(fila, series_npz, delta):
    pasos = np.load(series_npz)['pasos']          # (t, x, y) donde se evalua el exito
    fx, fy = float(fila['fuente_x']), float(fila['fuente_y'])
    d = np.hypot(pasos[:, 1] - fx, pasos[:, 2] - fy)
    dentro = d <= delta
    t_primero = float(pasos[np.argmax(dentro), 0]) if dentro.any() else math.nan
    permanencia = math.nan
    if dentro.any():
        i0 = int(np.argmax(dentro))
        dt = np.diff(pasos[i0:, 0])
        total = float(pasos[-1, 0] - pasos[i0, 0])
        permanencia = float(dt[dentro[i0:-1]].sum() / total) if total > 0 else 1.0
    return {
        'alcance': bool(dentro.any()),
        't_primero': t_primero,
        'termina': bool(d[-1] <= delta),
        'estima': float(fila['distancia_final']) <= delta,
        'permanencia': permanencia,
    }


def pct(a, n):
    return f'{100 * a / n:5.1f} % ({a:3d}/{n:3d})' if n else '      —        '


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--formal', type=Path, default=REPO / 'resultados/e6/formal')
    ap.add_argument('--sin-corte', type=Path, default=REPO / 'resultados/e7_sin_corte')
    args = ap.parse_args()
    dir_sc = args.sin_corte / 'formal'
    formal = leer(args.formal / 'tabla.csv')
    sc = leer(dir_sc / 'tabla.csv')

    filas, fallas = [], []
    for ident, f in sorted(sc.items()):
        base = ident[:-len(SUFIJO)]
        p = formal[base]
        delta = float(f['delta'])
        m = metricas(f, dir_sc / 'series' / f'{ident}.npz', delta)
        ok_alc = m['alcance'] == (p['exito'] == 'True')
        ok_t = (not m['alcance']) or m['t_primero'] == float(p['t_loc'])
        tr_p = np.load(args.formal / 'series' / f'{base}.npz')['trayectoria']
        tr_s = np.load(dir_sc / 'series' / f'{ident}.npz')['trayectoria']
        ok_tr = len(tr_s) >= len(tr_p) and np.array_equal(tr_s[:len(tr_p)], tr_p)
        if not (ok_alc and ok_t and ok_tr):
            fallas.append(f'{ident}: alcance {m["alcance"]} vs exito {p["exito"]}; '
                          f't {m["t_primero"]} vs t_loc {p["t_loc"]}; prefijo {ok_tr}')
        filas.append(dict(m, estrategia=f['estrategia'], mapa=f['mapa_id'],
                          ruido=f['nivel_ruido_idx']))

    out = [f'Experimento sin corte: {len(sc)} corridas ({dir_sc})',
           f'Verificacion contra la formal: {len(sc) - len(fallas)}/{len(sc)} identicas '
           'hasta el primer ingreso en delta']
    out += [f'  DIFERENCIA: {x}' for x in fallas[:20]]

    grupos = defaultdict(list)
    for r in filas:
        grupos[(r['estrategia'],)].append(r)
        grupos[(r['estrategia'], r['mapa'], r['ruido'])].append(r)
    out.append('')
    out.append(f'{"grupo":42s} {"alcance":>17s} {"termina":>17s} {"estima":>17s} '
               f'{"retencion":>17s} {"permanencia":>11s}')
    for clave in sorted(grupos, key=lambda k: (k[0], len(k), k[1:])):
        g = grupos[clave]
        n, a = len(g), sum(r['alcance'] for r in g)
        etiqueta = clave[0] if len(clave) == 1 else f'  mapa {clave[1]} ruido {clave[2]}'
        perm = [r['permanencia'] for r in g if r['alcance']]
        out.append(f'{etiqueta:42s} {pct(a, n)} {pct(sum(r["termina"] for r in g), n)} '
                   f'{pct(sum(r["estima"] for r in g), n)} '
                   f'{pct(sum(r["termina"] for r in g if r["alcance"]), a)} '
                   f'{(np.median(perm) if perm else math.nan):11.2f}')
    texto = '\n'.join(out)
    print(texto)
    (dir_sc / 'analisis.txt').write_text(texto + '\n')


if __name__ == '__main__':
    main()
