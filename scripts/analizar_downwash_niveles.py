#!/usr/bin/env python3
"""
Analisis del experimento adicional DOWNWASH POR NIVEL.

Cada gemela con downwash (niveles ×2,5 y ×5, en resultados/e7_downwash_niveles)
se parea con su corrida principal de la formal (misma clave). El nivel ×1 sale
del sub-experimento de downwash que ya tiene la formal. Asi el cruce
downwash × nivel de ruido queda completo para las 3 estrategias con sensor.

1. VERIFICACION (debe dar 100 %): cada gemela enfrenta la MISMA instancia que
   su principal (fuente y despegue identicos) y lleva downwash.
2. DESCRIPTIVO (las pruebas se deciden en E7): por estrategia x nivel (3 mapas
   juntos) y por estrategia x mapa x nivel: exito sin y con downwash, la
   diferencia, y los pares discordantes (gana sin / gana con) que usaria McNemar.

Uso:
  python3 scripts/analizar_downwash_niveles.py
  python3 scripts/analizar_downwash_niveles.py --extra resultados/e7_downwash_niveles_prueba_s26
Solo lee; escribe el informe en <extra>/formal/analisis.txt.
"""
import argparse
import csv
from collections import defaultdict
from pathlib import Path

REPO = Path(__file__).resolve().parents[1]
SUFIJO = '__downwash'


def leer(ruta: Path):
    with open(ruta, newline='') as f:
        return {r['identificador']: r for r in csv.DictReader(f)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--formal', type=Path, default=REPO / 'resultados/e6/formal')
    ap.add_argument('--extra', type=Path, default=REPO / 'resultados/e7_downwash_niveles')
    args = ap.parse_args()
    dir_extra = args.extra / 'formal'
    formal = leer(args.formal / 'tabla.csv')
    extra = leer(dir_extra / 'tabla.csv')

    pares, fallas = [], []
    gemelas = list(extra.items()) + [(i, f) for i, f in formal.items() if i.endswith(SUFIJO)]
    for ident, g in gemelas:
        p = formal[ident[:-len(SUFIJO)]]
        misma = all(g[c] == p[c] for c in ('fuente_x', 'fuente_y', 'inicio_x', 'inicio_y',
                                         'semilla_escenario'))
        if not (misma and g['downwash'] == 'True' and p['downwash'] == 'False'):
            fallas.append(ident)
        pares.append((g['estrategia'], g['mapa_id'], g['nivel_ruido_idx'],
                      p['exito'] == 'True', g['exito'] == 'True'))

    out = [f'Downwash por nivel: {len(extra)} gemelas nuevas + '
           f'{len(gemelas) - len(extra)} de la formal ({dir_extra})',
           f'Verificacion (misma instancia que la principal): '
           f'{len(pares) - len(fallas)}/{len(pares)}']
    out += [f'  DIFERENCIA: {x}' for x in fallas[:20]]
    grupos = defaultdict(list)
    for e, m, n, sin, con in pares:
        grupos[(e, n)].append((sin, con))
        grupos[(e, n, m)].append((sin, con))
    out += ['', f'{"grupo":34s} {"n":>4s} {"sin dw":>8s} {"con dw":>8s} {"dif":>7s} '
                f'{"solo sin":>9s} {"solo con":>9s}']
    for clave in sorted(grupos, key=lambda k: (k[0], k[1], len(k), k[2:])):
        g = grupos[clave]
        n = len(g)
        a = sum(s for s, _ in g)
        b = sum(c for _, c in g)
        etiqueta = (f'{clave[0]} nivel {clave[1]}' if len(clave) == 2
                    else f'    mapa {clave[2]}')
        out.append(f'{etiqueta:34s} {n:4d} {100 * a / n:7.1f}% {100 * b / n:7.1f}% '
                   f'{100 * (b - a) / n:+6.1f} {sum(s and not c for s, c in g):9d} '
                   f'{sum(c and not s for s, c in g):9d}')
    texto = '\n'.join(out)
    print(texto)
    (dir_extra / 'analisis.txt').write_text(texto + '\n')


if __name__ == '__main__':
    main()
