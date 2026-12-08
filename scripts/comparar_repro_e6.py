"""Compara la repeticion 0 rehecha (resultados/e6_repro) con la formal guardada.

    python3 scripts/comparar_repro_e6.py .

Series .npz: bit a bit. Tabla: todas las columnas salvo las que dependen del
reloj de pared o de la maquina (pared_s, rtf, ms_por_paso, memoria_pico_bytes).
"""
import csv
import sys
from pathlib import Path

import numpy as np

REPO = Path(sys.argv[1])
FORMAL = REPO / 'resultados/e6/formal'
REPRO = REPO / 'resultados/e6_repro/formal'
DE_MAQUINA = {'pared_s', 'rtf', 'ms_por_paso', 'memoria_pico_bytes'}

formal = {r['identificador']: r for r in csv.DictReader(open(FORMAL / 'tabla.csv'))}
repro = {r['identificador']: r for r in csv.DictReader(open(REPRO / 'tabla.csv'))}
print(f'corridas rehechas: {len(repro)}')

series_ok = tabla_ok = 0
problemas = []
mem = []
for ident, r in sorted(repro.items()):
    f = formal[ident]
    a = np.load(FORMAL / 'series' / f'{ident}.npz')
    b = np.load(REPRO / 'series' / f'{ident}.npz')
    distintas = [k for k in a.files
                 if k not in b.files or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
    if distintas:
        problemas.append(f'{ident}: series distintas en {distintas}')
    else:
        series_ok += 1
    cols = [c for c in f if c not in DE_MAQUINA and f[c] != r.get(c)]
    if cols:
        problemas.append(f'{ident}: tabla distinta en {cols}')
    else:
        tabla_ok += 1
    mem.append(int(r['memoria_pico_bytes']) / int(f['memoria_pico_bytes']) - 1)

print(f'series identicas bit a bit: {series_ok}/{len(repro)}')
print(f'tabla identica (sin columnas de maquina): {tabla_ok}/{len(repro)}')
print(f'memoria pico, diferencia relativa: max {max(abs(m) for m in mem):.4%}')
for p in problemas:
    print('  DIFERENCIA:', p)
print('OK' if not problemas else 'HAY DIFERENCIAS')
