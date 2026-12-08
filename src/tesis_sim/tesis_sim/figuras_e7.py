"""Figuras de E7 a partir de ``resultados.json`` (sin repetir el análisis).

Plan de análisis (docs/plan_analisis_e7.md):
- 4a: curva de éxito acumulado por algoritmo, un panel por nivel de ruido.
- 6b: gráfico de bosque por nivel: IC 95 % de Tango por par en cada mapa y en
  el conjunto (destacado), bandas ±15, rotulado "descriptivo, sin corrección
  múltiple".

Solo LEE el diccionario de resultados: ningún número se recalcula aquí, de modo
que las figuras de la corrida real salen de la corrida única versionada.

Color: paleta categórica de referencia (orden fijo, validada), un color FIJO por
estrategia en todas las figuras. Como la tesis se imprime, cada estrategia lleva
además su propio tipo de línea y marcador (identidad nunca solo por color).
"""
from typing import Dict, List, Sequence

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.patches import Patch  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# Orden de la paleta = orden de presentación (algoritmos con sensor primero).
ESTILO = {
    'kld_clustering':          {'color': '#2a78d6', 'ls': '-',  'marker': 'o', 'nombre': 'KLD'},
    'dqn':                     {'color': '#eb6834', 'ls': '-',  'marker': 's', 'nombre': 'DQN'},
    'polilla':                 {'color': '#1baf7a', 'ls': '-',  'marker': '^', 'nombre': 'Polilla'},
    'lawnmower':               {'color': '#eda100', 'ls': '--', 'marker': 'D', 'nombre': 'Cobertura sistemática'},
    'trayectoria_predefinida': {'color': '#e87ba4', 'ls': '--', 'marker': 'v', 'nombre': 'Trayectoria predefinida'},
    'random_walk':             {'color': '#008300', 'ls': ':',  'marker': 'x', 'nombre': 'Búsqueda aleatoria'},
}
TINTA = '#0b0b0b'
TINTA_2 = '#52514e'
REJILLA = '#e4e3df'
BANDA = '#f0efec'
FIN_EXPLORACION_KLD_S = 180.0   # 0,6 · t_max
MARGEN_PTS = 15.0


def _coma(x: float, dec: int = 0) -> str:
    return f'{x:.{dec}f}'.replace('.', ',')


def _mult(r: Dict, k: str) -> str:
    return '×' + _coma(float(r['exito'][k]['multiplicador']), 1)


def _orden(estrategias: Sequence[str]) -> List[str]:
    return [e for e in ESTILO if e in estrategias]


def _ejes_limpios(ax) -> None:
    for lado in ('top', 'right'):
        ax.spines[lado].set_visible(False)
    for lado in ('left', 'bottom'):
        ax.spines[lado].set_color(TINTA_2)
    ax.tick_params(colors=TINTA_2, labelcolor=TINTA)
    ax.grid(True, color=REJILLA, linewidth=0.6)
    ax.set_axisbelow(True)


def figura_exito_acumulado(r: Dict):
    """4a. Devuelve la figura; la curva sale tal cual de ``tiempo[k]['por_estrategia'][e]['curva']``."""
    niveles = list(r['tiempo'])
    fig, axs = plt.subplots(1, len(niveles), figsize=(4.2 * len(niveles), 3.9),
                            sharey=True, constrained_layout=True)
    axs = list(axs) if len(niveles) > 1 else [axs]
    vistas = []
    for ax, k in zip(axs, niveles):
        t = r['tiempo'][k]
        grilla = t['grilla_s']
        for e in _orden(t['por_estrategia']):
            st = ESTILO[e]
            curva = [100 * v for v in t['por_estrategia'][e]['curva']]
            ax.step(grilla, curva, where='post', color=st['color'], ls=st['ls'], lw=2,
                    label=st['nombre'])
            # marcador cada 50 s para identificar la curva en blanco y negro
            idx = [i for i, s in enumerate(grilla) if s % 50 == 0 and s > 0]
            ax.plot([grilla[i] for i in idx], [curva[i] for i in idx], ls='none',
                    marker=st['marker'], ms=5, color=st['color'], mec='white', mew=0.6)
            if e not in vistas:
                vistas.append(e)
        if 'kld_clustering' in t['por_estrategia']:
            ax.axvline(FIN_EXPLORACION_KLD_S, color=TINTA_2, ls=(0, (2, 2)), lw=0.8)
            ax.text(FIN_EXPLORACION_KLD_S + 4, 69, 'fin de exploración\ndel KLD (0,6·t$_{max}$)',
                    fontsize=7, color=TINTA_2, va='top')
        ax.set_title(f'Ruido {_mult(r, k)}', color=TINTA, fontsize=11)
        ax.set_xlabel('tiempo simulado (s)', color=TINTA)
        ax.set_xlim(0, grilla[-1])
        ax.set_ylim(0, 70)
        ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
        _ejes_limpios(ax)
    axs[0].set_ylabel('% de corridas que llegaron a δ', color=TINTA)
    axs[0].yaxis.set_major_formatter(FuncFormatter(lambda v, _: _coma(v)))
    manejadores = [plt.Line2D([], [], color=ESTILO[e]['color'], ls=ESTILO[e]['ls'], lw=2,
                              marker=ESTILO[e]['marker'], ms=5, mec='white', mew=0.6,
                              label=ESTILO[e]['nombre']) for e in _orden(vistas)]
    fig.legend(handles=manejadores, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=len(manejadores), frameon=False, fontsize=9)
    return fig


def curvas_por_mapa(niveles: Dict, t_max: float) -> Dict:
    """Complemento descriptivo de 4a (decisión 6, agregado el 09/11 DESPUÉS de la
    corrida real): la curva de éxito acumulado de cada mapa por separado.

    ``resultados.json`` solo guarda la curva del conjunto, así que esto se calcula
    desde las matrices pareadas de E6 (``analisis_e7.armar_niveles``), con la misma
    función del análisis. Devuelve ``{nivel: {'grilla_s', 'mapas': {mapa: {e: curva}}}}``.
    """
    from tesis_sim import analisis as st
    import numpy as np
    grilla = np.arange(0.0, t_max + 1.0, 1.0)
    out = {}
    for k, n in niveles.items():
        exito = n.columna('exito').astype(bool)
        t_loc = n.columna('t_loc')
        mapas = {}
        for m in sorted(set(int(x) for x in n.mapas)):
            sel = n.mapas == m
            mapas[m] = {e: st.exito_acumulado(exito[sel, j], t_loc[sel, j], grilla).tolist()
                        for j, e in enumerate(n.estrategias)}
        out[str(k)] = {'grilla_s': grilla.tolist(), 'n_por_mapa':
                       {m: int((n.mapas == m).sum()) for m in mapas}, 'mapas': mapas}
    return out


def verificar_por_mapa(c: Dict, r: Dict, tol: float = 1e-12) -> List[str]:
    """Problemas (lista vacía = todo calza) entre las curvas por mapa y la corrida real:
    con el mismo n por mapa, el promedio de los mapas debe ser la curva del conjunto
    de ``resultados.json`` en cada segundo, y el final de cada mapa su tasa por mapa."""
    problemas = []
    for k, ck in c.items():
        ns = set(ck['n_por_mapa'].values())
        if len(ns) != 1:
            problemas.append(f'nivel {k}: n distinto por mapa {ck["n_por_mapa"]}')
            continue
        if ck['grilla_s'] != r['tiempo'][k]['grilla_s']:
            problemas.append(f'nivel {k}: grilla distinta')
        for e, d in r['tiempo'][k]['por_estrategia'].items():
            prom = [sum(ck['mapas'][m][e][i] for m in ck['mapas']) / len(ck['mapas'])
                    for i in range(len(ck['grilla_s']))]
            peor = max(abs(a - b) for a, b in zip(prom, d['curva']))
            if peor > tol:
                problemas.append(f'nivel {k} {e}: promedio de mapas ≠ conjunto ({peor:.2e})')
            for m in ck['mapas']:
                fin, tasa = ck['mapas'][m][e][-1], r['por_mapa'][k]['tasas'][str(m)][e]
                if abs(fin - tasa) > tol:
                    problemas.append(f'nivel {k} mapa {m} {e}: final {fin} ≠ tasa {tasa}')
    return problemas


def figura_exito_acumulado_por_mapa(c: Dict, r: Dict):
    """Grilla mapa (filas) × nivel de ruido (columnas), mismo estilo que 4a."""
    niveles = list(c)
    mapas = sorted(next(iter(c.values()))['mapas'])
    fig, axs = plt.subplots(len(mapas), len(niveles), figsize=(4.2 * len(niveles), 3.1 * len(mapas)),
                            sharex=True, sharey=True, constrained_layout=True, squeeze=False)
    vistas = []
    for col, k in enumerate(niveles):
        grilla = c[k]['grilla_s']
        for fila, m in enumerate(mapas):
            ax = axs[fila][col]
            curvas = c[k]['mapas'][m]
            for e in _orden(curvas):
                st = ESTILO[e]
                curva = [100 * v for v in curvas[e]]
                ax.step(grilla, curva, where='post', color=st['color'], ls=st['ls'], lw=1.8,
                        label=st['nombre'])
                idx = [i for i, s in enumerate(grilla) if s % 50 == 0 and s > 0]
                ax.plot([grilla[i] for i in idx], [curva[i] for i in idx], ls='none',
                        marker=st['marker'], ms=4.5, color=st['color'], mec='white', mew=0.6)
                if e not in vistas:
                    vistas.append(e)
            if 'kld_clustering' in curvas:
                ax.axvline(FIN_EXPLORACION_KLD_S, color=TINTA_2, ls=(0, (2, 2)), lw=0.8)
            if fila == 0:
                ax.set_title(f'Ruido {_mult(r, k)}', color=TINTA, fontsize=11)
            if col == 0:
                ax.set_ylabel(f'Mapa {m}\n% que llegó a δ', color=TINTA)
            if fila == len(mapas) - 1:
                ax.set_xlabel('tiempo simulado (s)', color=TINTA)
            ax.set_xlim(0, grilla[-1])
            ax.set_ylim(0, 80)
            ax.set_xticks([0, 50, 100, 150, 200, 250, 300])
            _ejes_limpios(ax)
            ax.yaxis.set_major_formatter(FuncFormatter(lambda v, _: _coma(v)))
    manejadores = [plt.Line2D([], [], color=ESTILO[e]['color'], ls=ESTILO[e]['ls'], lw=2,
                              marker=ESTILO[e]['marker'], ms=5, mec='white', mew=0.6,
                              label=ESTILO[e]['nombre']) for e in _orden(vistas)]
    manejadores.append(plt.Line2D([], [], color=TINTA_2, ls=(0, (2, 2)), lw=0.8,
                                  label='fin de exploración del KLD (180 s)'))
    fig.legend(handles=manejadores, loc='upper center', bbox_to_anchor=(0.5, 0.0),
               ncol=4, frameon=False, fontsize=9)
    return fig


def filas_bosque(r: Dict, k: str) -> List[Dict]:
    """Por par: IC de los mapas 1-3 (``por_mapa``) y del conjunto (``exito``), en puntos."""
    por_par: Dict = {}
    for d in r['por_mapa'][k]['diferencias']:
        por_par.setdefault((d['a'], d['b']), {})[d['mapa']] = d
    filas = []
    for q in r['exito'][k]['pares']:
        mapas = por_par[(q['a'], q['b'])]
        filas.append({'a': q['a'], 'b': q['b'], 'veredicto': q['veredicto'],
                      'conjunto': (100 * q['dif'], 100 * q['ic95'][0], 100 * q['ic95'][1]),
                      'mapas': {m: (100 * d['dif'], 100 * d['ic95'][0], 100 * d['ic95'][1])
                                for m, d in sorted(mapas.items())}})
    return filas


_MAPA_ESTILO = {1: ('o', '#8a8985'), 2: ('s', '#8a8985'), 3: ('^', '#8a8985')}


def figura_bosque(r: Dict, k: str):
    """6b. Un gráfico por nivel. El conjunto va en tinta negra y más grueso."""
    filas = filas_bosque(r, k)
    alto_par = 0.62
    fig, ax = plt.subplots(figsize=(7.4, 1.2 + alto_par * len(filas)), constrained_layout=True)
    ax.axvspan(-MARGEN_PTS, MARGEN_PTS, color=BANDA, zorder=0)
    ax.axvline(0, color=TINTA_2, lw=0.8, zorder=1)
    etiquetas, ys = [], []
    for i, f in enumerate(filas):
        base = -i
        for j, (m, (d, lo, hi)) in enumerate(f['mapas'].items()):
            y = base + 0.27 - 0.13 * j
            mk, col = _MAPA_ESTILO[m]
            ax.plot([lo, hi], [y, y], color=col, lw=1, zorder=2)
            ax.plot(d, y, marker=mk, ms=4, color=col, ls='none', zorder=3)
        d, lo, hi = f['conjunto']
        y = base - 0.18
        ax.plot([lo, hi], [y, y], color=TINTA, lw=2.4, zorder=4)
        ax.plot(d, y, marker='D', ms=6, color=TINTA, mec='white', mew=0.8, ls='none', zorder=5)
        etiquetas.append(f"{ESTILO[f['a']]['nombre']} − {ESTILO[f['b']]['nombre']}")
        ys.append(base)
        if i:
            ax.axhline(base + 0.5, color=REJILLA, lw=0.6, zorder=0)
    ax.set_yticks(ys)
    ax.set_yticklabels(etiquetas, fontsize=8.5)
    ax.set_ylim(-len(filas) + 0.45, 0.55)
    ax.set_xlabel('diferencia de éxito (puntos porcentuales; > 0 favorece al primero)', color=TINTA)
    ax.xaxis.set_major_formatter(FuncFormatter(lambda v, _: _coma(v)))
    for lado in ('top', 'right', 'left'):
        ax.spines[lado].set_visible(False)
    ax.spines['bottom'].set_color(TINTA_2)
    ax.tick_params(axis='y', length=0)
    ax.tick_params(colors=TINTA_2, labelcolor=TINTA)
    ax.grid(True, axis='x', color=REJILLA, lw=0.6)
    ax.set_axisbelow(True)
    manejadores = [plt.Line2D([], [], color=_MAPA_ESTILO[m][1], marker=_MAPA_ESTILO[m][0], ms=4,
                              lw=1, label=f'Mapa {m}') for m in (1, 2, 3)]
    manejadores.append(plt.Line2D([], [], color=TINTA, marker='D', ms=6, mec='white', lw=2.4,
                                  label='Conjunto (90 instancias)'))
    manejadores.append(Patch(color=BANDA, label='margen ±15'))
    ax.legend(handles=manejadores, loc='lower center', bbox_to_anchor=(0.5, 1.0), ncol=5,
              frameon=False, fontsize=8)
    return fig
