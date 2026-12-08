"""Lectura, validacion y analisis completo de E7 (Modulo 4).

Une el nucleo estadistico (:mod:`tesis_sim.analisis`) con las tablas que
escribe el runner de E6 (`resultados/<exp>/formal/tabla.csv`). Sigue el plan
registrado `docs/plan_analisis_e7.md`; cada bloque cita su decision.

Este modulo NO decide sobre que datos se corre: lo hace
`scripts/analisis_e7.py`, que por defecto usa datos SINTETICOS
(:mod:`tesis_sim.datos_sinteticos`) y solo toca los reales con una
confirmacion explicita (decision 12f: una sola corrida real).
"""

from __future__ import annotations

import csv
import math
from dataclasses import dataclass, field
from itertools import combinations
from typing import Dict, Iterable, List, Optional, Sequence, Tuple

import numpy as np
from scipy.stats import friedmanchisquare

from tesis_sim import analisis as st
from tesis_sim.config import Protocolo
from tesis_sim.matriz import enumerar, enumerar_sin_corte

# --------------------------------------------------------------------------
# Lectura
# --------------------------------------------------------------------------

_BOOL = {'exito', 'downwash', 'reset_estable', 'exito_4m', 'exito_5m',
         'estimacion_propia'}
_INT = {'mapa_id', 'nivel_ruido_idx', 'repeticion', 'esperas_agotadas',
        'pasos', 'memoria_pico_bytes'}
_FLOAT = {'t_loc', 'e_loc', 'distancia_final', 'longitud', 'cobertura',
          'ms_por_paso', 't_final', 'delta', 't_max', 'multiplicador_ruido',
          'd_min', 't_4m', 't_5m'}


class ErrorDeDatos(ValueError):
    """La tabla no tiene la forma que el analisis supone."""


def _bool(texto: str, campo: str) -> bool:
    if texto == 'True':
        return True
    if texto == 'False':
        return False
    raise ErrorDeDatos(f'{campo}={texto!r} no es True/False')


def convertir_fila(fila: Dict[str, str]) -> Dict[str, object]:
    salida: Dict[str, object] = dict(fila)
    for campo in _BOOL & fila.keys():
        salida[campo] = _bool(fila[campo], campo)
    for campo in _INT & fila.keys():
        salida[campo] = int(fila[campo])
    for campo in _FLOAT & fila.keys():
        salida[campo] = float(fila[campo])
    return salida


def leer_tabla(ruta: str) -> List[Dict[str, object]]:
    with open(ruta, newline='') as f:
        return [convertir_fila(fila) for fila in csv.DictReader(f)]


# --------------------------------------------------------------------------
# Validacion (decision 11e: sin exclusiones; una anomalia se informa)
# --------------------------------------------------------------------------


def validar(filas: Sequence[Dict[str, object]], protocolo: Protocolo, entorno,
            fase: str = 'formal', sin_corte: bool = False) -> List[str]:
    """Lista de problemas (vacia = la tabla es la que el plan supone).

    Comprueba: el conjunto EXACTO de corridas de la matriz; planta limpia;
    delta y t_max del protocolo; coherencia exito / t_loc; que toda fallida
    llegue a t_max (la decision 4 descansa en eso); y que el pareo sea real
    (misma semilla de escenario en toda la instancia).
    """
    problemas: List[str] = []
    esperadas = (enumerar_sin_corte(protocolo, fase, entorno) if sin_corte
                 else enumerar(protocolo, fase, entorno))
    ids_esperados = {c.identificador for c in esperadas}
    ids = [f['identificador'] for f in filas]
    if len(ids) != len(set(ids)):
        problemas.append('identificadores repetidos')
    faltan = ids_esperados - set(ids)
    sobran = set(ids) - ids_esperados
    if faltan:
        problemas.append(f'faltan {len(faltan)} corridas (p. ej. {sorted(faltan)[:3]})')
    if sobran:
        problemas.append(f'sobran {len(sobran)} corridas (p. ej. {sorted(sobran)[:3]})')
    semillas: Dict[Tuple, set] = {}
    for f in filas:
        i = f['identificador']
        if f['fase'] != fase:
            problemas.append(f'{i}: fase {f["fase"]}')
        if f.get('falla_planta'):
            problemas.append(f'{i}: falla de planta {f["falla_planta"]!r}')
        if f.get('reset_estable') is False:
            problemas.append(f'{i}: reset inestable')
        if f.get('esperas_agotadas', 0):
            problemas.append(f'{i}: {f["esperas_agotadas"]} esperas agotadas')
        if f['delta'] != protocolo.delta or f['t_max'] != protocolo.t_max:
            problemas.append(f'{i}: delta/t_max distintos del protocolo')
        if f['exito']:
            if not (math.isfinite(f['t_loc']) and f['t_loc'] <= protocolo.t_max):
                problemas.append(f'{i}: exitosa sin t_loc valido')
        elif not sin_corte:
            if math.isfinite(f['t_loc']):
                problemas.append(f'{i}: fallida con t_loc')
            if f['t_final'] < protocolo.t_max:
                problemas.append(f'{i}: fallida que termina antes de t_max '
                                 f'({f["t_final"]} s)')
        clave = (f['mapa_id'], f['nivel_ruido_idx'], f['repeticion'])
        semillas.setdefault(clave, set()).add(f['semilla_escenario'])
    for clave, s in semillas.items():
        if len(s) != 1:
            problemas.append(f'instancia {clave}: {len(s)} semillas de escenario '
                             '(el pareo no es real)')
    return problemas


# --------------------------------------------------------------------------
# Estructura pareada por nivel
# --------------------------------------------------------------------------


@dataclass
class Nivel:
    """Un nivel de ruido: instancias (mapa, rep) x estrategias, pareadas."""
    idx: int
    multiplicador: float
    estrategias: List[str]
    instancias: List[Tuple[int, int]]
    mapas: np.ndarray
    columnas: Dict[str, np.ndarray] = field(default_factory=dict)

    def columna(self, nombre: str, estrategias: Optional[Sequence[str]] = None) -> np.ndarray:
        m = self.columnas[nombre]
        if estrategias is None:
            return m
        return m[:, [self.estrategias.index(e) for e in estrategias]]


_COLUMNAS_NIVEL = ('exito', 't_loc', 'ms_por_paso', 'memoria_pico_bytes',
                   'exito_4m', 'exito_5m', 'longitud', 'cobertura', 'd_min',
                   'e_loc', 'estimacion_propia')


def armar_niveles(filas: Sequence[Dict[str, object]], protocolo: Protocolo,
                  subexperimento: str = 'principal') -> Dict[int, Nivel]:
    """Matrices pareadas por nivel, con las estrategias en el orden del YAML."""
    niveles: Dict[int, Nivel] = {}
    sub = [f for f in filas if f['subexperimento'] == subexperimento]
    for idx, mult in enumerate(protocolo.multiplicadores_ruido):
        estr = [e.id for e in protocolo.estrategias if idx in protocolo.niveles_para(e)]
        del_nivel = [f for f in sub if f['nivel_ruido_idx'] == idx]
        if not del_nivel:
            continue
        instancias = sorted({(f['mapa_id'], f['repeticion']) for f in del_nivel})
        pos = {k: i for i, k in enumerate(instancias)}
        presentes = sorted({f['estrategia'] for f in del_nivel}, key=estr.index)
        cols = {c: np.full((len(instancias), len(presentes)), np.nan)
                for c in _COLUMNAS_NIVEL if c in del_nivel[0]}
        lleno = np.zeros((len(instancias), len(presentes)), dtype=bool)
        for f in del_nivel:
            i, j = pos[(f['mapa_id'], f['repeticion'])], presentes.index(f['estrategia'])
            if lleno[i, j]:
                raise ErrorDeDatos(f'celda repetida: {f["identificador"]}')
            lleno[i, j] = True
            for c in cols:
                cols[c][i, j] = float(f[c])
        if not lleno.all():
            raise ErrorDeDatos(f'nivel {idx}: faltan celdas (el pareo no esta completo)')
        niveles[idx] = Nivel(idx, mult, presentes, instancias,
                             np.array([m for m, _ in instancias]), cols)
    return niveles


# --------------------------------------------------------------------------
# Exito por nivel (decisiones 1, 2, 3, 9, 10)
# --------------------------------------------------------------------------


# Textos fijos del informe (presentacion; no alteran ningun calculo).
LEYENDA_MARCAS_PARES = (
    'Marcas descriptivas (no cambian el veredicto, que lo da Tango con Holm): '
    '**Limítrofe** = el IC 95 % excluye el 0 pero el p de Holm es ≥ 0,05 (decisión 3d); '
    '**IC 90 % en ±15 sin Holm** = el IC 90 % cae dentro del margen pero la equivalencia '
    'no sobrevive a Holm (enmienda 3); **Exacto discrepa** = sin corrección, Tango y '
    'McNemar exacto quedan a distinto lado de α = 0,05 (verificación declarada, decisión 1).')
NOTA_INCREMENTO_SIN_BASE = (
    'Incremento sobre la base: solo en ×1. La base es la memoria mediana del random walk, '
    'que corre únicamente en ×1 (no lee el sensor).')


def _pares_exito(exito: np.ndarray, nombres: Sequence[str], margen: float,
                 alfa: float, con_holm: bool = True) -> List[Dict[str, object]]:
    pares = []
    n = exito.shape[0]
    for i, j in combinations(range(len(nombres)), 2):
        b, c, _ = st.discordantes(exito[:, i].astype(bool), exito[:, j].astype(bool))
        lo, hi = st.tango_ic(b, c, n, 1 - alfa)
        lo90, hi90 = st.tango_ic(b, c, n, 1 - 2 * alfa)
        p = st.tango_p(b, c, n)
        p_ex = st.mcnemar_exacto(b, c)
        pares.append({'a': nombres[i], 'b': nombres[j], 'b_disc': b, 'c_disc': c,
                      'n': n, 'dif': (b - c) / n, 'p': p, 'ic95': (lo, hi),
                      'p_equiv': st.tango_tost(b, c, n, margen), 'ic90': (lo90, hi90),
                      'p_mcnemar_exacto': p_ex,
                      'discrepa_exacto': (p < alfa) != (p_ex < alfa)})
    if con_holm:
        for clave, origen in (('p_holm', 'p'), ('p_equiv_holm', 'p_equiv')):
            ajust = st.holm([q[origen] for q in pares])
            for q, a in zip(pares, ajust):
                q[clave] = float(a)
        for q in pares:
            q['veredicto'] = st.veredicto(q['p_holm'], q['p_equiv_holm'], alfa)
            excluye = q['ic95'][0] > 0 or q['ic95'][1] < 0
            q['limitrofe'] = excluye and q['p_holm'] >= alfa   # decision 3d
            # Enmienda 3 (06/11): IC 90 % dentro de +-margen pero sin
            # equivalencia tras Holm. Descriptiva: NO cambia el veredicto.
            q['equiv_sin_correccion'] = _dentro(q['ic90'], margen) and q['p_equiv_holm'] >= alfa
    return pares


def _dentro(ic: Sequence[float], margen: float) -> bool:
    return -margen < ic[0] and ic[1] < margen


def _letras(tasas: Dict[str, float], pares: Sequence[Dict[str, object]],
            alfa: float) -> Dict[str, str]:
    orden = sorted(tasas, key=lambda e: -tasas[e])
    distintos = [(q['a'], q['b']) for q in pares if q['p_holm'] < alfa]
    return st.letras_grupos(orden, distintos)


def analizar_exito(nivel: Nivel, margen: float = 0.15, alfa: float = 0.05,
                   columna: str = 'exito') -> Dict[str, object]:
    exito = nivel.columna(columna)
    tasas = {e: float(exito[:, k].mean()) for k, e in enumerate(nivel.estrategias)}
    q = st.cochran_q(exito)
    pares = _pares_exito(exito, nivel.estrategias, margen, alfa)
    return {'nivel': nivel.idx, 'multiplicador': nivel.multiplicador,
            'n_instancias': exito.shape[0], 'tasas': tasas,
            'cochran': {'q': q.q, 'gl': q.gl, 'p': q.p,
                        'n_concordantes': q.n_concordantes},
            'pares': pares, 'letras': _letras(tasas, pares, alfa)}


# --------------------------------------------------------------------------
# Tiempo (decision 4)
# --------------------------------------------------------------------------

CORTES_T_MAX = (100.0, 200.0, 300.0)


def analizar_tiempo(nivel: Nivel, t_max: float) -> Dict[str, object]:
    exito = nivel.columna('exito').astype(bool)
    t_loc = nivel.columna('t_loc')
    restr = np.column_stack([st.tiempo_restringido(exito[:, k], t_loc[:, k], t_max)
                             for k in range(len(nivel.estrategias))])
    grilla = np.arange(0.0, t_max + 1.0, 1.0)
    por_estr = {}
    for k, e in enumerate(nivel.estrategias):
        exitosas = t_loc[exito[:, k], k]
        por_estr[e] = {
            'media_restringida': float(restr[:, k].mean()),
            'curva': st.exito_acumulado(exito[:, k], t_loc[:, k], grilla).tolist(),
            'exito_en': {str(int(t)): float(np.mean(exito[:, k] & (t_loc[:, k] <= t)))
                         for t in CORTES_T_MAX},
            't_loc_exitosas': ({'n': int(exitosas.size),
                                'mediana': float(np.median(exitosas)),
                                'min': float(exitosas.min()), 'max': float(exitosas.max())}
                               if exitosas.size else {'n': 0}),
        }
    pares = []
    for i, j in combinations(range(len(nivel.estrategias)), 2):
        w = st.wilcoxon_pratt(restr[:, i], restr[:, j])
        pares.append({'a': nivel.estrategias[i], 'b': nivel.estrategias[j],
                      'z': w.z, 'p': w.p, 'r': w.r, 'n_ceros': w.n_ceros,
                      'dif_media_s': float(restr[:, i].mean() - restr[:, j].mean())})
    for q, a in zip(pares, st.holm([q['p'] for q in pares])):
        q['p_holm'] = float(a)
    return {'nivel': nivel.idx, 'grilla_s': grilla.tolist(),
            'por_estrategia': por_estr, 'pares': pares}


# --------------------------------------------------------------------------
# Robustez (decision 5)
# --------------------------------------------------------------------------


def _vector_caidas(muestra: List[np.ndarray]) -> np.ndarray:
    base = muestra[0]
    partes = []
    for otro in muestra[1:]:
        c = st.caidas(base, otro)
        partes.extend([c['absoluta'], c['relativa'], c['dif_absoluta'], c['dif_relativa']])
    return np.concatenate(partes)


def analizar_robustez(niveles: Dict[int, Nivel], n_boot: int = 10_000,
                      semilla: int = 20261106, n_ampliado: int = 100_000) -> Dict[str, object]:
    """Caidas de x1 a cada nivel con ruido, para los algoritmos con sensor.

    Familias de Holm (decision 5b): (a) caida de cada algoritmo y (b) diferencia
    de caidas entre pares, cada una por separado para la absoluta y la relativa.
    Regla 11c: si algun p cae en [0,045; 0,055] se repite TODO con n_ampliado.
    """
    ruidosos = sorted(k for k in niveles if k != 0)
    sensor = niveles[ruidosos[0]].estrategias
    grupos = [st.Grupo(niveles[0].columna('exito', sensor), niveles[0].mapas)]
    grupos += [st.Grupo(niveles[k].columna('exito', sensor), niveles[k].mapas)
               for k in ruidosos]
    observado = _vector_caidas([g.datos for g in grupos])
    pares = [f'{a}-{b}' for a, b in combinations(sensor, 2)]
    etiquetas = []
    for k in ruidosos:
        for medida, nombres in (('absoluta', sensor), ('relativa', sensor),
                                ('dif_absoluta', pares), ('dif_relativa', pares)):
            etiquetas += [(k, medida, n) for n in nombres]

    def correr(n):
        boot = st.bootstrap_estratificado(grupos, _vector_caidas, n, semilla)
        filas = []
        for col, (k, medida, nombre) in enumerate(etiquetas):
            b = boot[:, col]
            filas.append({'nivel': k, 'medida': medida, 'quien': nombre,
                          'observado': float(observado[col]),
                          'ic95': st.ic_percentil(b), 'p': st.p_bootstrap(b),
                          'n_nan': int(np.sum(np.isnan(b)))})
        return filas
    filas = correr(n_boot)
    usado = n_boot
    if any(st.requiere_ampliar(f['p']) for f in filas):
        filas = correr(n_ampliado)
        usado = n_ampliado
    for familia in ('absoluta', 'relativa', 'dif_absoluta', 'dif_relativa'):
        sel = [f for f in filas if f['medida'] == familia]
        for f, a in zip(sel, st.holm([f['p'] for f in sel])):
            f['p_holm'] = float(a)
    return {'estrategias': sensor, 'remuestreos': usado, 'semilla': semilla,
            'filas': filas}


# --------------------------------------------------------------------------
# Downwash en la formal (decision 11f)
# --------------------------------------------------------------------------


def analizar_downwash(principal: Nivel, gemelas: Nivel, margen: float = 0.15,
                      alfa: float = 0.05) -> Dict[str, object]:
    if principal.instancias != gemelas.instancias:
        raise ErrorDeDatos('las gemelas con downwash no parean con la principal')
    filas = []
    for e in gemelas.estrategias:
        con = gemelas.columna('exito', [e])[:, 0].astype(bool)
        sin = principal.columna('exito', [e])[:, 0].astype(bool)
        b, c, n = st.discordantes(con, sin)
        filas.append({'estrategia': e, 'tasa_con': float(con.mean()),
                      'tasa_sin': float(sin.mean()), 'b_disc': b, 'c_disc': c, 'n': n,
                      'dif': (b - c) / n, 'p': st.tango_p(b, c, n),
                      'ic95': st.tango_ic(b, c, n, 1 - alfa),
                      'p_equiv': st.tango_tost(b, c, n, margen),
                      'ic90': st.tango_ic(b, c, n, 1 - 2 * alfa)})
    for clave, origen in (('p_holm', 'p'), ('p_equiv_holm', 'p_equiv')):
        for f, a in zip(filas, st.holm([f[origen] for f in filas])):
            f[clave] = float(a)
    for f in filas:
        f['veredicto'] = st.veredicto(f['p_holm'], f['p_equiv_holm'], alfa)
        f['equiv_sin_correccion'] = _dentro(f['ic90'], margen) and f['p_equiv_holm'] >= alfa
    return {'filas': filas}


def trayectorias_identicas(ruta_series: str, principal: Nivel,
                           estrategias: Sequence[str], fase: str = 'formal') -> Dict[str, int]:
    """Cuantas gemelas con downwash vuelan EXACTAMENTE igual que su principal
    (lectura obligatoria de la decision 11f)."""
    import os
    salida = {}
    for e in estrategias:
        iguales = 0
        for mapa, rep in principal.instancias:
            base = f'{fase}__mapa{mapa}__ruido{principal.idx}__{e}__rep{rep:03d}'
            a = np.load(os.path.join(ruta_series, base + '.npz'))['trayectoria']
            b = np.load(os.path.join(ruta_series, base + '__downwash.npz'))['trayectoria']
            iguales += int(a.shape == b.shape and np.array_equal(a, b))
        salida[e] = iguales
    return salida


# --------------------------------------------------------------------------
# Descriptivos: por mapa, costo y memoria (decisiones 6 y 8)
# --------------------------------------------------------------------------


def _resumen(v: np.ndarray) -> Dict[str, object]:
    v = np.asarray(v, dtype=float)
    v = v[np.isfinite(v)]
    if not v.size:
        return {'n': 0}
    return {'n': int(v.size), 'mediana': float(np.median(v)),
            'min': float(v.min()), 'max': float(v.max())}


def metricas_secundarias(nivel: Nivel, delta: float) -> Dict[str, object]:
    """Longitud, cobertura y error de localizacion, SOLO descriptivos
   .

    Longitud y cobertura van SEPARADAS por resultado: una exitosa se corta
    antes, asi que promediarlas juntas volveria a medir el exito. e_loc solo en
    las exitosas y sin comparar entre familias: sin estimador propio es la
    posicion final, acotada por delta por construccion. Para las estrategias
    con estimador propio se da ademas la fraccion de corridas exitosas con
    e_loc <= delta.
    """
    exito = nivel.columna('exito').astype(bool)
    salida: Dict[str, object] = {}
    for k, e in enumerate(nivel.estrategias):
        d: Dict[str, object] = {}
        for col in ('longitud', 'cobertura'):
            if col in nivel.columnas:
                v = nivel.columna(col)[:, k]
                d[col] = {'exitosas': _resumen(v[exito[:, k]]),
                          'fallidas': _resumen(v[~exito[:, k]])}
        if 'e_loc' in nivel.columnas:
            el = nivel.columna('e_loc')[:, k]
            propia = (bool(np.all(nivel.columna('estimacion_propia')[:, k] == 1))
                      if 'estimacion_propia' in nivel.columnas else None)
            d['e_loc'] = {'exitosas': _resumen(el[exito[:, k]]), 'estimacion_propia': propia}
            if propia:
                finita = np.where(np.isfinite(el), el, np.inf)
                d['e_loc']['tasa_shat_en_delta'] = float(np.mean(exito[:, k] & (finita <= delta)))
        salida[e] = d
    return salida


def por_mapa(nivel: Nivel, alfa: float = 0.05, t_max: float = 300.0) -> Dict[str, object]:
    """Decision 6: todas las metricas por mapa, SIN p (6a), y el IC de Tango de
    cada par por mapa para el grafico de bosque (6b, descriptivo)."""
    exito = nivel.columna('exito')
    tasas = {}
    metricas = {}
    ics = []
    for m in np.unique(nivel.mapas):
        sel = nivel.mapas == m
        tasas[int(m)] = {e: float(exito[sel, k].mean())
                         for k, e in enumerate(nivel.estrategias)}
        sub = Nivel(nivel.idx, nivel.multiplicador, nivel.estrategias,
                    [ins for ins, s_ in zip(nivel.instancias, sel) if s_], nivel.mapas[sel],
                    {c: v[sel] for c, v in nivel.columnas.items()})
        restr = {e: float(np.mean(st.tiempo_restringido(
                    sub.columna('exito')[:, k].astype(bool), sub.columna('t_loc')[:, k], t_max)))
                 for k, e in enumerate(nivel.estrategias)}
        costo = costo_memoria(sub, base='__ninguna__')
        sec = metricas_secundarias(sub, float('inf'))
        metricas[int(m)] = {e: {'exito': tasas[int(m)][e], 'media_restringida': restr[e],
                                'ms_mediana': costo[e]['ms_mediana'],
                                'mem_mb_mediana': costo[e]['mem_mb_mediana'], **sec[e]}
                            for e in nivel.estrategias}
        for q in _pares_exito(exito[sel], nivel.estrategias, 0.15, alfa, con_holm=False):
            ics.append({'mapa': int(m), 'a': q['a'], 'b': q['b'], 'dif': q['dif'],
                        'ic95': q['ic95']})
    return {'nivel': nivel.idx, 'tasas': tasas, 'metricas': metricas, 'diferencias': ics}


def ruido_vs_baselines(niveles: Dict[int, Nivel]) -> Dict[str, object]:
    """Decision 10d: tasas de los algoritmos con sensor
    en x2,5 y x5 al lado de las de las baselines en x1. Grupos independientes,
    SIN letras ni veredicto (las baselines no leen el sensor)."""
    base = niveles[0]
    ruidosos = sorted(k for k in niveles if k != 0)
    if not ruidosos:
        return {'filas': []}
    sensor = niveles[ruidosos[0]].estrategias
    baselines = [e for e in base.estrategias if e not in sensor]
    filas = []
    for k in ruidosos:
        filas.append({'nivel': k, 'multiplicador': niveles[k].multiplicador,
                      'sensor': {e: float(niveles[k].columna('exito', [e]).mean()) for e in sensor},
                      'baselines_x1': {e: float(base.columna('exito', [e]).mean())
                                       for e in baselines}})
    return {'filas': filas}


def asignar_dmd(pares: Sequence[Dict[str, object]], tabla: Sequence[Dict[str, object]],
                m: int) -> None:
    """Decisiones 10b y 13d: a cada par le corresponde la DMD REGISTRADA antes
    de la corrida real (resultados/e7_potencia), en la fila de la familia m con
    el psi de la tabla igual o mayor que el observado (lado conservador). No se
    recalcula nada con los resultados. Si el psi observado supera el mayor de la
    tabla, 'dmd' queda en None ('fuera de la tabla')."""
    filas = sorted((f for f in tabla if int(f['m']) == m), key=lambda f: f['psi'])
    if not filas:
        raise ValueError(f'la tabla de potencia no tiene la familia m = {m}')
    for q in pares:
        psi = (q['b_disc'] + q['c_disc']) / q['n']
        fila = next((f for f in filas if f['psi'] >= psi - 1e-12), None)
        q['psi_obs'] = psi
        q['dmd'] = (None if fila is None else
                    {'psi_tabla': fila['psi'], 'holm_inferior': fila['holm_inferior'],
                     'holm_superior': fila['holm_superior']})


def costo_memoria(nivel: Nivel, base: str = 'random_walk') -> Dict[str, object]:
    ms = nivel.columna('ms_por_paso')
    mem = nivel.columna('memoria_pico_bytes') / 2 ** 20
    salida = {}
    med_base = (float(np.median(mem[:, nivel.estrategias.index(base)]))
                if base in nivel.estrategias else None)
    for k, e in enumerate(nivel.estrategias):
        salida[e] = {
            'ms_mediana': float(np.median(ms[:, k])), 'ms_min': float(ms[:, k].min()),
            'ms_max': float(ms[:, k].max()),
            # Enmienda 1 (06/11): p95 ENTRE corridas de la mediana por corrida;
            # E6 no registro el tiempo de cada decision.
            'ms_p95_entre_corridas': float(np.percentile(ms[:, k], 95)),
            'mem_mb_mediana': float(np.median(mem[:, k])),
            'mem_mb_min': float(mem[:, k].min()), 'mem_mb_max': float(mem[:, k].max()),
            'mem_incremento_mb': (float(np.median(mem[:, k])) - med_base
                                  if med_base is not None else None),
        }
    return salida


def anexo_costo_memoria(nivel: Nivel) -> Dict[str, object]:
    """Friedman + Wilcoxon-Pratt + Holm 'por fidelidad' (decision 8c)."""
    salida = {}
    for col in ('ms_por_paso', 'memoria_pico_bytes'):
        m = nivel.columna(col)
        fr = friedmanchisquare(*[m[:, k] for k in range(m.shape[1])])
        pares = []
        for i, j in combinations(range(m.shape[1]), 2):
            w = st.wilcoxon_pratt(m[:, i], m[:, j])
            pares.append({'a': nivel.estrategias[i], 'b': nivel.estrategias[j],
                          'z': w.z, 'p': w.p, 'r': w.r})
        for q, a in zip(pares, st.holm([q['p'] for q in pares])):
            q['p_holm'] = float(a)
        salida[col] = {'friedman': {'estadistico': float(fr.statistic), 'p': float(fr.pvalue)},
                       'pares': pares}
    return salida


# --------------------------------------------------------------------------
# Sensibilidad a delta (decision 7)
# --------------------------------------------------------------------------


def niveles_con_delta(niveles: Dict[int, Nivel], sin_corte: Optional[Dict[int, Nivel]],
                      delta_chico: float = 2.0) -> Dict[float, Dict[int, Nivel]]:
    """Copias de los niveles con la columna 'exito' redefinida para cada delta:
    4 y 5 m de la formal (exito_4m/5m), 2 m de las sin corte (d_min <= 2)."""
    salida: Dict[float, Dict[int, Nivel]] = {3.0: niveles}
    for delta, col in ((4.0, 'exito_4m'), (5.0, 'exito_5m')):
        salida[delta] = {k: Nivel(n.idx, n.multiplicador, n.estrategias, n.instancias,
                                  n.mapas, {**n.columnas, 'exito': n.columnas[col]})
                         for k, n in niveles.items()}
    if sin_corte is not None:
        salida[delta_chico] = {}
        for k, n in niveles.items():
            s = sin_corte[k]
            if s.instancias != n.instancias or s.estrategias != n.estrategias:
                raise ErrorDeDatos('las sin corte no parean con la formal')
            salida[delta_chico][k] = Nivel(
                n.idx, n.multiplicador, n.estrategias, n.instancias, n.mapas,
                {**n.columnas, 'exito': (s.columnas['d_min'] <= delta_chico).astype(float)})
    return salida


def sensibilidad_delta(por_delta: Dict[float, Dict[int, Nivel]],
                       margen: float = 0.15, alfa: float = 0.05) -> Dict[str, object]:
    resultados = {d: {k: analizar_exito(n, margen, alfa) for k, n in nv.items()}
                  for d, nv in por_delta.items()}
    cambios = []
    for d, por_nivel in resultados.items():
        if d == 3.0:
            continue
        for k, r in por_nivel.items():
            ref = {(q['a'], q['b']): q['veredicto'] for q in resultados[3.0][k]['pares']}
            for q in r['pares']:
                if q['veredicto'] != ref[(q['a'], q['b'])]:
                    cambios.append({'delta': d, 'nivel': k, 'par': (q['a'], q['b']),
                                    'con_3m': ref[(q['a'], q['b'])], 'con_delta': q['veredicto']})
            if r['letras'] != resultados[3.0][k]['letras']:
                cambios.append({'delta': d, 'nivel': k, 'letras_3m': resultados[3.0][k]['letras'],
                                'letras_delta': r['letras']})
    return {'tasas': {str(d): {k: r['tasas'] for k, r in pn.items()}
                      for d, pn in resultados.items()},
            'pares': {str(d): {k: [{x: q[x] for x in ('a', 'b', 'dif', 'ic95', 'veredicto')}
                                   for q in r['pares']] for k, r in pn.items()}
                      for d, pn in resultados.items()},
            'cambios_respecto_de_3m': cambios}


def coherencia_sin_corte(niveles: Dict[int, Nivel], sin_corte: Dict[int, Nivel],
                         delta: float = 3.0) -> int:
    """Cuantas celdas difieren entre el exito de la formal y d_min <= delta de
    las sin corte (deberian ser 0: vuelan igual hasta el corte)."""
    return int(sum(np.sum((sin_corte[k].columnas['d_min'] <= delta)
                          != niveles[k].columnas['exito'].astype(bool))
                   for k in niveles))


# --------------------------------------------------------------------------
# Todo junto
# --------------------------------------------------------------------------


def analisis_completo(formal: Sequence[Dict[str, object]], protocolo: Protocolo,
                      sin_corte: Optional[Sequence[Dict[str, object]]] = None,
                      n_boot: int = 10_000, semilla_boot: int = 20261106,
                      margen: float = 0.15, alfa: float = 0.05,
                      dmd_tabla: Optional[Sequence[Dict[str, object]]] = None) -> Dict[str, object]:
    """Todo el plan. `dmd_tabla` = filas 'dmd_tango' de la potencia registrada
    (resultados/e7_potencia/metadatos.json); sin ella no se asigna la DMD."""
    niveles = armar_niveles(formal, protocolo, 'principal')
    gemelas = armar_niveles(formal, protocolo, 'downwash')
    nv_sc = armar_niveles(sin_corte, protocolo, 'sin_corte') if sin_corte else None
    salida: Dict[str, object] = {
        'exito': {k: analizar_exito(n, margen, alfa) for k, n in niveles.items()},
        'tiempo': {k: analizar_tiempo(n, protocolo.t_max) for k, n in niveles.items()},
        'robustez': analizar_robustez(niveles, n_boot, semilla_boot),
        'downwash': analizar_downwash(niveles[0], gemelas[0], margen, alfa),
        'por_mapa': {k: por_mapa(n, alfa, protocolo.t_max) for k, n in niveles.items()},
        'metricas_secundarias': {k: metricas_secundarias(n, protocolo.delta)
                                 for k, n in niveles.items()},
        'ruido_vs_baselines': ruido_vs_baselines(niveles),
        'costo_memoria': {k: costo_memoria(n) for k, n in niveles.items()},
        'anexo_costo_memoria': anexo_costo_memoria(niveles[0]),
        'sensibilidad_delta': sensibilidad_delta(niveles_con_delta(niveles, nv_sc),
                                                 margen, alfa),
    }
    if nv_sc is not None:
        salida['celdas_incoherentes_sin_corte'] = coherencia_sin_corte(niveles, nv_sc)
    if dmd_tabla is not None:
        for ex in salida['exito'].values():
            asignar_dmd(ex['pares'], dmd_tabla, len(ex['pares']))
        asignar_dmd(salida['downwash']['filas'], dmd_tabla, len(salida['downwash']['filas']))
    return salida


# --------------------------------------------------------------------------
# Informe (decisiones 9c y 11g: formato fijo)
# --------------------------------------------------------------------------


def _f(x: float, decimales: int = 1) -> str:
    """Numero con coma decimal; sin '-0,0'."""
    texto = f'{x:.{decimales}f}'
    if float(texto) == 0:
        texto = texto.lstrip('-')
    return texto.replace('.', ',')


def _pct(x: float) -> str:
    return _f(100 * x)


def _p(p: float) -> str:
    return '< 0,001' if p < 0.001 else f'{p:.3f}'.replace('.', ',')


def _ic(ic: Sequence[float]) -> str:
    return f'[{_pct(ic[0])} ; {_pct(ic[1])}]'


def _dmd(q: Dict[str, object]) -> str:
    if 'dmd' not in q:
        return ''
    d = q['dmd']
    if d is None:
        return f'ψ {_pct(q["psi_obs"])} % > tabla'

    def pts(x):
        return 'no alcanza' if x is None else _f(100 * x, 0)
    return f'{pts(d["holm_inferior"])} / {pts(d["holm_superior"])}'


def _res(d: Dict[str, object], decimales: int = 1, escala: float = 1.0) -> str:
    if not d.get('n'):
        return '—'
    return (f'{d["n"]}: {_f(escala * d["mediana"], decimales)} '
            f'[{_f(escala * d["min"], decimales)} ; {_f(escala * d["max"], decimales)}]')


def _mult(r: Dict[str, object], k) -> str:
    return '×' + _f(r['exito'][k]['multiplicador'])


def _miles(n: int) -> str:
    return f'{int(n):,}'.replace(',', ' ')


def informe_markdown(r: Dict[str, object], meta: Dict[str, object]) -> str:
    """Tablas del analisis en markdown. Sin interpretacion: eso es de E7/E8."""
    fuente = {'sintetica': 'datos sintéticos (ensayo en seco)', 'real': 'datos reales'}
    L: List[str] = [f'# Análisis de E7 — {fuente.get(meta.get("fuente"), meta.get("fuente", "?"))}', '']
    for k, v in meta.items():
        L.append(f'- {k}: {v}')
    L.append('')
    hay_dmd = any('dmd' in q for ex in r['exito'].values() for q in ex['pares'])
    for k, ex in r['exito'].items():
        pq = _p(ex["cochran"]["p"])
        L += [f'## Éxito — nivel {k} ({_mult(r, k)})', '',
              f'Cochran Q = {_f(ex["cochran"]["q"], 2)}, gl = {ex["cochran"]["gl"]}, '
              f'p {pq if pq.startswith("<") else "= " + pq}; instancias concordantes: '
              f'{ex["cochran"]["n_concordantes"]} de {ex["n_instancias"]}', '',
              '| Estrategia | Éxito % | Grupo |', '|---|---|---|']
        for e in sorted(ex['tasas'], key=lambda e: -ex['tasas'][e]):
            L.append(f'| {e} | {_pct(ex["tasas"][e])} | {ex["letras"][e]} |')
        equiv = [f'{q["a"]} ≡ {q["b"]}' for q in ex['pares'] if q['veredicto'] == 'equivalentes']
        margen = [f'{q["a"]} – {q["b"]}' for q in ex['pares']
                  if q['veredicto'] == 'distintos dentro del margen']
        L += ['', 'Letras: grupos **no distinguibles con este diseño** (decisión 10b; nunca '
              '"iguales"). La DMD de cada par está en la tabla de pares. '
              f'Equivalentes (≡): {", ".join(equiv) or "ninguno"}. '
              f'Distintos pero dentro del margen: {", ".join(margen) or "ninguno"}.']
        L += ['', '| Par | Dif. (pts) | IC 95 % | p | p Holm | IC 90 % | p equiv. Holm '
              '| Veredicto | Limítrofe | IC 90 % en ±15 sin Holm | Exacto discrepa'
              + (' | DMD α/m / α (pts) |' if hay_dmd else ' |'),
              '|---|---|---|---|---|---|---|---|---|---|---|' + ('---|' if hay_dmd else '')]
        for q in ex['pares']:
            L.append(f'| {q["a"]} – {q["b"]} | {_pct(q["dif"])} | {_ic(q["ic95"])} | '
                     f'{_p(q["p"])} | {_p(q["p_holm"])} | {_ic(q["ic90"])} | '
                     f'{_p(q["p_equiv_holm"])} | {q["veredicto"]} | '
                     f'{"sí" if q["limitrofe"] else ""} | '
                     f'{"sí" if q["equiv_sin_correccion"] else ""} | '
                     f'{"sí" if q["discrepa_exacto"] else ""} |'
                     + (f' {_dmd(q)} |' if hay_dmd else ''))
        L += ['', LEYENDA_MARCAS_PARES, '']
    rvb = r.get('ruido_vs_baselines', {}).get('filas', [])
    if rvb:
        L += ['## Algoritmos con sensor en ruido alto frente a las baselines en ×1 (decisión 10d)', '',
              'Descriptivo: grupos independientes (las baselines solo corrieron en ×1 y no leen '
              'el sensor), sin letras ni veredicto.', '']
        bases = list(rvb[0]['baselines_x1'])
        sensor = list(rvb[0]['sensor'])
        L += ['| Nivel | ' + ' | '.join(sensor) + ' | ' + ' | '.join(f'{b} (×1)' for b in bases) + ' |',
              '|---|' + '---|' * (len(sensor) + len(bases))]
        for f in rvb:
            L.append(f'| ×{_f(f["multiplicador"])} | ' + ' | '.join(_pct(f['sensor'][e]) for e in sensor)
                     + ' | ' + ' | '.join(_pct(f['baselines_x1'][b]) for b in bases) + ' |')
        L.append('')
    for k, t in r['tiempo'].items():
        L += [f'## Tiempo — nivel {k} ({_mult(r, k)})', '',
              '| Estrategia | Media restringida (s) | Éxito ≤100 s | ≤200 s | ≤300 s '
              '| t_loc exitosas: n, mediana [min ; max] |', '|---|---|---|---|---|---|']
        for e, d in t['por_estrategia'].items():
            te = d['t_loc_exitosas']
            txt = (f'{te["n"]}, {_f(te["mediana"], 0)} [{_f(te["min"], 0)} ; {_f(te["max"], 0)}]'
                   if te['n'] else '0')
            L.append(f'| {e} | {_f(d["media_restringida"], 0)} | {_pct(d["exito_en"]["100"])} | '
                     f'{_pct(d["exito_en"]["200"])} | {_pct(d["exito_en"]["300"])} | {txt} |')
        L += ['', 'El tiempo restringido mezcla éxito y rapidez: no confirma el éxito por separado '
              '(decisión 4b). t_loc de las exitosas: solo descriptivo (sesgo de supervivencia).', '',
              '| Par | Dif. media (s) | z | r | p | p Holm | empates |',
              '|---|---|---|---|---|---|---|']
        for q in t['pares']:
            L.append(f'| {q["a"]} – {q["b"]} | {_f(q["dif_media_s"], 0)} | {_f(q["z"], 2)} | '
                     f'{_f(q["r"], 2)} | {_p(q["p"])} | {_p(q["p_holm"])} | {q["n_ceros"]} |')
        L.append('')
    rb = r['robustez']
    L += [f'## Robustez (bootstrap: {rb["remuestreos"]} remuestreos, semilla {rb["semilla"]})', '',
          'Caídas en puntos (absoluta) o en % del éxito en ×1 (relativa). Familias de Holm: '
          'absoluta, relativa, diferencia absoluta y diferencia relativa, 6 pruebas cada una.', '',
          '| Nivel | Medida | Quién | Observado | IC 95 % | p | p Holm | NaN |',
          '|---|---|---|---|---|---|---|---|']
    for f in rb['filas']:
        L.append(f'| {f["nivel"]} | {f["medida"]} | {f["quien"]} | {_pct(f["observado"])} | '
                 f'{_ic(f["ic95"])} | {_p(f["p"])} | {_p(f["p_holm"])} | {f["n_nan"]} |')
    hay_dmd_dw = any('dmd' in f for f in r['downwash']['filas'])
    L += ['', '## Downwash (nivel ×1, gemelas)', '',
          '| Estrategia | Con % | Sin % | Dif. (pts) | IC 95 % | p | p Holm | IC 90 % '
          '| p equiv. Holm | Veredicto | IC 90 % en ±15 sin Holm'
          + (' | DMD α/m / α (pts) |' if hay_dmd_dw else ' |'),
          '|---|---|---|---|---|---|---|---|---|---|---|' + ('---|' if hay_dmd_dw else '')]
    for f in r['downwash']['filas']:
        L.append(f'| {f["estrategia"]} | {_pct(f["tasa_con"])} | {_pct(f["tasa_sin"])} | '
                 f'{_pct(f["dif"])} | {_ic(f["ic95"])} | {_p(f["p"])} | {_p(f["p_holm"])} | '
                 f'{_ic(f["ic90"])} | {_p(f["p_equiv_holm"])} | {f["veredicto"]} | '
                 f'{"sí" if f["equiv_sin_correccion"] else ""} |'
                 + (f' {_dmd(f)} |' if hay_dmd_dw else ''))
    L.append('\nDiscordantes por estrategia (con ≠ sin): ' +
             ', '.join(f'{f["estrategia"]} {f["b_disc"] + f["c_disc"]}' for f in r['downwash']['filas']) + '.')
    if 'trayectorias_identicas' in r:
        L.append(f'\nTrayectorias idénticas con y sin downwash: {r["trayectorias_identicas"]}')
    if 'metricas_secundarias' in r:
        L += ['', '## Longitud, cobertura y error de localización (descriptivo; enmienda 6)', '',
              'Longitud y cobertura separadas por resultado (una exitosa se corta antes). '
              'e_loc solo en las exitosas y sin comparar entre familias: sin estimador propio es '
              'la posición final, acotada por δ. Formato: n: mediana [min ; max].', '']
        for k, ms in r['metricas_secundarias'].items():
            L += [f'Nivel {k} ({_mult(r, k)}):', '',
                  '| Estrategia | Longitud exitosas (m) | Longitud fallidas (m) | Cobertura exitosas (%) '
                  '| Cobertura fallidas (%) | e_loc exitosas (m) | Estimador propio | Exitosas con ŝ ≤ δ (%) |',
                  '|---|---|---|---|---|---|---|---|']
            for e, d in ms.items():
                lo, co, el = d.get('longitud', {}), d.get('cobertura', {}), d.get('e_loc', {})
                prop = el.get('estimacion_propia')
                L.append(f'| {e} | {_res(lo.get("exitosas", {}), 0)} | {_res(lo.get("fallidas", {}), 0)} | '
                         f'{_res(co.get("exitosas", {}), 1, 100)} | {_res(co.get("fallidas", {}), 1, 100)} | '
                         f'{_res(el.get("exitosas", {}), 2)} | '
                         f'{"sí" if prop else ("no" if prop is False else "?")} | '
                         f'{_pct(el["tasa_shat_en_delta"]) if "tasa_shat_en_delta" in el else ""} |')
            L.append('')
    L += ['## Costo y memoria (descriptivo)', '']
    for k, cm in r['costo_memoria'].items():
        L += [f'Nivel {k} ({_mult(r, k)}):', '', '| Estrategia | ms mediana [min ; max] | ms p95 entre corridas '
              '| MB mediana [min ; max] | Incremento sobre la base (MB) |', '|---|---|---|---|---|']
        for e, d in cm.items():
            inc = '' if d['mem_incremento_mb'] is None else _f(d['mem_incremento_mb'])
            L.append(f'| {e} | {_f(d["ms_mediana"], 3)} [{_f(d["ms_min"], 3)} ; '
                     f'{_f(d["ms_max"], 3)}] | {_f(d["ms_p95_entre_corridas"], 3)} | '
                     f'{_f(d["mem_mb_mediana"])} '
                     f'[{_f(d["mem_mb_min"])} ; {_f(d["mem_mb_max"])}] | {inc} |')
        if any(d['mem_incremento_mb'] is None for d in cm.values()):
            L += ['', NOTA_INCREMENTO_SIN_BASE]
        L.append('')
    if 'tamano_modelo' in r:
        L += ['## Tamaño del modelo (bytes de pickle de estado_modelo)', '',
              '| Estrategia | Mapa 1 | Mapa 2 | Mapa 3 | Tipo |', '|---|---|---|---|---|']
        for e, d in r['tamano_modelo'].items():
            pm = d['por_mapa']
            L.append(f'| {e} | ' + ' | '.join(_miles(pm[m]) for m in sorted(pm)) +
                     f' | {d["tipo"]} |')
        L.append('')
    pm_all = r.get('por_mapa', {})
    if pm_all and any('metricas' in v for v in pm_all.values()):
        L += ['## Por mapa (descriptivo, sin p; decisión 6)', '',
              'En cada mapa cambian a la vez obstáculos, viento y ruido base: el efecto mapa es un '
              'paquete. Se busca consistencia del signo; una inversión es exploratoria.', '']
        for k, pmk in pm_all.items():
            L += [f'Nivel {k} ({_mult(r, k)}):', '',
                  '| Mapa | Estrategia | Éxito % | Media restringida (s) | Longitud exitosas / fallidas (m, mediana) '
                  '| Cobertura exitosas / fallidas (%, mediana) | ms mediana | MB mediana |',
                  '|---|---|---|---|---|---|---|---|']
            for m, por_e in pmk['metricas'].items():
                for e, d in por_e.items():
                    def med(x, esc=1.0, dec=0):
                        return _f(esc * x['mediana'], dec) if x.get('n') else '—'
                    lo, co = d.get('longitud', {}), d.get('cobertura', {})
                    L.append(f'| {m} | {e} | {_pct(d["exito"])} | {_f(d["media_restringida"], 0)} | '
                             f'{med(lo.get("exitosas", {}))} / {med(lo.get("fallidas", {}))} | '
                             f'{med(co.get("exitosas", {}), 100, 1)} / {med(co.get("fallidas", {}), 100, 1)} | '
                             f'{_f(d["ms_mediana"], 3)} | {_f(d["mem_mb_mediana"])} |')
            L += ['', 'IC 95 % de Tango por mapa (descriptivo, sin corrección múltiple; para el gráfico de bosque):', '',
                  '| Par | Mapa 1 | Mapa 2 | Mapa 3 |', '|---|---|---|---|']
            por_par: Dict[Tuple[str, str], Dict[int, Dict]] = {}
            for q in pmk['diferencias']:
                por_par.setdefault((q['a'], q['b']), {})[q['mapa']] = q
            for (a_, b_), mapas in por_par.items():
                L.append(f'| {a_} – {b_} | ' + ' | '.join(
                    f'{_pct(mapas[m]["dif"])} {_ic(mapas[m]["ic95"])}' for m in sorted(mapas)) + ' |')
            L.append('')
    if 'anexo_costo_memoria' in r:
        L += ['## Anexo: pruebas de costo y memoria (decisión 8c, "triviales", por fidelidad a la propuesta)', '']
        nombres = {'ms_por_paso': 'Costo (ms por paso)', 'memoria_pico_bytes': 'Memoria pico'}
        for col, d in r['anexo_costo_memoria'].items():
            L += [f'{nombres.get(col, col)}, nivel 0: Friedman χ² = {_f(d["friedman"]["estadistico"], 2)}, '
                  f'p {_p(d["friedman"]["p"]) if _p(d["friedman"]["p"]).startswith("<") else "= " + _p(d["friedman"]["p"])}', '',
                  '| Par | z | r | p | p Holm |', '|---|---|---|---|---|']
            for q in d['pares']:
                L.append(f'| {q["a"]} – {q["b"]} | {_f(q["z"], 2)} | {_f(q["r"], 2)} | '
                         f'{_p(q["p"])} | {_p(q["p_holm"])} |')
            L.append('')
    sd = r['sensibilidad_delta']
    deltas = sorted(sd['tasas'], key=float)
    L += ['## Sensibilidad a δ (descriptivo; enmienda 5)', '',
          'δ = 2 m sale de las corridas sin corte; 4 y 5 m de la formal. Cambiar δ cambia el criterio, '
          'no el vuelo. Solo tasas e intervalos, sin veredictos ni letras.', '']
    niveles_sd = list(sd['tasas'][deltas[0]])
    for k in niveles_sd:
        estr = list(sd['tasas']['3.0'][k]) if '3.0' in sd['tasas'] else list(sd['tasas'][deltas[0]][k])
        L += [f'Nivel {k} ({_mult(r, k)}), éxito %:', '',
              '| Estrategia | ' + ' | '.join(f'{_f(float(d), 0)} m' for d in deltas) + ' |',
              '|---|' + '---|' * len(deltas)]
        for e in estr:
            L.append(f'| {e} | ' + ' | '.join(_pct(sd['tasas'][d][k][e]) for d in deltas) + ' |')
        L += ['', 'IC 95 % de Tango por par (sensibilidad, sin Holm):', '',
              '| Par | ' + ' | '.join(f'{_f(float(d), 0)} m' for d in deltas) + ' |',
              '|---|' + '---|' * len(deltas)]
        por_par = {}
        for d in deltas:
            for q in sd['pares'][d][k]:
                por_par.setdefault((q['a'], q['b']), {})[d] = q
        for (a_, b_), dd in por_par.items():
            L.append(f'| {a_} – {b_} | ' + ' | '.join(
                f'{_pct(dd[d]["dif"])} {_ic(dd[d]["ic95"])}' for d in deltas) + ' |')
        L.append('')
    cambios = sd['cambios_respecto_de_3m']
    if not cambios:
        L.append('**Regla §7c:** ningún veredicto ni grupo cambia entre 2 y 5 m → las conclusiones '
                 'no dependen del δ elegido dentro de 2-5 m.')
    else:
        orden = lambda c: (float(c['delta']), int(c['nivel']))   # 2, 4, 5 m; luego nivel
        pares_c = sorted((c for c in cambios if 'par' in c), key=orden)
        grupos_c = sorted((c for c in cambios if 'par' not in c), key=orden)
        L.append(f'**Regla §7c:** con δ ≠ 3 m cambia el veredicto de {len(pares_c)} pares y los '
                 f'grupos en {len(grupos_c)} casos (se informa como limitación):')
        for c in pares_c:
            L.append(f'- δ = {_f(float(c["delta"]), 0)} m, {_mult(r, c["nivel"])}: '
                     f'{c["par"][0]} – {c["par"][1]}')
        for c in grupos_c:
            L.append(f'- δ = {_f(float(c["delta"]), 0)} m, {_mult(r, c["nivel"])}: cambian los grupos de desempeño')
    if 'celdas_incoherentes_sin_corte' in r:
        L.append(f'\nCeldas en que la formal y las sin corte (d_min ≤ 3) no coinciden: '
                 f'{r["celdas_incoherentes_sin_corte"]}')
    return '\n'.join(L) + '\n'


def a_json(objeto):
    """Convierte tuplas, numpy y claves no texto para json.dump."""
    if isinstance(objeto, dict):
        return {str(k): a_json(v) for k, v in objeto.items()}
    if isinstance(objeto, (list, tuple)):
        return [a_json(v) for v in objeto]
    if isinstance(objeto, (np.floating,)):
        return float(objeto)
    if isinstance(objeto, (np.integer,)):
        return int(objeto)
    if isinstance(objeto, np.bool_):
        return bool(objeto)
    return objeto
