"""Tests de la lectura, validacion y analisis completo de E7
(tesis_sim/analisis_e7.py, tesis_sim/datos_sinteticos.py, scripts/analisis_e7.py).

TODOS los datos son sinteticos (decision 12e): estos tests nunca abren las
tablas reales de E6.
"""

import csv
import json
import math
import os
import subprocess
import sys

import numpy as np
import pytest

from tesis_sim import analisis as st
from tesis_sim import analisis_e7 as a
from tesis_sim import datos_sinteticos as ds
from tesis_sim.config import cargar_entorno_comun, cargar_protocolo

RAIZ = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..', '..'))


@pytest.fixture(scope='module')
def entorno():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(entorno):
    return cargar_protocolo('protocolo.yaml', entorno)


VERDAD = ds.Verdad(
    exito={('lawnmower', 0): 0.9, ('trayectoria_predefinida', 0): 0.3,
           ('random_walk', 0): 0.02, ('dqn', 0): 0.5, ('dqn', 1): 0.1, ('dqn', 2): 0.1,
           ('kld_clustering', 0): 0.5, ('kld_clustering', 1): 0.5,
           ('kld_clustering', 2): 0.5, ('polilla', 0): 0.2, ('polilla', 1): 0.2,
           ('polilla', 2): 0.2},
    efecto_downwash={'polilla': 0.0, 'dqn': 0.0, 'kld_clustering': 0.6}, rho=0.6)


@pytest.fixture(scope='module')
def formal(protocolo, entorno):
    return ds.generar(protocolo, entorno, VERDAD, semilla=3)


@pytest.fixture(scope='module')
def sin_corte(protocolo, entorno):
    return ds.generar(protocolo, entorno, VERDAD, semilla=3, sin_corte=True)


@pytest.fixture(scope='module')
def niveles(formal, protocolo):
    return a.armar_niveles(formal, protocolo, 'principal')


# --------------------------------------------------------------------------
# Datos sinteticos y validacion
# --------------------------------------------------------------------------

def test_tablas_sinteticas_tienen_la_forma_de_la_formal(formal, sin_corte, protocolo, entorno):
    assert len(formal) == 1350 and len(sin_corte) == 1080
    assert a.validar(formal, protocolo, entorno) == []
    assert a.validar(sin_corte, protocolo, entorno, sin_corte=True) == []


def _copia(filas):
    return [dict(f) for f in filas]


@pytest.mark.parametrize('dano,esperado', [
    (lambda f: f.pop(), 'faltan'),
    (lambda f: f.append(dict(f[0])), 'repetidos'),
    (lambda f: f[0].update(falla_planta='despegue'), 'falla de planta'),
    (lambda f: f[0].update(reset_estable=False), 'reset inestable'),
    (lambda f: f[0].update(esperas_agotadas=2), 'esperas agotadas'),
    (lambda f: f[0].update(delta=4.0), 'delta/t_max'),
    (lambda f: f[0].update(semilla_escenario='otra'), 'pareo no es real'),
])
def test_validar_detecta_cada_anomalia(formal, protocolo, entorno, dano, esperado):
    filas = _copia(formal)
    dano(filas)
    assert any(esperado in p for p in a.validar(filas, protocolo, entorno))


def test_validar_detecta_fallida_que_termina_antes_de_t_max(formal, protocolo, entorno):
    """La decision 4 (curva acumulada = Kaplan-Meier) descansa en esto."""
    filas = _copia(formal)
    fallida = next(f for f in filas if not f['exito'])
    fallida['t_final'] = 250.0
    assert any('antes de t_max' in p for p in a.validar(filas, protocolo, entorno))


def test_validar_detecta_exitosa_sin_t_loc(formal, protocolo, entorno):
    filas = _copia(formal)
    next(f for f in filas if f['exito'])['t_loc'] = math.nan
    assert any('sin t_loc' in p for p in a.validar(filas, protocolo, entorno))


def test_leer_tabla_ida_y_vuelta(formal, tmp_path):
    ruta = tmp_path / 'tabla.csv'
    campos = list(formal[0].keys())
    with open(ruta, 'w', newline='') as f:
        w = csv.DictWriter(f, campos)
        w.writeheader()
        for fila in formal[:50]:
            w.writerow(fila)
    leidas = a.leer_tabla(str(ruta))
    for x, y in zip(leidas, formal[:50]):
        for c in campos:
            if isinstance(y[c], float) and math.isnan(y[c]):
                assert math.isnan(x[c])
            else:
                assert x[c] == y[c], c


def test_booleanos_estrictos():
    with pytest.raises(a.ErrorDeDatos):
        a.convertir_fila({'exito': 'true'})


# --------------------------------------------------------------------------
# Estructura pareada
# --------------------------------------------------------------------------

def test_niveles_tienen_la_forma_del_diseno(niveles, protocolo):
    assert set(niveles) == {0, 1, 2}
    assert niveles[0].estrategias == [e.id for e in protocolo.estrategias]
    assert niveles[1].estrategias == ['polilla', 'dqn', 'kld_clustering']
    for n in niveles.values():
        assert n.columna('exito').shape[0] == 90
        assert [int(np.sum(n.mapas == m)) for m in (1, 2, 3)] == [30, 30, 30]


def test_cada_celda_es_la_corrida_correcta(niveles, formal):
    rng = np.random.default_rng(0)
    principales = [f for f in formal if f['subexperimento'] == 'principal']
    for k in rng.choice(len(principales), 60, replace=False):
        f = principales[k]
        n = niveles[f['nivel_ruido_idx']]
        i = n.instancias.index((f['mapa_id'], f['repeticion']))
        j = n.estrategias.index(f['estrategia'])
        assert n.columnas['exito'][i, j] == float(f['exito'])
        assert n.columnas['ms_por_paso'][i, j] == f['ms_por_paso']


def test_celda_repetida_es_un_error(formal, protocolo):
    filas = _copia(formal)
    filas.append(dict(filas[0]))
    with pytest.raises(a.ErrorDeDatos):
        a.armar_niveles(filas, protocolo, 'principal')


# --------------------------------------------------------------------------
# Exito
# --------------------------------------------------------------------------

def test_exito_recupera_la_verdad_plantada(niveles):
    r = a.analizar_exito(niveles[0])
    pares = {(q['a'], q['b']): q for q in r['pares']}
    assert len(pares) == 15
    # 90 % contra 2 %: imposible no detectarlo.
    assert pares[('lawnmower', 'random_walk')]['veredicto'] == 'distintos'
    assert r['letras']['lawnmower'] != r['letras']['random_walk']
    assert r['cochran']['p'] < 0.001


def test_exito_coincide_con_el_nucleo_estadistico(niveles):
    """El ensamblado no altera los numeros: un par recalculado a mano."""
    n = niveles[0]
    r = a.analizar_exito(n)
    q = r['pares'][0]
    ea = n.columna('exito', [q['a']])[:, 0].astype(bool)
    eb = n.columna('exito', [q['b']])[:, 0].astype(bool)
    b, c, m = st.discordantes(ea, eb)
    assert (q['b_disc'], q['c_disc']) == (b, c)
    assert q['p'] == st.tango_p(b, c, m)
    assert q['ic95'] == st.tango_ic(b, c, m, 0.95)
    assert q['ic90'] == st.tango_ic(b, c, m, 0.90)
    assert q['p_equiv'] == st.tango_tost(b, c, m, 0.15)
    orden = sorted(r['tasas'], key=lambda e: -r['tasas'][e])
    distintos = [(x['a'], x['b']) for x in r['pares'] if x['p_holm'] < 0.05]
    assert r['letras'] == st.letras_grupos(orden, distintos)
    assert r['cochran']['q'] == st.cochran_q(n.columna('exito')).q
    ajust = st.holm([x['p'] for x in r['pares']])
    assert [x['p_holm'] for x in r['pares']] == pytest.approx(list(ajust))


def test_limitrofe_es_ic_que_excluye_cero_sin_holm(niveles):
    for q in a.analizar_exito(niveles[0])['pares']:
        excluye = q['ic95'][0] > 0 or q['ic95'][1] < 0
        assert q['limitrofe'] == (excluye and q['p_holm'] >= 0.05)


# --------------------------------------------------------------------------
# Tiempo
# --------------------------------------------------------------------------

def test_tiempo_curva_y_tasas_coinciden(niveles, protocolo):
    t = a.analizar_tiempo(niveles[0], protocolo.t_max)
    ex = a.analizar_exito(niveles[0])
    for e, d in t['por_estrategia'].items():
        assert d['curva'][-1] == pytest.approx(ex['tasas'][e])
        assert d['exito_en']['300'] == pytest.approx(ex['tasas'][e])
        assert np.all(np.diff(d['curva']) >= 0)
    assert len(t['pares']) == 15
    assert [q['p_holm'] for q in t['pares']] == pytest.approx(
        list(st.holm([q['p'] for q in t['pares']])))


# --------------------------------------------------------------------------
# Robustez
# --------------------------------------------------------------------------

@pytest.fixture(scope='module')
def robustez(niveles):
    return a.analizar_robustez(niveles, n_boot=400, semilla=5, n_ampliado=800)


def test_robustez_detecta_la_caida_plantada_del_dqn(robustez):
    filas = {(f['nivel'], f['medida'], f['quien']): f for f in robustez['filas']}
    for k in (1, 2):
        dqn = filas[(k, 'absoluta', 'dqn')]
        assert dqn['observado'] > 0.2 and dqn['ic95'][0] > 0
        assert filas[(k, 'absoluta', 'kld_clustering')]['ic95'][0] < 0.2


def test_robustez_familias_de_holm(robustez):
    for medida in ('absoluta', 'relativa', 'dif_absoluta', 'dif_relativa'):
        sel = [f for f in robustez['filas'] if f['medida'] == medida]
        assert len(sel) == 6
        assert [f['p_holm'] for f in sel] == pytest.approx(list(st.holm([f['p'] for f in sel])))


def test_robustez_amplia_si_un_p_cae_en_la_banda(niveles, monkeypatch):
    llamadas = []
    original = st.bootstrap_estratificado

    def espia(grupos, f, n, semilla):
        llamadas.append(n)
        return original(grupos, f, n, semilla)
    monkeypatch.setattr(st, 'bootstrap_estratificado', espia)
    # Un SOLO p en la banda basta para ampliar (any, no all).
    vistos = []

    def uno_solo(p):
        vistos.append(p)
        return len(vistos) == 1
    monkeypatch.setattr(st, 'requiere_ampliar', uno_solo)
    r = a.analizar_robustez(niveles, n_boot=100, semilla=1, n_ampliado=200)
    assert llamadas == [100, 200] and r['remuestreos'] == 200


# --------------------------------------------------------------------------
# Downwash
# --------------------------------------------------------------------------

def test_downwash_sin_efecto_y_con_efecto(formal, protocolo):
    nv = a.armar_niveles(formal, protocolo, 'principal')
    gem = a.armar_niveles(formal, protocolo, 'downwash')
    filas = {f['estrategia']: f for f in a.analizar_downwash(nv[0], gem[0])['filas']}
    for f in filas.values():
        assert f['dif'] == pytest.approx(f['tasa_con'] - f['tasa_sin'])
    for e in ('polilla', 'dqn'):
        assert filas[e]['b_disc'] == filas[e]['c_disc'] == 0
        assert filas[e]['p'] == 1.0
    # El kld cambia el exito en ~60 % de las gemelas: muchos discordantes.
    assert filas['kld_clustering']['b_disc'] + filas['kld_clustering']['c_disc'] > 30


def test_trayectorias_identicas(tmp_path, niveles):
    n = niveles[0]
    for mapa, rep in n.instancias:
        base = f'formal__mapa{mapa}__ruido0__dqn__rep{rep:03d}'
        tray = np.full((5, 4), float(mapa * 100 + rep))
        np.savez(tmp_path / f'{base}.npz', trayectoria=tray)
        otra = tray if rep % 2 == 0 else tray + 1e-9
        np.savez(tmp_path / f'{base}__downwash.npz', trayectoria=otra)
    assert a.trayectorias_identicas(str(tmp_path), n, ['dqn']) == {'dqn': 45}


# --------------------------------------------------------------------------
# Sensibilidad a delta y sin corte
# --------------------------------------------------------------------------

def test_sensibilidad_delta(niveles, sin_corte, protocolo):
    nv_sc = a.armar_niveles(sin_corte, protocolo, 'sin_corte')
    assert a.coherencia_sin_corte(niveles, nv_sc) == 0
    por_delta = a.niveles_con_delta(niveles, nv_sc)
    assert sorted(por_delta) == [2.0, 3.0, 4.0, 5.0]
    for k in (0, 1, 2):
        esperado = (nv_sc[k].columnas['d_min'] <= 2.0).astype(float)
        assert np.array_equal(por_delta[2.0][k].columnas['exito'], esperado)
        assert np.array_equal(por_delta[4.0][k].columnas['exito'], niveles[k].columnas['exito_4m'])
    r = a.sensibilidad_delta(por_delta)
    for k in (0, 1, 2):
        t2, t3 = r['tasas']['2.0'][k], r['tasas']['3.0'][k]
        t4, t5 = r['tasas']['4.0'][k], r['tasas']['5.0'][k]
        for e in t3:
            assert t2[e] <= t3[e] <= t4[e] <= t5[e]


def test_coherencia_sin_corte_detecta_una_celda_distinta(niveles, sin_corte, protocolo):
    nv_sc = a.armar_niveles(sin_corte, protocolo, 'sin_corte')
    nv_sc[0].columnas['d_min'] = nv_sc[0].columnas['d_min'].copy()
    i, j = np.argwhere(niveles[0].columnas['exito'] == 1)[0]
    nv_sc[0].columnas['d_min'][i, j] = 10.0
    assert a.coherencia_sin_corte(niveles, nv_sc) == 1


# --------------------------------------------------------------------------
# Todo junto: determinismo, JSON e informe
# --------------------------------------------------------------------------

def test_analisis_completo_es_determinista_y_serializable(formal, sin_corte, protocolo):
    """Decision 11g: dos corridas dan exactamente lo mismo."""
    r1 = a.analisis_completo(formal, protocolo, sin_corte, n_boot=200)
    r2 = a.analisis_completo(formal, protocolo, sin_corte, n_boot=200)
    j1 = json.dumps(a.a_json(r1), sort_keys=True)
    assert j1 == json.dumps(a.a_json(r2), sort_keys=True)
    texto = a.informe_markdown(r1, {'fuente': 'sintetica'})
    assert '## Éxito — nivel 0' in texto and '## Downwash' in texto


def test_formato_de_p_y_numeros():
    """Decision 9c / 11g: p con 3 decimales o '< 0,001'; coma decimal."""
    assert a._p(0.0004) == '< 0,001'
    assert a._p(0.0371) == '0,037'
    assert a._pct(0.5667) == '56,7'
    assert a._f(-0.00001) == '0,0'


# --------------------------------------------------------------------------
# El script: seguro de la corrida real
# --------------------------------------------------------------------------

def _script(*args):
    env = dict(os.environ, PYTHONPATH=os.path.join(RAIZ, 'src', 'tesis_sim') + os.pathsep
               + os.environ.get('PYTHONPATH', ''))
    return subprocess.run([sys.executable, os.path.join(RAIZ, 'scripts', 'analisis_e7.py'),
                           *args], capture_output=True, text=True, env=env)


def test_script_se_niega_a_los_datos_reales_sin_confirmacion(tmp_path):
    """Las rutas apuntan a archivos INEXISTENTES y la salida a tmp: aunque el
    seguro fallara (p. ej. en una mutacion), este test no puede leer ni
    escribir nada real. Sin esto, la mutacion que apago el seguro
    corrio el analisis real."""
    nada = str(tmp_path / 'no_existe.csv')
    r = _script('--fuente', 'real', '--tabla-formal', nada, '--tabla-sin-corte', nada,
                '--series', str(tmp_path), '--salida', str(tmp_path / 'salida'))
    assert r.returncode != 0
    assert 'UNA sola vez' in r.stderr
    assert not (tmp_path / 'salida').exists()


def test_ningun_test_llama_al_script_real_sin_rutas_falsas():
    """Guardia: toda llamada con '--fuente', 'real' en este archivo debe
    llevar '--tabla-formal'."""
    texto = open(__file__).read()
    patron = '_script(' + "'--fuente', 'real'"   # armado por partes: no se
    llamadas = [l for l in texto.splitlines() if patron in l]   # detecta a si mismo
    assert llamadas and all('--tabla-formal' in l for l in llamadas)


def test_script_ensayo_en_seco(tmp_path):
    salida = tmp_path / 'ensayo'
    r = _script('--salida', str(salida), '--n-boot', '200')
    assert r.returncode == 0, r.stderr
    for nombre in ('resultados.json', 'metadatos.json', 'informe.md', 'verdad_plantada.json'):
        assert (salida / nombre).exists()
    meta = json.loads((salida / 'metadatos.json').read_text())
    assert meta['fuente'] == 'sintetica' and meta['semilla_bootstrap'] == 20261106


# --------------------------------------------------------------------------
# Enmiendas del 06/11 (plan §Enmiendas)
# --------------------------------------------------------------------------

def test_enmienda_1_p95_entre_corridas(niveles):
    cm = a.costo_memoria(niveles[0])
    k = niveles[0].estrategias.index('dqn')
    esperado = np.percentile(niveles[0].columna('ms_por_paso')[:, k], 95)
    assert cm['dqn']['ms_p95_entre_corridas'] == pytest.approx(esperado)
    assert cm['dqn']['ms_mediana'] <= cm['dqn']['ms_p95_entre_corridas'] <= cm['dqn']['ms_max']


def test_enmienda_3_marca_descriptiva_no_cambia_el_veredicto(niveles):
    for k in niveles:
        for q in a.analizar_exito(niveles[k])['pares']:
            dentro = -0.15 < q['ic90'][0] and q['ic90'][1] < 0.15
            assert q['equiv_sin_correccion'] == (dentro and q['p_equiv_holm'] >= 0.05)
            assert q['veredicto'] == st.veredicto(q['p_holm'], q['p_equiv_holm'])


def test_enmienda_3_caso_del_ensayo():
    """Diferencia 0 con IC 90 % dentro de +-15: equivalente sin corregir,
    pero con 15 pruebas Holm lo deja 'no concluyente' -> marca = si."""
    exito = np.zeros((90, 6))
    rng = np.random.default_rng(0)
    exito[:, 0] = rng.random(90) < 0.5
    exito[:, 1] = exito[:, 0]
    exito[:12, 1] = 1 - exito[:12, 1]       # 12 discordantes, ~equilibrados
    for j in range(2, 6):
        exito[:, j] = rng.random(90) < 0.05 + 0.15 * j
    n = a.Nivel(0, 1.0, list('ABCDEF'), [(1 + i // 30, i % 30) for i in range(90)],
                np.repeat([1, 2, 3], 30), {'exito': exito})
    q = next(x for x in a.analizar_exito(n)['pares'] if (x['a'], x['b']) == ('A', 'B'))
    assert q['p_equiv'] < 0.05 <= q['p_equiv_holm']
    assert q['equiv_sin_correccion'] and q['veredicto'] == 'no concluyente'


MODELOS_DQN = os.path.join(RAIZ, 'resultados', 'dqn_v3', 'mapa_1', 'modelo_final.pt')


@pytest.mark.skipif(not os.path.exists(MODELOS_DQN), reason='sin modelos DQN v3 en disco')
def test_enmienda_2_tamano_del_modelo(protocolo, entorno):
    from tesis_sim.tamano_modelo import tamanos_modelo
    t = tamanos_modelo(protocolo, entorno, RAIZ)
    assert set(t) == {e.id for e in protocolo.estrategias}
    # DQN: 3 698 856 pesos float32 (test_dqn_estrategia) + encabezado de pickle.
    for b in t['dqn']['por_mapa'].values():
        assert 4 * 3_698_856 <= b <= 4 * 3_698_856 + 10_000
    assert t['random_walk']['por_mapa'] == {1: 0, 2: 0, 3: 0}
    # Los seguidores de ruta ya armaron su plan (no el plan vacio de reiniciar).
    assert min(t['lawnmower']['por_mapa'].values()) > 100
    # La cota del KLD supera largamente a su estado inicial.
    assert min(t['kld_clustering']['por_mapa'].values()) > 1_000_000


# --------------------------------------------------------------------------
# Revisión del ensayo en seco (06/11): lo que faltaba frente al plan
# --------------------------------------------------------------------------

def _nivel_chico(exito, **cols):
    exito = np.asarray(exito, dtype=float)
    n, k = exito.shape
    columnas = {'exito': exito, 't_loc': np.where(exito == 1, 100.0, np.nan),
                'ms_por_paso': np.ones((n, k)), 'memoria_pico_bytes': np.full((n, k), 2.0 ** 20)}
    columnas.update({c: np.asarray(v, dtype=float) for c, v in cols.items()})
    return a.Nivel(0, 1.0, [f'e{j}' for j in range(k)], [(1 + i % 3, i) for i in range(n)],
                   np.array([1 + i % 3 for i in range(n)]), columnas)


def test_metricas_secundarias_separan_por_resultado():
    exito = [[1, 0], [1, 0], [0, 1], [0, 1]]
    lon = [[10, 50], [20, 60], [100, 5], [200, 7]]
    eloc = [[1.0, np.nan], [2.0, np.nan], [np.nan, 30.0], [np.nan, 2.5]]
    prop = [[0, 1]] * 4
    nv = _nivel_chico(exito, longitud=lon, cobertura=np.full((4, 2), 0.1),
                      e_loc=eloc, estimacion_propia=prop)
    m = a.metricas_secundarias(nv, 3.0)
    assert m['e0']['longitud']['exitosas'] == {'n': 2, 'mediana': 15.0, 'min': 10.0, 'max': 20.0}
    assert m['e0']['longitud']['fallidas']['mediana'] == 150.0
    assert m['e1']['longitud']['exitosas']['mediana'] == 6.0
    assert m['e0']['e_loc']['estimacion_propia'] is False
    assert 'tasa_shat_en_delta' not in m['e0']['e_loc']
    # e1 estima: 2 exitosas, una con e_loc 2,5 <= 3 -> 1 de 4 corridas
    assert m['e1']['e_loc']['estimacion_propia'] is True
    assert m['e1']['e_loc']['tasa_shat_en_delta'] == 0.25
    assert m['e1']['e_loc']['exitosas']['max'] == 30.0


def test_por_mapa_trae_todas_las_metricas(niveles, protocolo):
    pm = a.por_mapa(niveles[0], 0.05, protocolo.t_max)
    assert sorted(pm['metricas']) == [1, 2, 3]
    exito = niveles[0].columna('exito')
    for m in (1, 2, 3):
        sel = niveles[0].mapas == m
        for k, e in enumerate(niveles[0].estrategias):
            d = pm['metricas'][m][e]
            assert d['exito'] == pytest.approx(exito[sel, k].mean())
            assert set(d) >= {'media_restringida', 'ms_mediana', 'mem_mb_mediana',
                              'longitud', 'cobertura', 'e_loc'}
            assert 0 <= d['media_restringida'] <= protocolo.t_max
    # el tiempo restringido por mapa promedia al del conjunto (30 por mapa)
    t = a.analizar_tiempo(niveles[0], protocolo.t_max)['por_estrategia']
    for e in niveles[0].estrategias:
        prom = np.mean([pm['metricas'][m][e]['media_restringida'] for m in (1, 2, 3)])
        assert prom == pytest.approx(t[e]['media_restringida'])


def test_ruido_vs_baselines(niveles):
    r = a.ruido_vs_baselines(niveles)
    assert [f['nivel'] for f in r['filas']] == [1, 2]
    f = r['filas'][1]
    assert sorted(f['baselines_x1']) == ['lawnmower', 'random_walk', 'trayectoria_predefinida']
    assert sorted(f['sensor']) == ['dqn', 'kld_clustering', 'polilla']
    assert f['sensor']['dqn'] == pytest.approx(niveles[2].columna('exito', ['dqn']).mean())
    assert f['baselines_x1']['lawnmower'] == pytest.approx(
        niveles[0].columna('exito', ['lawnmower']).mean())


TABLA_DMD = [{'m': 15, 'psi': 0.1, 'holm_inferior': None, 'holm_superior': 0.09},
             {'m': 15, 'psi': 0.2, 'holm_inferior': 0.17, 'holm_superior': 0.13},
             {'m': 15, 'psi': 0.4, 'holm_inferior': 0.25, 'holm_superior': 0.19},
             {'m': 3, 'psi': 0.2, 'holm_inferior': 0.15, 'holm_superior': 0.13},
             {'m': 3, 'psi': 0.6, 'holm_inferior': 0.26, 'holm_superior': 0.23}]


def test_dmd_redondea_psi_hacia_arriba_y_respeta_la_familia():
    pares = [{'b_disc': 5, 'c_disc': 4, 'n': 90},     # psi 0,10 exacto
             {'b_disc': 10, 'c_disc': 2, 'n': 90},    # 0,133 -> fila 0,2
             {'b_disc': 30, 'c_disc': 10, 'n': 90}]   # 0,444 -> fuera
    a.asignar_dmd(pares, TABLA_DMD, 15)
    assert pares[0]['dmd']['psi_tabla'] == 0.1 and pares[0]['dmd']['holm_inferior'] is None
    assert pares[1]['dmd']['psi_tabla'] == 0.2 and pares[1]['dmd']['holm_inferior'] == 0.17
    assert pares[2]['dmd'] is None and pares[2]['psi_obs'] == pytest.approx(40 / 90)
    otros = [{'b_disc': 10, 'c_disc': 2, 'n': 90}]
    a.asignar_dmd(otros, TABLA_DMD, 3)
    assert otros[0]['dmd']['holm_inferior'] == 0.15
    with pytest.raises(ValueError):
        a.asignar_dmd(otros, TABLA_DMD, 6)
    assert a._dmd(pares[0]) == 'no alcanza / 9'
    assert a._dmd(pares[1]) == '17 / 13'
    assert a._dmd(pares[2]).endswith('> tabla')


def test_downwash_simetrico_cambia_en_ambos_sentidos(protocolo, entorno):
    v = ds.Verdad(exito={('dqn', 0): 0.5, ('polilla', 0): 0.5, ('kld_clustering', 0): 0.5},
                  downwash_simetrico={'dqn': 0.3, 'polilla': 0.3, 'kld_clustering': 0.3})
    filas = ds.generar(protocolo, entorno, v, semilla=5)
    nv = a.armar_niveles(filas, protocolo, 'principal')
    gem = a.armar_niveles(filas, protocolo, 'downwash')
    tot_b = tot_c = 0
    for f in a.analizar_downwash(nv[0], gem[0])['filas']:
        assert f['b_disc'] > 0 and f['c_disc'] > 0
        tot_b += f['b_disc']
        tot_c += f['c_disc']
    assert abs(tot_b - tot_c) < 0.5 * (tot_b + tot_c)   # sin efecto neto


def test_sintetico_trae_e_loc_coherente(formal, protocolo):
    for f in formal:
        if not f['exito']:
            assert np.isnan(f['e_loc'])
        elif f['estimacion_propia']:
            assert f['estrategia'] == 'kld_clustering'
        else:
            assert f['e_loc'] == f['d_min'] <= protocolo.delta


@pytest.fixture(scope='module')
def informe_completo(formal, sin_corte, protocolo):
    r = a.analisis_completo(formal, protocolo, sin_corte, n_boot=200, dmd_tabla=TABLA_DMD + [
        {'m': 15, 'psi': 0.6, 'holm_inferior': 0.30, 'holm_superior': 0.23},
        {'m': 3, 'psi': 0.1, 'holm_inferior': 0.10, 'holm_superior': 0.09},
        {'m': 3, 'psi': 0.4, 'holm_inferior': 0.21, 'holm_superior': 0.19}])
    return r, a.informe_markdown(r, {'fuente': 'sintetica'})


def test_informe_tiene_todas_las_secciones_del_plan(informe_completo):
    r, texto = informe_completo
    for titulo in ('## Éxito — nivel 0', '## Éxito — nivel 2',
                   '## Algoritmos con sensor en ruido alto frente a las baselines',
                   '## Tiempo — nivel 0', '## Robustez', '## Downwash',
                   '## Longitud, cobertura y error de localización', '## Costo y memoria',
                   '## Por mapa', '## Anexo: pruebas de costo y memoria', '## Sensibilidad a δ',
                   'no distinguibles con este diseño', 'Regla §7c', 'DMD α/m / α'):
        assert titulo in texto, titulo
    assert all('dmd' in q for ex in r['exito'].values() for q in ex['pares'])
    assert all('dmd' in f for f in r['downwash']['filas'])


def test_informe_downwash_con_columnas_de_la_enmienda_3(informe_completo):
    _, texto = informe_completo
    linea = next(l for l in texto.splitlines() if l.startswith('| Estrategia | Con %'))
    for col in ('| p |', 'p Holm', 'IC 90 %', 'IC 90 % en ±15 sin Holm'):
        assert col in linea


def test_informe_sensibilidad_sin_veredictos_ni_letras(informe_completo):
    """Enmienda 5: por delta solo tasas e IC; nada de veredictos ni letras."""
    _, texto = informe_completo
    seccion = texto.split('## Sensibilidad a δ')[1].split('**Regla §7c:**')[0]
    seccion = seccion.split('Solo tasas e intervalos')[1].split('\n', 1)[1]   # solo las tablas
    for prohibido in ('distintos', 'equivalentes', 'no concluyente', 'letras', "{'"):
        assert prohibido not in seccion, prohibido
    assert '| 2 m | 3 m | 4 m | 5 m |' in seccion


def test_regla_7c_sin_cambios_dice_que_no_depende(informe_completo):
    r, _ = informe_completo
    r2 = dict(r)
    r2['sensibilidad_delta'] = dict(r['sensibilidad_delta'], cambios_respecto_de_3m=[])
    texto = a.informe_markdown(r2, {'fuente': 'sintetica'})
    assert 'no dependen del δ elegido dentro de 2-5 m' in texto



def test_informe_filas_del_downwash_completas(informe_completo):
    r, _ = informe_completo
    r2 = dict(r)
    filas = [dict(f) for f in r['downwash']['filas']]
    filas[0]['equiv_sin_correccion'] = True
    r2['downwash'] = {'filas': filas}
    texto = a.informe_markdown(r2, {'fuente': 'sintetica'})
    lineas = texto.split('## Downwash')[1].splitlines()
    enc = next(l for l in lineas if l.startswith('| Estrategia | Con %'))
    cols = [c.strip() for c in enc.strip('|').split('|')]
    i = cols.index('IC 90 % en ±15 sin Holm')
    for f in filas:
        fila = next(l for l in lineas if l.startswith(f'| {f["estrategia"]} |'))
        celdas = [c.strip() for c in fila.strip('|').split('|')]
        assert len(celdas) == len(cols)
        assert celdas[i] == ('sí' if f['equiv_sin_correccion'] else '')


# --- Presentación del informe ---

def test_informe_explica_las_marcas_de_la_tabla_de_pares(informe_completo):
    """Cada tabla de pares de éxito va seguida de la leyenda de sus tres marcas."""
    r, texto = informe_completo
    n_tablas = texto.count('| Exacto discrepa')
    assert n_tablas == len(r['exito'])
    assert texto.count(a.LEYENDA_MARCAS_PARES) == n_tablas
    for marca in ('**Limítrofe**', '**IC 90 % en ±15 sin Holm**', '**Exacto discrepa**'):
        assert marca in a.LEYENDA_MARCAS_PARES


def test_informe_aclara_incremento_vacio_solo_donde_falta_la_base(informe_completo):
    r, texto = informe_completo
    seccion = texto.split('## Costo y memoria')[1].split('\n## ')[0]
    bloques = seccion.split('Nivel ')[1:]
    for k, bloque in zip(r['costo_memoria'], bloques):
        falta = any(d['mem_incremento_mb'] is None for d in r['costo_memoria'][k].values())
        assert (a.NOTA_INCREMENTO_SIN_BASE in bloque) == falta, k
    assert any(a.NOTA_INCREMENTO_SIN_BASE in b for b in bloques)
    assert not all(a.NOTA_INCREMENTO_SIN_BASE in b for b in bloques)


def test_regla_7c_lista_ordenada_por_delta_y_nivel(informe_completo):
    r, _ = informe_completo
    r2 = dict(r)
    cambios = [{'delta': 5.0, 'nivel': 0, 'par': ('x', 'y')},
               {'delta': 2.0, 'nivel': 1, 'par': ('x', 'y')},
               {'delta': 4.0, 'nivel': 0, 'par': ('x', 'y')},
               {'delta': 2.0, 'nivel': 0, 'par': ('x', 'y')},
               {'delta': 5.0, 'nivel': 0, 'letras_3m': {}, 'letras_delta': {}},
               {'delta': 2.0, 'nivel': 2, 'letras_3m': {}, 'letras_delta': {}}]
    r2['sensibilidad_delta'] = dict(r['sensibilidad_delta'], cambios_respecto_de_3m=cambios)
    texto = a.informe_markdown(r2, {'fuente': 'sintetica'})
    lineas = [l for l in texto.split('**Regla §7c:**')[1].splitlines() if l.startswith('- δ')]
    assert [l.split(':')[0] for l in lineas] == [
        '- δ = 2 m, ×1,0', '- δ = 2 m, ×2,5', '- δ = 4 m, ×1,0', '- δ = 5 m, ×1,0',
        '- δ = 2 m, ×5,0', '- δ = 5 m, ×1,0']
