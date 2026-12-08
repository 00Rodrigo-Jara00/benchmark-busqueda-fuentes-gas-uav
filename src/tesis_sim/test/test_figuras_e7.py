"""Figuras de E7: leen resultados.json sin recalcular."""
import json
import os
import subprocess
import sys

import pytest

from tesis_sim import figuras_e7 as fg

RAIZ = os.path.dirname(os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
ENSAYO = os.path.join(RAIZ, 'resultados', 'e7_ensayo_seco', 'resultados.json')


@pytest.fixture(scope='module')
def r():
    if not os.path.exists(ENSAYO):
        pytest.skip('sin ensayo en seco')
    with open(ENSAYO) as f:
        return json.load(f)


def test_curvas_dibujadas_son_las_de_resultados(r):
    fig = fg.figura_exito_acumulado(r)
    for ax, k in zip(fig.axes, r['tiempo']):
        t = r['tiempo'][k]
        escalones = [l for l in ax.get_lines() if l.get_linestyle() != 'None' and len(l.get_xdata()) > 10]
        assert len(escalones) == len(t['por_estrategia'])
        for l, e in zip(escalones, fg._orden(t['por_estrategia'])):
            assert list(l.get_ydata()) == [100 * v for v in t['por_estrategia'][e]['curva']]
            # el final de la curva es la tasa de éxito confirmatoria
            assert l.get_ydata()[-1] == pytest.approx(100 * r['exito'][k]['tasas'][e])


def test_bosque_conjunto_y_mapas_salen_de_resultados(r):
    for k in r['exito']:
        filas = fg.filas_bosque(r, k)
        assert len(filas) == len(r['exito'][k]['pares'])
        for f, q in zip(filas, r['exito'][k]['pares']):
            assert f['conjunto'] == (100 * q['dif'], 100 * q['ic95'][0], 100 * q['ic95'][1])
            assert sorted(f['mapas']) == [1, 2, 3]
        d0 = r['por_mapa'][k]['diferencias'][0]
        f0 = next(f for f in filas if (f['a'], f['b']) == (d0['a'], d0['b']))
        assert f0['mapas'][d0['mapa']] == (100 * d0['dif'], 100 * d0['ic95'][0], 100 * d0['ic95'][1])


def test_cada_estrategia_tiene_color_linea_y_marcador_distintos():
    for campo in ('color', 'marker'):
        assert len({v[campo] for v in fg.ESTILO.values()}) == len(fg.ESTILO)


def _script():
    import importlib.util
    spec = importlib.util.spec_from_file_location('figuras_e7_script',
                                                  os.path.join(RAIZ, 'scripts', 'figuras_e7.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    return m


def test_seguro_rechaza_rutas_dentro_de_la_corrida_real(tmp_path):
    """El test del seguro usa una carpeta "real" FALSA; aunque se
    quite el seguro, nunca puede escribir en la verdadera."""
    m = _script()
    falsa = tmp_path / 'e7_analisis_real'
    assert not m.salida_permitida(str(falsa), str(falsa))
    assert not m.salida_permitida(str(falsa / 'figs'), str(falsa))
    assert m.salida_permitida(str(tmp_path / 'e7_figuras'), str(falsa))
    assert m.salida_permitida(str(tmp_path / 'e7_analisis_real_otra'), str(falsa))


def test_script_usa_el_seguro_antes_de_escribir(tmp_path, monkeypatch):
    m = _script()
    falsa = tmp_path / 'e7_analisis_real'
    monkeypatch.setattr(m, 'REAL', str(falsa))
    monkeypatch.setattr(sys, 'argv', ['x', '--entrada', ENSAYO, '--salida', str(falsa / 'figs')])
    with pytest.raises(SystemExit, match='Se niega'):
        m.main()
    assert not (falsa / 'figs').exists()


# --------------------------------------------------------------------------
# Complemento por mapa de la Figura 1 (09/11, después de la corrida real)
# --------------------------------------------------------------------------

@pytest.fixture(scope='module')
def sintetico():
    """Niveles sintéticos + el ``r`` que el análisis sacaría de ellos (tiempo y por mapa)."""
    from tesis_sim import analisis_e7 as a
    from tesis_sim import datos_sinteticos as ds
    from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
    entorno = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', entorno)
    verdad = ds.Verdad(exito={('lawnmower', 0): 0.7, ('dqn', 0): 0.5, ('dqn', 1): 0.2,
                              ('dqn', 2): 0.2, ('kld_clustering', 0): 0.4},
                       efecto_downwash={}, rho=0.5)
    niveles = a.armar_niveles(ds.generar(protocolo, entorno, verdad, semilla=11),
                              protocolo, 'principal')
    r = {'tiempo': {k: a.analizar_tiempo(n, protocolo.t_max) for k, n in niveles.items()},
         'por_mapa': {k: a.por_mapa(n, t_max=protocolo.t_max) for k, n in niveles.items()},
         'exito': {k: {'multiplicador': n.multiplicador} for k, n in niveles.items()}}
    r = json.loads(json.dumps(a.a_json(r)))   # mismas claves de texto que resultados.json
    return niveles, protocolo, r


def test_por_mapa_calza_con_el_conjunto_y_las_tasas(sintetico):
    niveles, protocolo, r = sintetico
    c = fg.curvas_por_mapa(niveles, protocolo.t_max)
    assert fg.verificar_por_mapa(c, r) == []
    for k, ck in c.items():
        assert sorted(ck['mapas']) == [1, 2, 3]
        assert set(ck['n_por_mapa'].values()) == {len(niveles[int(k)].instancias) // 3}


def test_verificar_por_mapa_detecta_un_desfase(sintetico):
    niveles, protocolo, r = sintetico
    c = fg.curvas_por_mapa(niveles, protocolo.t_max)
    k = next(iter(c))
    e = next(iter(c[k]['mapas'][1]))
    c[k]['mapas'][1][e][150] += 1 / 30          # un escalón corrido en el mapa 1
    assert any('promedio de mapas' in p for p in fg.verificar_por_mapa(c, r))
    c = fg.curvas_por_mapa(niveles, protocolo.t_max)
    c[k]['mapas'][2][e][-1] += 1 / 30           # final que ya no es la tasa del mapa 2
    assert any('mapa 2' in p for p in fg.verificar_por_mapa(c, r))


def test_figura_por_mapa_dibuja_cada_curva_en_su_panel(sintetico):
    niveles, protocolo, r = sintetico
    c = fg.curvas_por_mapa(niveles, protocolo.t_max)
    fig = fg.figura_exito_acumulado_por_mapa(c, r)
    mapas, niveles_k = [1, 2, 3], list(c)
    for i, ax in enumerate(fig.axes[:9]):
        fila, col = divmod(i, 3)
        curvas = c[niveles_k[col]]['mapas'][mapas[fila]]
        escalones = [l for l in ax.get_lines() if l.get_linestyle() != 'None' and len(l.get_xdata()) > 10]
        assert len(escalones) == len(curvas)
        for l, e in zip(escalones, fg._orden(curvas)):
            assert list(l.get_ydata()) == [100 * v for v in curvas[e]]


def test_script_por_mapa_usa_el_seguro_antes_de_leer(tmp_path, monkeypatch):
    import importlib.util
    spec = importlib.util.spec_from_file_location(
        'figura_e7_por_mapa', os.path.join(RAIZ, 'scripts', 'figura_e7_por_mapa.py'))
    m = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(m)
    falsa = tmp_path / 'e7_analisis_real'
    monkeypatch.setattr(m, 'REAL', str(falsa))
    monkeypatch.setattr(sys, 'argv', ['x', '--tabla-formal', str(tmp_path / 'no_existe.csv'),
                                      '--salida', str(falsa / 'figs')])
    with pytest.raises(SystemExit, match='Se niega'):
        m.main()
    assert not (falsa / 'figs').exists()


def test_verificar_por_mapa_exige_el_mismo_n_por_mapa(sintetico):
    """Con n distinto por mapa el promedio simple ya no es el conjunto: se rechaza."""
    niveles, protocolo, r = sintetico
    c = fg.curvas_por_mapa(niveles, protocolo.t_max)
    k = next(iter(c))
    c[k]['n_por_mapa'][3] -= 1
    assert any('n distinto por mapa' in p for p in fg.verificar_por_mapa(c, r))
