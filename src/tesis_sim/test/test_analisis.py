"""Tests del nucleo estadistico de E7 (tesis_sim/analisis.py).

El analisis se corre UNA sola vez sobre los datos reales (plan, decision 12f),
asi que un error aqui produciria conclusiones falsas sin que nada se caiga.
Tres tipos de verificacion (decision 12):
  * respuestas conocidas calculadas a mano (o con un metodo independiente);
  * identidades que DEBEN cumplirse, comprobadas en TODAS las tablas posibles
    con n = 90 (el tamano real de cada comparacion);
  * propiedades estructurales (pareo y estratos del bootstrap).
Todos los datos son inventados: ninguno sale de E6.
"""

import math

import numpy as np
import pytest
from scipy.optimize import minimize_scalar
from scipy.stats import chi2, norm, wilcoxon

from tesis_sim.analisis import (Grupo, bootstrap_estratificado, caidas, cochran_q,
                                discordantes, exito_acumulado, holm, ic_percentil,
                                letras_grupos, mcnemar_exacto, p_bootstrap,
                                requiere_ampliar, tango_ic, tango_p, tango_tost,
                                tango_z, tiempo_restringido, veredicto,
                                wilcoxon_pratt, _q_restringido)

N = 90  # instancias por comparacion pareada en la formal (3 mapas x 30)


def todas_las_tablas(n=N):
    for b in range(n + 1):
        for c in range(n + 1 - b):
            yield b, c


# --------------------------------------------------------------------------
# Tablas y McNemar exacto
# --------------------------------------------------------------------------

def test_discordantes_cuenta_solo_los_pares_que_difieren():
    a = [1, 1, 0, 0, 1, 0]
    b = [1, 0, 1, 0, 0, 0]
    assert discordantes(a, b) == (2, 1, 6)


def test_discordantes_exige_vectores_pareados():
    with pytest.raises(ValueError):
        discordantes([1, 0], [1, 0, 1])


def test_mcnemar_exacto_valores_calculados_a_mano():
    """16 contra 8 -> 0,15; 8 contra 0 -> 0,0078 (= 2/2^8)."""
    assert mcnemar_exacto(16, 8) == pytest.approx(0.1516, abs=1e-4)
    assert mcnemar_exacto(8, 0) == pytest.approx(2 / 2 ** 8)
    assert mcnemar_exacto(0, 0) == 1.0


# --------------------------------------------------------------------------
# Tango
# --------------------------------------------------------------------------

def test_tango_en_cero_es_mcnemar_asintotico_en_todas_las_tablas():
    """Identidad de la decision 2 (y 12b): Z_Tango(0) = (b - c)/sqrt(b + c)."""
    for b, c in todas_las_tablas():
        if b + c == 0:
            assert tango_z(b, c, N, 0.0) == 0.0
            continue
        assert tango_z(b, c, N, 0.0) == pytest.approx((b - c) / math.sqrt(b + c),
                                                      rel=1e-12, abs=1e-12)


def _q_numerico(b, c, n, d):
    """MLE restringido de p_21 por optimizacion numerica directa de la
    verosimilitud multinomial (independiente de la forma cerrada)."""
    resto = n - b - c
    lo = max(0.0, -d) + 1e-12
    hi = (1.0 - d) / 2.0 - 1e-12

    def menos_logver(q):
        p12, p21, p_conc = q + d, q, 1.0 - 2.0 * q - d
        total = 0.0
        for cuenta, p in ((b, p12), (c, p21), (resto, p_conc)):
            if cuenta:
                total += cuenta * math.log(p)
        return -total
    return minimize_scalar(menos_logver, bounds=(lo, hi), method='bounded',
                           options={'xatol': 1e-12}).x


@pytest.mark.parametrize('b,c', [(16, 8), (8, 0), (14, 5), (10, 8), (3, 20), (45, 44)])
@pytest.mark.parametrize('d', [-0.3, -0.15, -0.02, 0.05, 0.15, 0.4])
def test_forma_cerrada_de_tango_coincide_con_la_maxima_verosimilitud_numerica(b, c, d):
    if not (max(0.0, -d) < (1.0 - d) / 2.0):
        pytest.skip('d fuera del espacio de parametros')
    assert _q_restringido(b, c, N, d) == pytest.approx(_q_numerico(b, c, N, d), abs=1e-6)


@pytest.mark.parametrize('b,c', [(16, 8), (0, 0), (8, 0), (0, 30), (40, 40)])
def test_tango_z_es_decreciente_en_d(b, c):
    ds = np.linspace(-0.95, 0.95, 381)
    zs = np.array([tango_z(b, c, N, d) for d in ds])
    assert np.all(np.diff(zs) < 0)


def test_tango_ejemplos_publicados():
    """Decision 12a: valores impresos en los articulos (PDF en docs/referencias).

    Tango (1998) sec. 6.1, tabla V (b=0, c=1, n=44): Z(-0,1) = 1,709,
    p unilateral = 0,044, limite inferior del IC 90 % = -0,096.
    Tango (1998) sec. 6.2, tabla VII (b=9, c=3, n=32): Z(0) = 1,73, p = 0,08,
    IC 95 % = (-0,027; 0,390).
    Fagerland, Lydersen y Laake (2014) tablas II, IV y V (n12=1, n21=7, N=21):
    McNemar asintotico p = 0,0339; exacto condicional p = 0,0703;
    IC 95 % de Tango = (-0,517; -0,026).
    """
    z = tango_z(0, 1, 44, -0.10)
    assert z == pytest.approx(1.709, abs=5e-4)
    assert norm.sf(z) == pytest.approx(0.044, abs=5e-4)
    assert tango_ic(0, 1, 44, 0.90)[0] == pytest.approx(-0.096, abs=5e-4)

    assert tango_z(9, 3, 32, 0.0) == pytest.approx(1.73, abs=5e-3)
    assert tango_p(9, 3, 32) == pytest.approx(0.08, abs=5e-3)
    assert tango_ic(9, 3, 32, 0.95) == pytest.approx((-0.027, 0.390), abs=5e-4)

    assert tango_p(1, 7, 21) == pytest.approx(0.0339, abs=5e-5)
    assert mcnemar_exacto(1, 7) == pytest.approx(0.0703, abs=5e-5)
    assert tango_ic(1, 7, 21, 0.95) == pytest.approx((-0.517, -0.026), abs=5e-4)


def test_tango_valores_calculados_a_mano():
    """Ejemplos calculados a mano."""
    casos = {
        (16, 8): (0.1025, (-1.9, 19.8), (-0.1, 18.0), 0.1316),
        (8, 0): (0.0047, (4.4, 16.6), (5.1, 15.1), 0.0522),
        (10, 8): (0.6374, (-7.5, 12.0), (-5.8, 10.3), 0.0064),
        (14, 5): (0.0389, (0.6, 20.0), (2.2, 18.3), 0.1533),
    }
    for (b, c), (p, ic95, ic90, p_eq) in casos.items():
        assert tango_p(b, c, N) == pytest.approx(p, abs=1e-4)
        assert [round(100 * x, 1) for x in tango_ic(b, c, N, 0.95)] == list(ic95)
        assert [round(100 * x, 1) for x in tango_ic(b, c, N, 0.90)] == list(ic90)
        assert tango_tost(b, c, N, 0.15) == pytest.approx(p_eq, abs=1e-4)


def test_sin_discordantes_p_es_1_y_el_intervalo_rodea_al_cero():
    """Decision 11d."""
    assert tango_p(0, 0, N) == 1.0
    lo, hi = tango_ic(0, 0, N)
    assert lo < 0 < hi


def test_identidad_p_e_intervalo_en_todas_las_tablas():
    """Decision 2 / 12b: p < 0,05  <=>  el IC 95 % excluye el 0. Es la razon
    para usar Tango: prueba e intervalo NO pueden contradecirse."""
    malas = []
    for b, c in todas_las_tablas():
        p = tango_p(b, c, N)
        lo, hi = tango_ic(b, c, N, 0.95)
        if (p < 0.05) != (lo > 0 or hi < 0):
            malas.append((b, c, p, lo, hi))
    assert malas == []


def test_identidad_equivalencia_e_intervalo_90_en_todas_las_tablas():
    """Decision 9b / 12b: TOST p < 0,05  <=>  IC 90 % dentro de (-15, +15)."""
    malas = []
    for b, c in todas_las_tablas():
        p_eq = tango_tost(b, c, N, 0.15)
        lo, hi = tango_ic(b, c, N, 0.90)
        if (p_eq < 0.05) != (-0.15 < lo and hi < 0.15):
            malas.append((b, c, p_eq, lo, hi))
    assert malas == []


def test_tango_es_antisimetrico_al_intercambiar_a_y_b():
    for b, c in [(16, 8), (14, 5), (3, 0)]:
        lo, hi = tango_ic(b, c, N)
        lo2, hi2 = tango_ic(c, b, N)
        assert (lo2, hi2) == pytest.approx((-hi, -lo), abs=1e-9)
        assert tango_p(b, c, N) == pytest.approx(tango_p(c, b, N))


# --------------------------------------------------------------------------
# Cochran Q
# --------------------------------------------------------------------------

def test_cochran_q_ejemplo_resuelto_a_mano():
    """k = 3; columnas 5, 3, 2; filas 2, 1, 3, 0, 2, 2 (suma 10, cuadrados 22):
    Q = 2 (3*38 - 100) / (30 - 22) = 3,5; gl = 2; p = exp(-1,75)."""
    x = np.array([[1, 1, 0], [1, 0, 0], [1, 1, 1], [0, 0, 0], [1, 0, 1], [1, 1, 0]])
    r = cochran_q(x)
    assert r.q == pytest.approx(3.5)
    assert r.gl == 2
    assert r.p == pytest.approx(math.exp(-1.75))
    assert r.n_concordantes == 2


def test_cochran_q_con_dos_algoritmos_es_mcnemar():
    """Identidad 12b: con k = 2, Q = (b - c)^2 / (b + c) = Z_Tango(0)^2."""
    for b in range(0, 25):
        for c in range(0, 25):
            for conc in (0, 7):
                filas = [[1, 0]] * b + [[0, 1]] * c + [[1, 1]] * conc + [[0, 0]] * conc
                if not filas:
                    continue
                r = cochran_q(np.array(filas))
                if b + c == 0:
                    assert r.p == 1.0
                else:
                    assert r.q == pytest.approx((b - c) ** 2 / (b + c))
                    assert r.q == pytest.approx(tango_z(b, c, len(filas), 0.0) ** 2)


def test_cochran_q_ignora_las_filas_concordantes():
    rng = np.random.default_rng(1)
    x = rng.integers(0, 2, size=(40, 4))
    base = cochran_q(x)
    extra = np.vstack([x, np.ones((10, 4), int), np.zeros((5, 4), int)])
    r = cochran_q(extra)
    assert r.q == pytest.approx(base.q)
    assert r.n_concordantes == base.n_concordantes + 15


def test_cochran_q_todo_concordante_da_p_1():
    assert cochran_q(np.array([[1, 1, 1], [0, 0, 0]])).p == 1.0


# --------------------------------------------------------------------------
# Wilcoxon-Pratt
# --------------------------------------------------------------------------

def test_wilcoxon_pratt_ejemplo_resuelto_a_mano():
    """d = [3, -1, 0, 2, 0, 5]. |d| con los dos ceros empatados en los rangos
    1-2 (1,5 c/u); luego 1 -> 3, 2 -> 4, 3 -> 5, 5 -> 6. No nulas: +5 -3 +4 +6.
    W+ = 15, E = 18/2 = 9, Var = (25+9+16+36)/4 = 21,5."""
    y = np.zeros(6)
    x = np.array([3, -1, 0, 2, 0, 5], float)
    r = wilcoxon_pratt(x, y)
    z = 6 / math.sqrt(21.5)
    assert r.z == pytest.approx(z)
    assert r.r == pytest.approx(z / math.sqrt(6))
    assert r.n_ceros == 2 and r.n_pares == 6


def test_wilcoxon_pratt_signo_y_simetria():
    rng = np.random.default_rng(2)
    x = rng.integers(0, 5, 50).astype(float)
    y = rng.integers(0, 5, 50).astype(float)
    a, b = wilcoxon_pratt(x, y), wilcoxon_pratt(y, x)
    assert a.z == pytest.approx(-b.z)
    assert a.p == pytest.approx(b.p)
    assert wilcoxon_pratt(x + 10, x).z > 0


def test_wilcoxon_todo_empatado_da_p_1():
    r = wilcoxon_pratt([300.0] * 5, [300.0] * 5)
    assert r.p == 1.0 and r.z == 0.0 and r.n_ceros == 5


@pytest.mark.parametrize('semilla', range(20))
def test_wilcoxon_pratt_coincide_con_scipy(semilla):
    """Decision 11b: implementacion propia contra scipy 1.8 (Pratt, sin
    correccion de continuidad, aproximacion normal), con muchos empates y
    ceros como los de 300 contra 300."""
    rng = np.random.default_rng(semilla)
    n = 90
    x = np.where(rng.random(n) < 0.5, 300.0, rng.integers(20, 300, n).astype(float))
    y = np.where(rng.random(n) < 0.5, 300.0, rng.integers(20, 300, n).astype(float))
    propio = wilcoxon_pratt(x, y)
    ref = wilcoxon(x, y, zero_method='pratt', correction=False, mode='approx')
    assert propio.p == pytest.approx(ref.pvalue, rel=1e-9)


# --------------------------------------------------------------------------
# Holm
# --------------------------------------------------------------------------

def test_holm_ejemplo_calculado_a_mano_rechaza_los_tres():
    """0,010 / 0,020 / 0,040 -> ajustados 0,030 / 0,040 / 0,040."""
    adj = holm([0.040, 0.010, 0.020])
    assert adj == pytest.approx([0.040, 0.030, 0.040])
    assert np.all(adj < 0.05)


def test_holm_se_detiene_en_el_primero_que_falla():
    adj = holm([0.012, 0.030, 0.20])
    assert adj == pytest.approx([0.036, 0.060, 0.20])


def test_holm_respeta_el_orden_y_no_supera_1():
    rng = np.random.default_rng(3)
    p = rng.random(15)
    adj = holm(p)
    assert np.all(adj >= p) and np.all(adj <= 1)
    orden = np.argsort(p)
    assert np.all(np.diff(adj[orden]) >= 0)


def test_holm_con_una_sola_prueba_no_cambia_nada():
    assert holm([0.03]) == pytest.approx([0.03])


# --------------------------------------------------------------------------
# Letras de grupos
# --------------------------------------------------------------------------

def test_letras_ejemplo_calculado_a_mano():
    """No distinguibles A-B, A-C, B-C, C-D, D-E."""
    nombres = list('ABCDEF')
    no_dist = {('A', 'B'), ('A', 'C'), ('B', 'C'), ('C', 'D'), ('D', 'E')}
    distintos = [(a, b) for i, a in enumerate(nombres) for b in nombres[i + 1:]
                 if (a, b) not in no_dist]
    assert letras_grupos(nombres, distintos) == {
        'A': 'a', 'B': 'a', 'C': 'ab', 'D': 'bc', 'E': 'c', 'F': 'd'}


def test_letras_casos_extremos():
    assert letras_grupos(['x', 'y', 'z'], []) == {'x': 'a', 'y': 'a', 'z': 'a'}
    todos = [('x', 'y'), ('x', 'z'), ('y', 'z')]
    assert letras_grupos(['x', 'y', 'z'], todos) == {'x': 'a', 'y': 'b', 'z': 'c'}


def test_letras_sin_letra_comun_si_y_solo_si_distintos():
    rng = np.random.default_rng(4)
    nombres = list('ABCDEF')
    for _ in range(200):
        distintos = [(a, b) for i, a in enumerate(nombres) for b in nombres[i + 1:]
                     if rng.random() < 0.5]
        letras = letras_grupos(nombres, distintos)
        for i, a in enumerate(nombres):
            for b in nombres[i + 1:]:
                comun = bool(set(letras[a]) & set(letras[b]))
                assert comun == ((a, b) not in distintos)


# --------------------------------------------------------------------------
# Bootstrap estratificado
# --------------------------------------------------------------------------

def _grupo(n_por_mapa=30, algoritmos=3, semilla=0):
    rng = np.random.default_rng(semilla)
    datos = rng.integers(0, 2, size=(3 * n_por_mapa, algoritmos))
    estratos = np.repeat([1, 2, 3], n_por_mapa)
    # Columna extra con el id de la instancia, para rastrear las filas.
    ids = np.arange(3 * n_por_mapa)[:, None]
    return Grupo(np.hstack([datos, ids]), estratos)


def test_bootstrap_conserva_estratos_y_filas_completas():
    g = _grupo()
    vistos = []

    def estadistico(muestra):
        m = muestra[0]
        ids = m[:, -1]
        vistos.append(ids)
        # Cada fila remuestreada es una fila original completa (pareo).
        assert np.array_equal(m, g.datos[ids])
        return np.array([0.0])
    bootstrap_estratificado([g], estadistico, 50, semilla=7)
    for ids in vistos:
        mapas = g.estratos[ids]
        assert [np.sum(mapas == k) for k in (1, 2, 3)] == [30, 30, 30]


def test_bootstrap_remuestrea_cada_nivel_por_separado():
    g1, g2 = _grupo(semilla=1), _grupo(semilla=2)
    pares = []

    def estadistico(muestra):
        pares.append((muestra[0][:, -1].copy(), muestra[1][:, -1].copy()))
        return np.array([0.0])
    bootstrap_estratificado([g1, g2], estadistico, 30, semilla=8)
    assert any(not np.array_equal(a, b) for a, b in pares)


def test_bootstrap_es_reproducible_con_semilla():
    g = _grupo()
    f = lambda m: m[0][:, :3].mean(axis=0)  # noqa: E731
    a = bootstrap_estratificado([g], f, 100, semilla=20261106)
    b = bootstrap_estratificado([g], f, 100, semilla=20261106)
    c = bootstrap_estratificado([g], f, 100, semilla=1)
    assert np.array_equal(a, b) and not np.array_equal(a, c)
    assert a.shape == (100, 3)


def test_identidad_p_bootstrap_e_intervalo_percentil():
    """p < 0,05  <=>  el IC 95 % excluye el 0, tambien con muchos empates en 0."""
    rng = np.random.default_rng(5)
    for _ in range(3000):
        B = int(rng.choice([1000, 10000]))
        centro = rng.normal(0, 0.05)
        boot = np.round(rng.normal(centro, 0.02, B), int(rng.integers(1, 4)))
        lo, hi = ic_percentil(boot, 0.95)
        assert (p_bootstrap(boot) < 0.05) == (lo > 0 or hi < 0)


def test_ic_percentil_con_10000_usa_los_estadisticos_250_y_9751():
    boot = np.arange(1, 10001, dtype=float)
    assert ic_percentil(boot) == (250.0, 9751.0)


def test_requiere_ampliar():
    assert requiere_ampliar(0.050) and requiere_ampliar(0.045) and requiere_ampliar(0.055)
    assert not requiere_ampliar(0.0449) and not requiere_ampliar(0.06)


# --------------------------------------------------------------------------
# Caidas por ruido
# --------------------------------------------------------------------------

def test_caidas_ejemplo_calculado_a_mano():
    """X 50 % -> 30 % (20 pts, 40 %); Y 20 % -> 10 % (10, 50 %)."""
    n = 10
    nominal = np.column_stack([np.arange(n) < 5, np.arange(n) < 2])
    ruido = np.column_stack([np.arange(n) < 3, np.arange(n) < 1])
    r = caidas(nominal, ruido)
    assert r['absoluta'] == pytest.approx([0.20, 0.10])
    assert r['relativa'] == pytest.approx([0.40, 0.50])
    assert r['dif_absoluta'] == pytest.approx([0.10])
    assert r['dif_relativa'] == pytest.approx([-0.10])


def test_caida_relativa_con_base_cero_es_nan():
    r = caidas(np.zeros((5, 2)), np.zeros((5, 2)))
    assert np.all(np.isnan(r['relativa']))
    assert r['absoluta'] == pytest.approx([0.0, 0.0])


# --------------------------------------------------------------------------
# Tiempo
# --------------------------------------------------------------------------

EJEMPLO_A = ([40, None, 80, None, 60, None, 200, 50, None, 90])
EJEMPLO_B = ([120, None, None, 150, 90, None, 100, None, None, 250])


def _a_vectores(lista):
    exito = np.array([t is not None for t in lista])
    t = np.array([np.nan if t is None else t for t in lista], float)
    return exito, t


def test_tiempo_restringido_ejemplo_calculado_a_mano():
    """Medias del tiempo restringido 172 s y 221 s."""
    ea, ta = _a_vectores(EJEMPLO_A)
    eb, tb = _a_vectores(EJEMPLO_B)
    assert tiempo_restringido(ea, ta, 300).mean() == pytest.approx(172)
    assert tiempo_restringido(eb, tb, 300).mean() == pytest.approx(221)


def test_exito_acumulado_ejemplo_calculado_a_mano():
    ea, ta = _a_vectores(EJEMPLO_A)
    eb, tb = _a_vectores(EJEMPLO_B)
    assert exito_acumulado(ea, ta, [100, 200, 300]) == pytest.approx([0.5, 0.6, 0.6])
    assert exito_acumulado(eb, tb, [100, 200, 300]) == pytest.approx([0.2, 0.4, 0.5])


def test_area_sobre_la_curva_es_la_media_restringida():
    """La media del tiempo restringido es el area sobre la
    curva de exito acumulado entre 0 y t_max."""
    ea, ta = _a_vectores(EJEMPLO_A)
    grilla = np.arange(0, 300, 1.0)
    area_sobre = np.sum(1.0 - exito_acumulado(ea, ta, grilla))  # paso de 1 s
    assert area_sobre == pytest.approx(tiempo_restringido(ea, ta, 300).mean())


def test_tiempo_restringido_rechaza_datos_inconsistentes():
    with pytest.raises(ValueError):
        tiempo_restringido([True], [np.nan], 300)
    with pytest.raises(ValueError):
        tiempo_restringido([True], [301.0], 300)


# --------------------------------------------------------------------------
# Veredictos
# --------------------------------------------------------------------------

def test_los_cuatro_veredictos():
    assert veredicto(0.01, 0.30) == 'distintos'
    assert veredicto(0.40, 0.01) == 'equivalentes'
    assert veredicto(0.01, 0.01) == 'distintos dentro del margen'
    assert veredicto(0.10, 0.13) == 'no concluyente'
