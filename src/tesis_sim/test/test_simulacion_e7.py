"""Tests de simulacion_e7 (plan de E7, decision 12d)."""

import numpy as np
import pytest

from tesis_sim import analisis as st
from tesis_sim import simulacion_e7 as S


@pytest.fixture(scope='module')
def t30():
    return S.tablas_tango(30)


# ---------------------------------------------------------------- Parte A


def test_hay_una_fila_por_tabla_posible(t30):
    assert t30.b.size == 31 * 32 // 2
    assert np.all(t30.b + t30.c <= 30)


@pytest.mark.parametrize('p10,p01', [(0.1, 0.2), (0.3, 0.0), (0.0, 0.0), (0.5, 0.5), (0.05, 0.4)])
def test_las_probabilidades_suman_uno(t30, p10, p01):
    assert S.prob_tablas(t30, p10, p01).sum() == pytest.approx(1.0, abs=1e-12)


def test_probabilidad_de_una_tabla_a_mano(t30):
    # n = 30, b = 2, c = 1: 30!/(2! 1! 27!) 0,1^2 0,2^1 0,7^27
    from math import comb
    esperado = comb(30, 2) * comb(28, 1) * 0.1 ** 2 * 0.2 * 0.7 ** 27
    i = np.flatnonzero((t30.b == 2) & (t30.c == 1))[0]
    assert S.prob_tablas(t30, 0.1, 0.2)[i] == pytest.approx(esperado, rel=1e-12)


def test_resultados_por_tabla_son_los_de_analisis(t30):
    for i in (0, 17, 200, t30.b.size - 1):
        b, c = int(t30.b[i]), int(t30.c[i])
        assert (t30.lo95[i], t30.hi95[i]) == st.tango_ic(b, c, 30)
        assert t30.p[i] == st.tango_p(b, c, 30)
        assert t30.p_tost[i] == st.tango_tost(b, c, 30, 0.15)
        assert t30.p_exacto[i] == st.mcnemar_exacto(b, c)


def test_cobertura_exacta_igual_a_monte_carlo(t30):
    rng = np.random.default_rng(5)
    psi, delta = 0.4, 0.1
    p10, p01 = (psi + delta) / 2, (psi - delta) / 2
    exacta = S.cobertura_tango(t30, psi, delta)
    n_sim = 40_000
    m = rng.multinomial(30, [p10, p01, 1 - psi], size=n_sim)
    idx = {(int(b), int(c)): i for i, (b, c) in enumerate(zip(t30.b, t30.c))}
    fila = np.array([idx[(b, c)] for b, c in m[:, :2]])
    mc = np.mean((t30.lo95[fila] <= delta) & (delta <= t30.hi95[fila]))
    assert abs(mc - exacta) < 4 * np.sqrt(exacta * (1 - exacta) / n_sim)


def test_cobertura_simetrica_en_delta(t30):
    for psi, delta in ((0.3, 0.1), (0.5, 0.25), (0.2, 0.2)):
        assert S.cobertura_tango(t30, psi, delta) == pytest.approx(
            S.cobertura_tango(t30, psi, -delta), abs=1e-12)


def test_rechazo_con_delta_cero_es_la_probabilidad_de_p_chico(t30):
    pr = S.prob_tablas(t30, 0.15, 0.15)
    assert S.prob_rechazo(t30, 0.3, 0.0, 'tango') == pytest.approx(pr[t30.p < 0.05].sum())
    # el exacto es conservador: nunca rechaza mas que el nominal con delta = 0
    assert S.prob_rechazo(t30, 0.3, 0.0, 'exacto') <= 0.05


@pytest.mark.parametrize('cual,campo', [('tango', 'p'), ('exacto', 'p_exacto'), ('tost', 'p_tost')])
def test_cada_prueba_usa_su_propio_p(t30, cual, campo):
    pr = S.prob_tablas(t30, 0.25, 0.15)
    esperado = pr[getattr(t30, campo) < 0.05].sum()
    assert S.prob_rechazo(t30, 0.4, 0.1, cual) == pytest.approx(esperado, abs=1e-15)
    # y las tres dan cosas distintas en este escenario
    assert len({round(S.prob_rechazo(t30, 0.4, 0.1, k), 12) for k in ('tango', 'exacto', 'tost')}) == 3


def test_rechazo_crece_con_la_diferencia(t30):
    r = [S.prob_rechazo(t30, 0.5, d, 'tango') for d in (0.0, 0.1, 0.2, 0.3)]
    assert r == sorted(r) and r[-1] > 0.5


def test_delta_imposible_se_rechaza(t30):
    with pytest.raises(ValueError):
        S.cobertura_tango(t30, 0.1, 0.2)


def test_rejilla_respeta_lo_registrado(t30):
    filas = S.rejilla_tango(t30, psi_min=0.06, psi_max=0.12, paso_psi=0.02)
    psis = sorted({f['psi'] for f in filas})
    assert psis == [0.06, 0.08, 0.10, 0.12]
    en_006 = sorted(f['delta'] for f in filas if f['psi'] == 0.06)
    assert en_006[0] == -0.06 and en_006[-1] == 0.06 and len(en_006) == 13
    assert {f['confirmatoria'] for f in filas if f['psi'] < 0.10} == {False}
    assert {f['confirmatoria'] for f in filas if f['psi'] >= 0.10} == {True}


# ---------------------------------------------------------------- Parte B


def test_tasas_por_mapa_con_efecto_y_tope():
    p = S.tasas_por_mapa([0.05, 0.5])
    np.testing.assert_allclose(p[:, 1], [0.4, 0.5, 0.6])
    np.testing.assert_allclose(p[:, 0], [0.02, 0.05, 0.15])


def test_generar_nivel_marginales_y_pareo():
    rng = np.random.default_rng(1)
    p = np.array([[0.2, 0.5, 0.7]] * 3)
    d, estr = S.generar_nivel(rng, p, 0.0, n_por_mapa=20_000)
    np.testing.assert_allclose(d.mean(axis=0), [0.2, 0.5, 0.7], atol=0.01)
    assert list(np.unique(estr, return_counts=True)[1]) == [20_000] * 3
    corr0 = np.corrcoef(d[:, 0], d[:, 1])[0, 1]
    d8, _ = S.generar_nivel(rng, p, 0.8, n_por_mapa=20_000)
    corr8 = np.corrcoef(d8[:, 0], d8[:, 1])[0, 1]
    assert abs(corr0) < 0.02 and corr8 > 0.3
    np.testing.assert_allclose(d8.mean(axis=0), [0.2, 0.5, 0.7], atol=0.01)


def test_caidas_desde_tasas_igual_a_analisis_caidas():
    rng = np.random.default_rng(2)
    for _ in range(20):
        a = rng.integers(0, 2, (90, 3))
        b = rng.integers(0, 2, (90, 3))
        ref = st.caidas(a, b)
        esperado = np.concatenate([ref['absoluta'], ref['relativa'],
                                   ref['dif_absoluta'], ref['dif_relativa']])
        got = S.caidas_desde_tasas(a.mean(axis=0), b.mean(axis=0))[0]
        np.testing.assert_allclose(got, esperado)
    # p1 = 0 -> relativa NaN, igual que analisis.caidas
    a = np.zeros((90, 3))
    a[:5, 1:] = 1
    got = S.caidas_desde_tasas(a.mean(0), np.zeros(3))[0]
    assert np.isnan(got[3]) and not np.isnan(got[4])


def test_nombres_en_el_mismo_orden():
    n = S.nombres_caidas(['x', 'y', 'z'])
    assert n[:3] == ['absoluta x', 'absoluta y', 'absoluta z']
    assert n[9:] == ['dif_relativa x-y', 'dif_relativa x-z', 'dif_relativa y-z']


def test_remuestreo_vectorizado_igual_en_distribucion_al_original():
    rng = np.random.default_rng(3)
    p = S.tasas_por_mapa([0.4, 0.3, 0.2])
    grupos = [st.Grupo(*S.generar_nivel(rng, p, 0.5)) for _ in range(2)]

    def estad(m):
        return np.concatenate([m[0].mean(axis=0), m[1].mean(axis=0)])

    orig = st.bootstrap_estratificado(grupos, estad, 6000, 11)
    vec = np.hstack(S.tasas_bootstrap(grupos, 60_000, np.random.default_rng(12)))
    # media exacta (= observado) y desvio con tolerancia de MC
    obs = estad([g.datos for g in grupos])
    np.testing.assert_allclose(vec.mean(axis=0), obs, atol=0.002)
    np.testing.assert_allclose(orig.mean(axis=0), obs, atol=0.005)
    np.testing.assert_allclose(vec.std(axis=0), orig.std(axis=0), rtol=0.05)
    # desvio teorico del bootstrap estratificado: sqrt(sum_s n_s var_s) / n
    d = np.asarray(grupos[0].datos, float)
    e = np.asarray(grupos[0].estratos)
    teo = np.sqrt(sum(d[e == s].var(axis=0) * 30 for s in (1, 2, 3))) / 90
    np.testing.assert_allclose(vec.std(axis=0)[:3], teo, rtol=0.02)
    # el pareo se conserva: la correlacion entre columnas es la misma
    np.testing.assert_allclose(np.corrcoef(vec[:, :3].T), np.corrcoef(orig[:, :3].T), atol=0.05)


def test_cada_estrato_conserva_su_tamano():
    rng = np.random.default_rng(4)
    datos = np.zeros((90, 1), dtype=int)
    datos[:30] = 1                      # solo el mapa 1 acierta
    g = st.Grupo(datos, np.repeat([1, 2, 3], 30))
    t, = S.tasas_bootstrap([g], 500, rng)
    assert np.all(t == 30 / 90)        # remuestrear dentro del mapa no cambia nada


def test_verdad_de_los_escenarios():
    s1 = S.ESCENARIOS_ROBUSTEZ[0]
    np.testing.assert_allclose(s1.verdad(), 0.0)
    s2 = S.ESCENARIOS_ROBUSTEZ[1]
    v = s2.verdad()
    # C: con ruido 0,10 de media; el mapa malo topa en 0,02 -> media 0,32/3
    caida_c = 0.15 - 0.32 / 3
    np.testing.assert_allclose(v[:3], [0.20, 0.0, caida_c], atol=1e-12)
    np.testing.assert_allclose(v[3:6], [0.4, 0.0, caida_c / 0.15], atol=1e-12)
    np.testing.assert_allclose(v[6:9], [0.20, 0.20 - caida_c, -caida_c], atol=1e-12)
    # S4: el mapa malo de la tasa 0,10 topa en 0,02 -> la media ya no es 0,10
    s4 = S.ESCENARIOS_ROBUSTEZ[3]
    p1, _ = s4.tasas()
    assert p1[0, 1] == 0.02 and p1.mean(axis=0)[1] == pytest.approx(0.1067, abs=1e-4)


def test_escenarios_son_los_registrados():
    nombres = [e.nombre for e in S.ESCENARIOS_ROBUSTEZ]
    assert nombres == ['S1 nulo', 'S2 mixto', 'S3 mixto, pareo alto',
                       'S4 tasas bajas', 'S5 tasas altas']
    assert S.ESCENARIOS_ROBUSTEZ[2].rho == 0.8 and S.ESCENARIOS_ROBUSTEZ[3].rho == 0.3


def test_cobertura_bootstrap_determinista_y_razonable():
    esc = S.ESCENARIOS_ROBUSTEZ[1]
    a = S.cobertura_bootstrap(esc, 60, 1000, 7)
    b = S.cobertura_bootstrap(esc, 60, 1000, 7)
    np.testing.assert_array_equal(a['cobertura'], b['cobertura'])
    assert a['cobertura'].shape == (12,)
    assert np.all(a['cobertura'] > 0.8)


def test_cobertura_bootstrap_detecta_un_intervalo_malo(monkeypatch):
    """Con un IC al 50 % la cobertura debe caer muy por debajo del 95 %."""
    esc = S.ESCENARIOS_ROBUSTEZ[1]
    r = S.cobertura_bootstrap(esc, 200, 1000, 8, confianza=0.50)
    assert np.all(r['cobertura'] < 0.7)


# ---------------------------------------------------------------- Potencia


def test_p_bootstrap_columnas_igual_a_analisis():
    rng = np.random.default_rng(9)
    boot = rng.normal(0.1, 0.1, (1000, 4))
    boot[:3, 2] = 0.0
    boot[10:20, 3] = np.nan
    got = S.p_bootstrap_columnas(boot)
    for j in range(4):
        assert got[j] == st.p_bootstrap(boot[:, j])


def test_dmd():
    assert S.dmd([0, 0.1, 0.2, 0.3], [0.05, 0.5, 0.81, 0.95]) == 0.2
    assert S.dmd([0, 0.1], [0.05, 0.79]) is None
    assert S.dmd([0, 0.1], [0.05, 0.80]) == 0.1


def test_curva_tango_exacta_y_monotona(t30):
    deltas, pot = S.curva_tango(t30, 0.4, 0.05)
    assert deltas[0] == 0.0 and deltas[-1] == 0.4 and len(deltas) == 41
    assert pot[0] == pytest.approx(S.prob_rechazo(t30, 0.4, 0.0, 'tango'))
    assert all(b >= a - 1e-12 for a, b in zip(pot, pot[1:]))
    # con alfa mas chico (Holm/Bonferroni) la potencia baja
    _, pot15 = S.curva_tango(t30, 0.4, 0.05 / 15)
    assert all(q <= p + 1e-15 for p, q in zip(pot, pot15)) and pot15[20] < pot[20]
    d2, _ = S.curva_tango(t30, 0.1, 0.05)
    assert d2[-1] == 0.1


def test_potencia_robustez_nula_y_con_efecto():
    nula = S.potencia_robustez(0.35, 0.0, 0.5, 300, 2000, 1, [0.05])
    assert nula['verdad_a'] == 0.0 and nula['verdad_b'] == 0.0
    assert nula['potencia_a'][0] < 0.10 and nula['potencia_b'][0] < 0.10
    fuerte = S.potencia_robustez(0.5, 0.35, 0.5, 200, 2000, 1, [0.05, 0.05 / 6])
    assert fuerte['verdad_a'] == pytest.approx(0.35)
    assert fuerte['potencia_a'][0] > 0.95 and fuerte['potencia_b'][0] > 0.9
    assert fuerte['potencia_a'][1] <= fuerte['potencia_a'][0]


def test_potencia_robustez_respeta_la_caida_verdadera_con_tope():
    r = S.potencia_robustez(0.20, 0.20, 0.5, 5, 500, 1, [0.05])
    # mapas 0,10/0,20/0,30 -> 0,02/0,02/0,10: la caida verdadera es 0,153, no 0,20
    assert r['verdad_a'] == pytest.approx(0.20 - 0.14 / 3)
    # B no cae: la diferencia de caidas absolutas es la caida de A
    assert r['verdad_b'] == pytest.approx(r['verdad_a'])
    r2 = S.potencia_robustez(0.5, 0.2, 0.5, 2, 200, 1, [0.05])
    assert (r2['verdad_a'], r2['verdad_b']) == (pytest.approx(0.2), pytest.approx(0.2))


def test_potencia_robustez_con_mas_pareo_detecta_mejor_la_diferencia():
    bajo = S.potencia_robustez(0.5, 0.15, 0.2, 400, 1000, 3, [0.05])
    alto = S.potencia_robustez(0.5, 0.15, 0.8, 400, 1000, 3, [0.05])
    assert alto['potencia_b'][0] > bajo['potencia_b'][0]


def test_potencia_b_usa_la_diferencia_absoluta():
    """Reproduce el bucle a mano: (b) debe salir de la columna absoluta (4),
    no de la relativa (5), y en este caso ambas dan conteos distintos."""
    alfas = np.linspace(0.02, 0.6, 30)
    r = S.potencia_robustez(0.35, 0.10, 0.5, 40, 300, 21, alfas)
    esc = S.EscenarioRobustez('x', (0.35, 0.35), (0.10, 0.0), 0.5)
    p1m, pkm = esc.tasas()
    rng = np.random.default_rng(21)
    abs_, rel = np.zeros(30), np.zeros(30)
    for _ in range(40):
        d1, e1 = S.generar_nivel(rng, p1m, 0.5)
        dk, ek = S.generar_nivel(rng, pkm, 0.5)
        t1, tk = S.tasas_bootstrap([st.Grupo(d1, e1), st.Grupo(dk, ek)], 300, rng)
        boot = S.caidas_desde_tasas(t1, tk)
        p = S.p_bootstrap_columnas(boot)
        abs_ += p[4] < alfas
        rel += p[5] < alfas
    np.testing.assert_allclose(r['potencia_b'], abs_ / 40)
    assert not np.allclose(abs_, rel)
