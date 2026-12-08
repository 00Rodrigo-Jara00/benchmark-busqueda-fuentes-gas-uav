"""Verificacion cruzada contra statsmodels, CONGELADA (plan de E7, decision 12c).

``scripts/verificar_statsmodels.py`` calculo, en un entorno uv temporal con
statsmodels 0.14.4, los valores de referencia de McNemar (exacto y asintotico
sin correccion), Cochran Q y Holm sobre 4186 + 306 + 305 casos. Aqui se
comparan contra NUESTRO codigo sin depender de statsmodels: si alguien cambia
una formula de ``analisis.py``, estos tests lo detectan.

Convenciones del plan que difieren de statsmodels (decision 11d):
* McNemar asintotico sin discordantes: statsmodels da nan (0/0); el plan, p = 1.
* Cochran Q con todas las filas concordantes: statsmodels da nan; el plan,
  Q = 0 y p = 1. En el archivo esos casos tienen q = p = None.
"""

import gzip
import json
import os

import numpy as np
import pytest

from tesis_sim import analisis as A

RUTA = os.path.join(os.path.dirname(__file__), 'datos', 'statsmodels_referencia.json.gz')
RTOL, ATOL = 1e-9, 1e-12


@pytest.fixture(scope='module')
def ref():
    with gzip.open(RUTA, 'rt') as f:
        return json.load(f)


def test_el_archivo_cubre_todas_las_tablas_de_90_pares(ref):
    assert ref['entorno_referencia']['statsmodels'] == '0.14.4'
    pares = {(b, c) for b, c, n, _, _ in ref['mcnemar']}
    assert len(pares) == 4186 == sum(91 - b for b in range(91))
    assert len(ref['cochran']) == 306 and len(ref['holm']) == 305


def test_mcnemar_exacto_igual_a_statsmodels(ref):
    nuestro = np.array([A.mcnemar_exacto(b, c) for b, c, n, _, _ in ref['mcnemar']])
    suyo = np.array([e for *_, e, _ in ref['mcnemar']])
    np.testing.assert_allclose(nuestro, suyo, rtol=RTOL, atol=ATOL)


def test_tango_con_d_cero_igual_a_mcnemar_asintotico_de_statsmodels(ref):
    nuestro = np.array([A.tango_p(b, c, n) for b, c, n, _, _ in ref['mcnemar']])
    suyo = np.array([a for *_, a in ref['mcnemar']])
    np.testing.assert_allclose(nuestro, suyo, rtol=RTOL, atol=ATOL)
    # el borde sin discordantes es convencion del plan, no de statsmodels
    assert A.tango_p(0, 0, 90) == 1.0


def test_cochran_q_igual_a_statsmodels(ref):
    indefinidos = 0
    for caso in ref['cochran']:
        m = np.array([[int(ch) for ch in fila] for fila in caso['matriz']])
        r = A.cochran_q(m)
        assert r.gl == caso['gl'] == m.shape[1] - 1
        if caso['q'] is None:
            indefinidos += 1
            assert (r.q, r.p) == (0.0, 1.0)
            continue
        assert r.q == pytest.approx(caso['q'], rel=RTOL, abs=ATOL)
        assert r.p == pytest.approx(caso['p'], rel=RTOL, abs=ATOL)
    assert indefinidos == 2   # los bordes "todas concordantes" (k = 3 y k = 6)


def test_holm_igual_a_statsmodels(ref):
    for caso in ref['holm']:
        np.testing.assert_allclose(A.holm(caso['p']), caso['ajustados'],
                                   rtol=RTOL, atol=ATOL)
