"""Tests de la red, el buffer compacto y el entrenador del DQN.

Fijan la Tabla 1 de Byun y Nam (2022), las cuatro decisiones propias de la
cabecera de :mod:`tesis_sim.dqn_red` (bootstrap en el corte, lote, buffer
compacto bit a bit, Adam eps) y la reproducibilidad del entrenamiento,
incluida la reanudacion desde un punto de control. Ademas,
la version 2: potencial, Double DQN y copia de la red
objetivo por pasos. Todo en CPU.
"""
import numpy as np
import pytest
import torch

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.dqn_entorno import N_ACCIONES, EntornoDQN, PasoDQN
from tesis_sim.dqn_red import (
    VARIANTE_BYUN_NAM,
    VARIANTE_V2,
    BufferCompacto,
    Entrenador,
    HiperparametrosDQN,
    RedQ,
    armar_estados,
    epsilon_del_episodio,
    objetivo_td,
    potencial,
    termino_potencial,
    valor_siguiente,
)


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


@pytest.fixture(scope='module')
def hp(protocolo):
    return HiperparametrosDQN.desde_protocolo(protocolo)


def _hp_chico(protocolo, **cambios):
    """Para entrenar unos pocos episodios en CPU."""
    base = dict(capacidad_buffer=5000, objetivo_cada_episodios=2,
                epsilon_episodios=4)
    base.update(cambios)
    return HiperparametrosDQN.desde_protocolo(protocolo, **base)


def _entorno(comun, protocolo, mapa=1, recompensa='v3'):
    return EntornoDQN(mapa, comun=comun, protocolo=protocolo,
                      recompensa=recompensa)


def _pesos(red):
    return torch.cat([p.detach().flatten() for p in red.parameters()])


# ---------------------------------------------------------------------------
# Tabla 1 y decisiones propias, desde el YAML
# ---------------------------------------------------------------------------

def test_los_hiperparametros_del_yaml_son_los_de_la_tabla_1(hp):
    assert (hp.canales_conv, hp.kernel, hp.unidades_ocultas) == (32, 3, 128)
    assert hp.capacidad_buffer == 1_000_000
    assert hp.episodios == 20_000
    assert hp.gamma == 0.99
    assert hp.lr == 1e-4
    assert hp.aprender_cada_pasos == 4


def test_el_yaml_trae_la_version_3_del_2026_10_07(hp):
    # v3: sin bonus de pluma y k = 2 (variante op3).
    assert hp.recompensa == 'v3'
    assert hp.k_potencial == 2.0
    assert hp.double_dqn is True
    # La copia cada 1000 pasos diverge: la del paper.
    assert (hp.objetivo_cada_pasos, hp.objetivo_cada_episodios) == (0, 100)
    assert (hp.epsilon_inicial, hp.epsilon_final) == (1.0, 0.05)
    assert hp.epsilon_episodios == 15_000


def test_la_variante_v2_vuelve_a_los_valores_de_la_s20(protocolo):
    hp = HiperparametrosDQN.desde_protocolo(protocolo, **VARIANTE_V2)
    assert (hp.recompensa, hp.k_potencial) == ('v2', 1.0)
    # Lo demas es el YAML: copia cada 100 episodios, Double DQN, epsilon 0,05.
    assert (hp.objetivo_cada_pasos, hp.objetivo_cada_episodios) == (0, 100)
    assert hp.double_dqn is True
    assert (hp.epsilon_final, hp.epsilon_episodios) == (0.05, 15_000)


def test_la_variante_byun_nam_vuelve_a_los_valores_de_la_s18(protocolo):
    hp = HiperparametrosDQN.desde_protocolo(protocolo, **VARIANTE_BYUN_NAM)
    assert hp.recompensa == 'byun_nam'
    assert hp.k_potencial == 0.0
    assert hp.double_dqn is False
    assert (hp.objetivo_cada_pasos, hp.objetivo_cada_episodios) == (0, 100)
    assert (hp.epsilon_final, hp.epsilon_episodios) == (0.01, 10_000)


@pytest.mark.parametrize('pasos,episodios', [(0, 0), (1000, 100)])
def test_la_copia_del_objetivo_es_por_pasos_o_por_episodios(protocolo, pasos,
                                                            episodios):
    with pytest.raises(ValueError):
        HiperparametrosDQN.desde_protocolo(
            protocolo, objetivo_cada_pasos=pasos,
            objetivo_cada_episodios=episodios)


def test_decisiones_propias_del_2026_10_03(hp):
    assert hp.tamano_lote == 32
    assert hp.bootstrap_en_corte is True
    assert hp.adam_eps == 1e-8


def test_el_yaml_no_admite_parametros_desconocidos(protocolo):
    with pytest.raises(KeyError):
        HiperparametrosDQN.desde_protocolo(protocolo, inventado=1)


def test_epsilon_lineal_hasta_el_episodio_15000_y_despues_constante(hp):
    assert epsilon_del_episodio(0, hp) == 1.0
    assert epsilon_del_episodio(7500, hp) == pytest.approx(0.525)
    assert epsilon_del_episodio(15_000, hp) == pytest.approx(0.05)
    assert epsilon_del_episodio(19_999, hp) == pytest.approx(0.05)


# ---------------------------------------------------------------------------
# Red
# ---------------------------------------------------------------------------

def test_la_red_tiene_la_forma_de_la_tabla_1(hp):
    red = RedQ.desde_hp((7, 30, 30), hp)
    convs = [m for m in red.modules() if isinstance(m, torch.nn.Conv2d)]
    densas = [m for m in red.modules() if isinstance(m, torch.nn.Linear)]
    assert [(c.in_channels, c.out_channels) for c in convs] == [(7, 32), (32, 32)]
    for c in convs:
        assert c.kernel_size == (3, 3)
        assert c.stride == (1, 1)
        assert c.padding == (1, 1)
    assert [(d.in_features, d.out_features) for d in densas] == [
        (32 * 30 * 30, 128), (128, N_ACCIONES)]
    assert sum(isinstance(m, torch.nn.ReLU) for m in red.modules()) == 3
    assert red(torch.zeros(5, 7, 30, 30)).shape == (5, N_ACCIONES)


# ---------------------------------------------------------------------------
# Objetivo TD y bootstrap en el corte
# ---------------------------------------------------------------------------

def test_objetivo_td_sin_futuro_solo_donde_fin():
    r = torch.tensor([-2.0, 10.0])
    qmax = torch.tensor([3.0, 3.0])
    fin = torch.tensor([False, True])
    y = objetivo_td(r, qmax, fin, 0.99)
    assert y.tolist() == pytest.approx([-2.0 + 0.99 * 3.0, 10.0])


class _Fija(torch.nn.Module):
    """'Red' que devuelve siempre los mismos valores Q."""

    def __init__(self, q):
        super().__init__()
        self.q = torch.tensor(q)

    def forward(self, x):
        return self.q.expand(x.shape[0], -1)


def test_double_dqn_elige_con_la_red_y_valora_con_la_objetivo():
    """Las redes discrepan: la en linea prefiere la accion 0, la objetivo la 1.
    El DQN clasico toma el max de la objetivo (5); Double DQN, el valor que
    la objetivo le da a la accion de la red en linea (1)."""
    red = _Fija([[9.0, 0.0, 0.0]])
    objetivo = _Fija([[1.0, 5.0, 2.0]])
    s2 = torch.zeros(4, 7, 30, 30)
    assert valor_siguiente(red, objetivo, s2, double=False).tolist() == [5.0] * 4
    assert valor_siguiente(red, objetivo, s2, double=True).tolist() == [1.0] * 4


def test_double_dqn_coincide_con_el_clasico_si_las_redes_concuerdan():
    q = _Fija([[1.0, 5.0, 2.0]])
    s2 = torch.zeros(2, 7, 30, 30)
    assert torch.equal(valor_siguiente(q, q, s2, double=True),
                       valor_siguiente(q, q, s2, double=False))


# ---------------------------------------------------------------------------
# Potencial (version 2, 1b)
# ---------------------------------------------------------------------------

def test_acercarse_a_la_fuente_suma_y_alejarse_resta():
    gamma = 0.99
    cerca = termino_potencial(potencial(5.0, 1.0), potencial(4.0, 1.0), gamma)
    lejos = termino_potencial(potencial(4.0, 1.0), potencial(5.0, 1.0), gamma)
    assert cerca == pytest.approx(0.99 * -4.0 + 5.0)       # +1,04
    assert lejos == pytest.approx(0.99 * -5.0 + 4.0)       # -0,95
    assert cerca > 0 > lejos


def test_quedarse_quieto_cuesta_un_poco_por_el_descuento():
    """F = (gamma - 1) * Phi = 0,01 * d > 0 en el mismo lugar: se compensa
    exactamente con el descuento, no es un premio por quedarse."""
    assert termino_potencial(-6.0, -6.0, 0.99) == pytest.approx(0.06)


class _EnvGuion:
    """Entorno falso con distancias y recompensas guionadas, para el potencial.

    ``distancias[0]`` es la del reset; ``distancias[t]``, la que queda tras el
    paso t. El ultimo paso llega (``final='llegada'``) o corta (``'corte'``).
    """

    mapa_id = 1
    nivel_ruido_idx = 0
    recompensa = 'v3'

    def __init__(self, distancias, final):
        from tesis_sim.dqn_entorno import ConstructorEstado
        self.constructor = ConstructorEstado(np.zeros((30, 30)), 1.0)
        self.forma_estado = (7, 30, 30)
        self.distancias = list(distancias)
        self.final = final
        self.base = []

    def _obs(self, t):
        from tesis_sim.entorno import Observacion
        return Observacion(posicion=(0.0, 0.0, 10.0), celda=(t % 30, 0),
                           lectura=0.0, viento=None, t=float(t), muestras=())

    def reset(self, episodio):
        self.t = 0
        self.distancia_celdas = self.distancias[0]
        self.constructor.reiniciar(self._obs(0))
        return self.constructor.tensor()

    def step(self, accion):
        self.t += 1
        self.distancia_celdas = self.distancias[self.t]
        self.constructor.agregar(self._obs(self.t))
        ultimo = self.t == len(self.distancias) - 1
        llego = ultimo and self.final == 'llegada'
        corto = ultimo and self.final == 'corte'
        r = 10.0 if llego else (-5.0 if corto else -1.0 - 0.5 * self.t)
        self.base.append(r)
        return PasoDQN(self.constructor.tensor(), r, llego, corto,
                       info={'caso': 'x', 'pasos': self.t, 't_sim': 1.0 * self.t})


@pytest.mark.parametrize('final', ['llegada', 'corte'])
def test_el_potencial_telescopa(protocolo, final):
    """Suma descontada de lo que entra al buffer menos la de la recompensa del
    entorno = gamma^T Phi(s_T) - Phi(s_0), con Phi(s_T) = 0 al llegar y el de
    la posicion final en el corte (bootstrap). No depende del camino."""
    d = [12.0, 11.0, 11.5, 9.0, 7.25, 8.0, 4.0]
    hp = _hp_chico(protocolo, k_potencial=1.0)
    env = _EnvGuion(d, final)
    ent = Entrenador(env, hp, protocolo.semilla_maestra)
    fila = ent.jugar_episodio()
    T = len(d) - 1
    g = hp.gamma ** np.arange(T)
    moldeada = ent.buffer.recompensa[:T].astype(np.float64)
    phi_T = 0.0 if final == 'llegada' else potencial(d[-1], 1.0)
    esperado = hp.gamma ** T * phi_T - potencial(d[0], 1.0)
    assert np.dot(g, moldeada - env.base) == pytest.approx(esperado, abs=1e-4)
    assert fila['retorno'] == pytest.approx(sum(env.base))
    assert fila['retorno_potencial'] == pytest.approx(
        float(np.sum(moldeada - env.base)), abs=1e-4)


def test_sin_potencial_el_buffer_guarda_la_recompensa_del_entorno(protocolo):
    hp = _hp_chico(protocolo, k_potencial=0.0)
    env = _EnvGuion([12.0, 11.0, 9.0, 4.0], 'corte')
    ent = Entrenador(env, hp, protocolo.semilla_maestra)
    fila = ent.jugar_episodio()
    assert ent.buffer.recompensa[:3].tolist() == env.base
    assert fila['retorno_potencial'] == 0.0


def test_el_entrenador_rechaza_un_entorno_con_otra_recompensa(comun, protocolo):
    hp = _hp_chico(protocolo)                     # pide 'v3'
    with pytest.raises(ValueError):
        Entrenador(_entorno(comun, protocolo, recompensa='byun_nam'), hp,
                   protocolo.semilla_maestra)


class _EnvFalso:
    """Lo minimo de EntornoDQN que usa el Entrenador, con el final a pedido."""

    mapa_id = 1
    nivel_ruido_idx = 0
    recompensa = 'v3'
    distancia_celdas = 5.0

    def __init__(self, terminado, truncado):
        from tesis_sim.dqn_entorno import ConstructorEstado
        self.constructor = ConstructorEstado(np.zeros((30, 30)), 1.0)
        self.forma_estado = (7, 30, 30)
        self._fin = (terminado, truncado)

    def _obs(self, celda):
        from tesis_sim.entorno import Observacion
        return Observacion(posicion=(0.0, 0.0, 10.0), celda=celda, lectura=0.0,
                           viento=None, t=0.0, muestras=())

    def reset(self, episodio):
        self.constructor.reiniciar(self._obs((5, 5)))
        return self.constructor.tensor()

    def step(self, accion):
        self.constructor.agregar(self._obs((5, 6)))
        return PasoDQN(self.constructor.tensor(), -5.0, *self._fin,
                       info={'caso': 'C', 'pasos': 1, 't_sim': 300.0})


@pytest.mark.parametrize('terminado,truncado,bootstrap,fin', [
    (False, True, True, False),    # corte por tiempo: bootstrap (decision 1)
    (False, True, False, True),    # la alternativa descartada
    (True, False, True, True),     # llegar es terminal siempre
])
def test_el_buffer_guarda_fin_solo_al_llegar(protocolo, terminado, truncado,
                                             bootstrap, fin):
    hp = _hp_chico(protocolo, bootstrap_en_corte=bootstrap)
    ent = Entrenador(_EnvFalso(terminado, truncado), hp,
                     protocolo.semilla_maestra)
    ent.jugar_episodio()
    assert len(ent.buffer) == 1
    assert bool(ent.buffer.fin[0]) is fin


# ---------------------------------------------------------------------------
# Buffer compacto
# ---------------------------------------------------------------------------

def test_el_buffer_rearma_los_estados_bit_a_bit(comun, protocolo):
    """Episodio real con acciones al azar en el Mapa 2 (con obstaculos): cada
    s y s' rearmado desde el buffer es identico al de ConstructorEstado."""
    env = _entorno(comun, protocolo, mapa=2)
    buf = BufferCompacto(1000)
    rng = np.random.default_rng(0)
    estado = env.reset(0)
    estados, siguientes = [], []
    for _ in range(60):
        cs, rs = env.constructor.celdas, env.constructor.rhos
        paso = env.step(int(rng.integers(0, N_ACCIONES)))
        buf.agregar(cs, rs, 0, paso.recompensa, env.constructor.celdas,
                    env.constructor.rhos, paso.terminado)
        estados.append(estado)
        siguientes.append(paso.estado)
        estado = paso.estado
        if paso.terminado or paso.truncado:
            break
    n = len(buf)
    mapa = torch.as_tensor(env.constructor.mapa)
    celdas = torch.as_tensor(buf.celdas[:n])
    rhos = torch.as_tensor(buf.rhos[:n])
    s = armar_estados(mapa, celdas[:, 0], rhos[:, 0]).numpy()
    s2 = armar_estados(mapa, celdas[:, 1], rhos[:, 1]).numpy()
    assert np.array_equal(s, np.stack(estados))
    assert np.array_equal(s2, np.stack(siguientes))
    # El primer estado tiene la historia repetida (adaptacion 8): las tres
    # posiciones en la misma celda, cada una en su canal.
    assert s[0, 1:4].sum() == 3


def test_el_lote_no_confunde_s_con_s_siguiente(comun, protocolo):
    """``Entrenador.lote`` arma s y s' en una sola llamada y los parte: cada
    mitad debe ser la de su transicion."""
    hp = _hp_chico(protocolo)
    ent = Entrenador(_entorno(comun, protocolo), hp, protocolo.semilla_maestra)
    ent.entrenar(1)
    idx = np.array([0, 5, 17, 3])
    s, a, r, s2, fin = ent.lote(idx)
    celdas = torch.as_tensor(ent.buffer.celdas[idx])
    rhos = torch.as_tensor(ent.buffer.rhos[idx])
    assert torch.equal(s, armar_estados(ent.mapa, celdas[:, 0], rhos[:, 0]))
    assert torch.equal(s2, armar_estados(ent.mapa, celdas[:, 1], rhos[:, 1]))
    assert not torch.equal(s, s2)
    assert a.tolist() == ent.buffer.accion[idx].tolist()


def test_un_millon_de_transiciones_cabe_en_menos_de_64_mb():
    buf = BufferCompacto(10)
    assert buf.bytes_por_transicion == 42
    assert buf.bytes_por_transicion * 1_000_000 < 64 * 2**20


def test_el_buffer_es_circular():
    buf = BufferCompacto(3)
    for k in range(5):
        buf.agregar([(k, 0)] * 3, [0.0] * 3, k, float(k), [(k, 1)] * 3,
                    [0.0] * 3, False)
    assert len(buf) == 3
    # Quedan las tres ultimas (2, 3, 4); la 3 y la 4 pisaron a la 0 y la 1.
    assert sorted(buf.accion.tolist()) == [2, 3, 4]


# ---------------------------------------------------------------------------
# Entrenador
# ---------------------------------------------------------------------------

def test_aprende_cada_4_pasos(comun, protocolo):
    hp = _hp_chico(protocolo)
    ent = Entrenador(_entorno(comun, protocolo), hp, protocolo.semilla_maestra)
    ent.entrenar(2)
    pasos = ent.pasos_totales
    # Cada 4 pasos, salvo los primeros, mientras el buffer no junta un lote.
    esperado = sum(1 for t in range(1, pasos + 1)
                   if t % 4 == 0 and t >= hp.tamano_lote)
    assert ent.aprendizajes == esperado > 0


def test_la_red_objetivo_se_copia_cada_n_pasos_del_entorno(comun, protocolo):
    hp = _hp_chico(protocolo, objetivo_cada_pasos=50, objetivo_cada_episodios=0)
    ent = Entrenador(_entorno(comun, protocolo), hp, protocolo.semilla_maestra)
    inicial = _pesos(ent.objetivo).clone()
    ent.entrenar(2)
    assert ent.pasos_totales > 100
    assert ent.copias_objetivo == ent.pasos_totales // 50
    assert not torch.equal(_pesos(ent.objetivo), inicial)


def test_la_red_objetivo_solo_cambia_cada_n_episodios(comun, protocolo):
    """La copia por episodios: la del paper, la de la v1 y la de la v2."""
    hp = _hp_chico(protocolo, objetivo_cada_episodios=2)
    ent = Entrenador(_entorno(comun, protocolo), hp, protocolo.semilla_maestra)
    inicial = _pesos(ent.objetivo).clone()
    ent.entrenar(1)
    assert torch.equal(_pesos(ent.objetivo), inicial)
    assert not torch.equal(_pesos(ent.red), inicial)
    ent.entrenar(2)
    assert torch.equal(_pesos(ent.objetivo), _pesos(ent.red))


def test_entrenar_es_reproducible(comun, protocolo):
    hp = _hp_chico(protocolo)
    a = Entrenador(_entorno(comun, protocolo), hp, protocolo.semilla_maestra)
    b = Entrenador(_entorno(comun, protocolo), hp, protocolo.semilla_maestra)
    filas_a, filas_b = [], []
    a.entrenar(3, filas_a.append)
    b.entrenar(3, filas_b.append)
    assert torch.equal(_pesos(a.red), _pesos(b.red))
    assert [f['retorno'] for f in filas_a] == [f['retorno'] for f in filas_b]


def test_reanudar_da_lo_mismo_que_no_detenerse(comun, protocolo, tmp_path):
    hp = _hp_chico(protocolo)
    seguido = Entrenador(_entorno(comun, protocolo), hp,
                         protocolo.semilla_maestra)
    seguido.entrenar(3)

    primera = Entrenador(_entorno(comun, protocolo), hp,
                         protocolo.semilla_maestra)
    primera.entrenar(1)
    ruta = str(tmp_path / 'control.pt')
    primera.guardar(ruta)
    reanudada = Entrenador(_entorno(comun, protocolo), hp,
                           protocolo.semilla_maestra)
    reanudada.cargar(ruta)
    reanudada.entrenar(3)

    assert reanudada.pasos_totales == seguido.pasos_totales
    assert torch.equal(_pesos(reanudada.red), _pesos(seguido.red))
    assert torch.equal(_pesos(reanudada.objetivo), _pesos(seguido.objetivo))


def test_un_punto_de_control_de_otro_mapa_se_rechaza(comun, protocolo, tmp_path):
    hp = _hp_chico(protocolo)
    ent = Entrenador(_entorno(comun, protocolo, 1), hp, protocolo.semilla_maestra)
    ruta = str(tmp_path / 'm1.pt')
    ent.guardar(ruta)
    otro = Entrenador(_entorno(comun, protocolo, 2), hp, protocolo.semilla_maestra)
    with pytest.raises(ValueError):
        otro.cargar(ruta)


def test_dqn_entorno_sigue_sin_importar_torch():
    """La estrategia de evaluacion reutiliza ConstructorEstado: no debe pagar
    por PyTorch en la metrica de memoria."""
    import subprocess
    import sys
    codigo = ('import sys, tesis_sim.dqn_entorno; '
              'sys.exit(1 if "torch" in sys.modules else 0)')
    assert subprocess.run([sys.executable, '-c', codigo]).returncode == 0
