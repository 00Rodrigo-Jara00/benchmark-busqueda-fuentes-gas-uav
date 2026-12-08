"""Tests de la polilla (Letheren et al., 2016) y de la ficha del sensor.

Dos niveles:

* **Maquina de estados**, sobre una grilla vacia con lecturas FABRICADAS: el
  giro de la Fig. 10, el buffer de la Fig. 3, el casting con tramos crecientes,
  el regreso, las vueltas con radio doble y el volver a casa.
* **Corridas completas** con ``UAVEnv`` y ``PilotoIdeal``: reproducibilidad
  (requisito de la metrica de memoria) y coherencia de metricas.
"""

import math

import numpy as np
import pytest

from tesis_sim.config import cargar_entorno_comun, cargar_escenario, cargar_protocolo
from tesis_sim.entorno import Accion, Observacion, UAVEnv
from tesis_sim.episodio import correr_episodio, crear_estrategia, reproducir
from tesis_sim.estrategia import FichaSensor, VistaMapa
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.config import EstrategiaCfg
from tesis_sim.polilla import (CASA, CASTING, RASTREO, REGRESO, SURGE, VUELTAS,
                               Polilla, PolillaSurge)
from tesis_sim.semillas import ClaveCorrida
from tesis_sim.viento import VientoInstantaneo

#: Viento hacia +x (Este): contra-el-viento es el OESTE y el eje cruzado N-S.
VIENTO_ESTE = VientoInstantaneo(u=2.0, direccion=0.0)
FICHA = FichaSensor(sigma=1.0, sesgo_fondo=0.399, desv_fondo=0.584, f_s=10.0)
ALTA = 100.0   # muy por encima del umbral
NADA = 0.0


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


@pytest.fixture
def vacio(comun):
    ocupada = np.zeros(comun.dominio.n_celdas, dtype=bool)
    ocupada.setflags(write=False)
    return VistaMapa(dominio=comun.dominio, ocupada=ocupada, sensor=FICHA)


class Grilla:
    """Mueve el UAV celda a celda segun las acciones, sin fisica."""

    def __init__(self, polilla, mapa, inicio=(15, 15)):
        self.p = polilla
        self.mapa = mapa
        self.celda = inicio
        self.t = 0.0
        self.p.reiniciar(mapa, np.random.default_rng(0))

    def paso(self, z, viento=VIENTO_ESTE):
        self.t += 2.0
        obs = Observacion(posicion=(0.0, 0.0, 10.0), celda=self.celda, lectura=z,
                          viento=viento, t=self.t,
                          muestras=tuple((self.t, z) for _ in range(20)))
        accion = self.p.decidir(obs)
        di, dj = accion.desplazamiento
        destino = (self.celda[0] + di, self.celda[1] + dj)
        assert self.mapa.celda_libre(destino), 'intento entrar a una celda bloqueada'
        self.celda = destino
        return accion


# ---------------------------------------------------------------------------
# Ficha del sensor y umbral
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', ['mapa_1.yaml', 'mapa_3.yaml'])
def test_el_fondo_del_sensor_coincide_con_su_forma_cerrada(nombre, comun, protocolo):
    """Sesgo y desviacion de fondo (C = 0), contra Monte Carlo."""
    env = UAVEnv(cargar_escenario(nombre, comun), comun, protocolo,
                 PilotoIdeal(1.0, 1.0))
    env.reset(ClaveCorrida(estrategia='polilla', mapa_id=int(nombre[5]), nivel_ruido_idx=0, repeticion=0, fase='piloto'))
    ficha = FichaSensor.de_sensor(env.sensor)
    ruido = np.random.default_rng(1).normal(0.0, ficha.sigma, 400_000)
    fondo = np.maximum(ruido, 0.0)
    assert fondo.mean() == pytest.approx(ficha.sesgo_fondo, rel=0.01)
    assert fondo.std() == pytest.approx(ficha.desv_fondo, rel=0.01)


def test_el_umbral_del_promedio_casi_no_da_falsas_detecciones():
    """Con k = 3, el promedio de 20 lecturas de fondo lo supera ~0,4 % de las
    veces: el triple del 0,13 % de una normal, por la asimetria del
    truncamiento en 0."""
    rng = np.random.default_rng(2)
    promedios = np.maximum(rng.normal(0.0, 1.0, (200_000, 20)), 0.0).mean(axis=1)
    falsas = (promedios > FICHA.umbral_promedio(20, 3.0)).mean()
    assert 0.002 < falsas < 0.006
    # Y el umbral baja con n: promediar es lo que permite ver señales debiles.
    assert FICHA.umbral_promedio(20) < FICHA.umbral_promedio(1)


def test_sin_ficha_la_polilla_no_arranca(comun):
    ocupada = np.zeros(comun.dominio.n_celdas, dtype=bool)
    with pytest.raises(ValueError, match='ficha'):
        Polilla().reiniciar(VistaMapa(comun.dominio, ocupada), np.random.default_rng(0))


def test_la_corrida_solo_da_la_ficha_a_quien_usa_el_sensor(comun, protocolo):
    vistos = {}

    class Espia(Polilla):
        def reiniciar(self, mapa, rng):
            vistos[self.id] = mapa.sensor
            super().reiniciar(mapa, rng)

    from tesis_sim.baselines import RandomWalk

    class EspiaRW(RandomWalk):
        def reiniciar(self, mapa, rng):
            vistos[self.id] = mapa.sensor
            super().reiniciar(mapa, rng)

    for estrategia in (Espia(), EspiaRW()):
        env = UAVEnv(cargar_escenario('mapa_1.yaml', comun), comun, protocolo,
                     PilotoIdeal(comun.uav.velocidad_max_horizontal,
                                 comun.uav.velocidad_max_vertical))
        correr_episodio(env, estrategia,
                        ClaveCorrida(estrategia=estrategia.id, mapa_id=1, nivel_ruido_idx=0,
                                     repeticion=0, fase='piloto'))
    assert isinstance(vistos['polilla'], FichaSensor)
    assert vistos['random_walk'] is None


# ---------------------------------------------------------------------------
# Parametros
# ---------------------------------------------------------------------------

def test_los_parametros_salen_del_yaml(protocolo):
    cfg = protocolo.estrategia('polilla')
    polilla = crear_estrategia(cfg)
    assert isinstance(polilla, Polilla)
    assert polilla.usa_sensor is True
    assert polilla.buffer == cfg.params['buffer_no_detecciones'] == 5
    assert math.degrees(polilla.giro_max) == pytest.approx(cfg.params['giro_grados'])
    assert polilla.n_vueltas == cfg.params['vueltas'] == 3


@pytest.mark.parametrize('malo', [
    {'buffer_no_detecciones': 0}, {'giro_grados': 90.0}, {'k_umbral': 0.0},
    {'casting_tramos': 1.5}, {'radio_inicial_celdas': 0}])
def test_parametros_invalidos_se_rechazan(malo):
    with pytest.raises(ValueError):
        Polilla(**malo)


# ---------------------------------------------------------------------------
# Seguimiento (Fig. 10) y buffer (Fig. 3)
# ---------------------------------------------------------------------------

def test_antes_de_detectar_vuela_contra_el_viento(vacio):
    g = Grilla(Polilla(), vacio)
    assert g.paso(NADA) == Accion.OESTE
    assert g.p.giro == 0.0 and g.p.modo == RASTREO


def test_el_signo_del_giro_se_conserva_subiendo_y_se_invierte_bajando(vacio):
    """Fig. 10 del articulo. (El .md de referencia tiene esta rama al reves:
    errata registrada en docs/referencias/README.md.)"""
    g = Grilla(Polilla(), vacio)
    g.paso(ALTA)                          # giro 0 >= 0, en la pluma -> +45
    assert g.p.giro == pytest.approx(math.radians(45))
    g.paso(ALTA + 1)                      # sube: se conserva
    assert g.p.giro == pytest.approx(math.radians(45))
    g.paso(ALTA)                          # baja: se invierte
    assert g.p.giro == pytest.approx(math.radians(-45))
    g.paso(ALTA - 1)                      # vuelve a bajar: se invierte otra vez
    assert g.p.giro == pytest.approx(math.radians(45))
    g.paso(ALTA - 1)                      # igual (D >= P): se conserva
    assert g.p.giro == pytest.approx(math.radians(45))


def test_un_rumbo_de_45_grados_es_una_diagonal(vacio):
    """Con 8 acciones el +45 del articulo es exactamente una
    accion: contra el viento (Oeste) girado +45 = 225 grados = SUROESTE."""
    g = Grilla(Polilla(), vacio)
    acciones = [g.paso(ALTA + k) for k in range(8)]   # siempre subiendo: +45
    assert acciones == [Accion.SUROESTE] * 8


def test_un_rumbo_intermedio_alterna_las_dos_acciones_que_lo_rodean(vacio):
    """Un rumbo entre dos acciones (202,5 grados: entre O y SO) se sigue en
    promedio alternandolas. Fija el criterio de ERROR LATERAL: con el de
    "mayor producto punto" las diagonales, por ser mas largas, ganarian
    siempre (aqui saldria SO en todos los pasos)."""
    p = Polilla()
    p.reiniciar(vacio, np.random.default_rng(0))
    angulo = math.radians(202.5)
    acciones = [p._hacia((15, 15), angulo, ('prueba',)) for _ in range(16)]
    assert set(acciones) == {Accion.OESTE, Accion.SUROESTE}
    assert 6 <= acciones.count(Accion.OESTE) <= 10


def test_el_buffer_tolera_huecos_antes_de_buscar(vacio):
    g = Grilla(Polilla(), vacio)
    g.paso(ALTA)
    for k in range(1, 5):
        g.paso(NADA)
        assert g.p.modo == RASTREO and g.p.no_detecciones == k
    g.paso(NADA)                          # quinta no-deteccion
    assert g.p.modo == CASTING


def test_una_deteccion_en_el_hueco_reinicia_el_buffer(vacio):
    g = Grilla(Polilla(), vacio)
    g.paso(ALTA)
    for _ in range(4):
        g.paso(NADA)
    g.paso(ALTA)
    assert g.p.no_detecciones == 0 and g.p.modo == RASTREO


# ---------------------------------------------------------------------------
# Recuperacion: casting -> regreso -> vueltas -> casa
# ---------------------------------------------------------------------------

def test_el_casting_es_cruzado_al_viento_con_tramos_crecientes(vacio):
    g = Grilla(Polilla(), vacio)
    g.paso(ALTA)                          # deteccion en (15, 15)
    for _ in range(4):
        g.paso(NADA)
    origen = g.celda
    acciones = [g.paso(NADA) for _ in range(21)]   # 1+2+...+6 pasos
    assert g.p.modo == CASTING
    # Viento hacia el Este: el casting es N-S puro, sin avanzar en x.
    assert set(acciones) <= {Accion.NORTE, Accion.SUR}
    tramos, actual = [], [acciones[0]]
    for a in acciones[1:]:
        if a == actual[-1]:
            actual.append(a)
        else:
            tramos.append(len(actual))
            actual = [a]
    tramos.append(len(actual))
    assert tramos == [1, 2, 3, 4, 5, 6]
    # Amplitud final: +-3 celdas alrededor del punto donde empezo.
    assert g.celda[0] == origen[0] and abs(g.celda[1] - origen[1]) == 3


def test_la_escalera_completa_termina_en_casa(vacio):
    p = Polilla()
    g = Grilla(p, vacio, inicio=(20, 15))
    g.paso(NADA)
    g.paso(ALTA)                          # deteccion en (19, 15)
    ultima = p.ultima_deteccion
    assert ultima == (19, 15)
    modos, celdas = [], []
    for _ in range(300):
        g.paso(NADA)
        modos.append(p.modo)
        celdas.append(g.celda)
    orden = [m for k, m in enumerate(modos) if k == 0 or m != modos[k - 1]]
    assert orden == [RASTREO, CASTING, REGRESO, VUELTAS, CASA]
    # Las vueltas rodean la ultima deteccion con radios 1, 2 y 4.
    radios = {max(abs(c[0] - ultima[0]), abs(c[1] - ultima[1]))
              for m, c in zip(modos, celdas) if m == VUELTAS}
    assert {1, 2, 4} <= radios and max(radios) == 4
    # Y en casa oscila entre la celda de partida y una vecina.
    finales = set(celdas[-20:])
    assert (20, 15) in finales and len(finales) == 2


def test_una_deteccion_durante_la_recuperacion_vuelve_al_seguimiento(vacio):
    p = Polilla()
    g = Grilla(p, vacio)
    g.paso(ALTA)
    for _ in range(30):                   # buffer + casting completo
        g.paso(NADA)
    assert p.modo in (REGRESO, VUELTAS)
    g.paso(ALTA)
    assert p.modo == RASTREO and p.no_detecciones == 0


def test_en_casa_ya_no_reacciona_al_gas(vacio):
    """Volver a casa es el fracaso controlado del articulo: no se reanuda."""
    p = Polilla()
    g = Grilla(p, vacio)
    for _ in range(300):
        g.paso(NADA)
    assert p.modo == CASA
    g.paso(ALTA)
    assert p.modo == CASA


def test_nunca_entra_a_celdas_bloqueadas(comun):
    """Grilla con una pared al oeste: el rumbo contra el viento la choca."""
    ocupada = np.zeros(comun.dominio.n_celdas, dtype=bool)
    ocupada[12, 5:25] = True
    ocupada.setflags(write=False)
    mapa = VistaMapa(comun.dominio, ocupada, sensor=FICHA)
    g = Grilla(Polilla(), mapa)
    rng = np.random.default_rng(3)
    for _ in range(300):                  # Grilla.paso ya lo verifica
        g.paso(float(rng.choice([NADA, ALTA + rng.random()])))


# ---------------------------------------------------------------------------
# Corridas completas
# ---------------------------------------------------------------------------

def construir(nombre, comun, protocolo):
    return UAVEnv(cargar_escenario(nombre, comun), comun, protocolo,
                  PilotoIdeal(comun.uav.velocidad_max_horizontal,
                              comun.uav.velocidad_max_vertical))


@pytest.mark.parametrize('mapa', [1, 2, 3])
def test_la_polilla_se_reproduce_y_sus_metricas_son_coherentes(mapa, comun, protocolo):
    cfg = protocolo.estrategia('polilla')
    env = construir(f'mapa_{mapa}.yaml', comun, protocolo)
    clave = ClaveCorrida(estrategia='polilla', mapa_id=mapa, nivel_ruido_idx=0,
                         repeticion=0, fase='piloto')
    polilla = crear_estrategia(cfg)
    ep = correr_episodio(env, polilla, clave)
    assert ep.exito != ep.truncado
    assert not ep.estimacion_propia
    assert sum(polilla.pasos_por_modo.values()) == ep.pasos
    reproducir(crear_estrategia(cfg), ep.clave, ep.observaciones, ep.acciones,
               VistaMapa.de_entorno(env), protocolo.semilla_maestra)
    # Memoria de tamaño constante: el modelo es de unos cientos de bytes.
    assert polilla.tamano_modelo() < 2048


def test_el_rumbo_resiste_un_viento_que_fluctua(vacio):
    """Mapas 2 y 3: la direccion del viento cambia en cada paso. El acumulador
    del rumbo se reinicia solo cuando cambia el rumbo DECIDIDO, asi que el
    desplazamiento neto sigue al rumbo medio (225 grados) aunque cada paso
    vea un viento distinto."""
    rng = np.random.default_rng(4)
    g = Grilla(Polilla(), vacio, inicio=(25, 25))
    for k in range(20):
        viento = VientoInstantaneo(u=2.0, direccion=float(rng.normal(0.0, 0.3)))
        g.paso(ALTA + k, viento)
    di, dj = g.celda[0] - 25, g.celda[1] - 25
    rumbo = math.degrees(math.atan2(dj, di)) % 360.0
    assert abs(rumbo - 225.0) < 12.0, rumbo
    assert math.hypot(di, dj) > 22.0              # avanza, no zigzaguea en el lugar



# ---------------------------------------------------------------------------
# Variante B: surge contra el viento al perder la pluma
# ---------------------------------------------------------------------------

def test_la_variante_b_avanza_contra_el_viento_antes_del_casting(vacio):
    p = PolillaSurge(surge_celdas=6)
    g = Grilla(p, vacio)
    g.paso(ALTA)
    for _ in range(4):
        g.paso(NADA)
    acciones = [g.paso(NADA) for _ in range(6)]
    assert acciones == [Accion.OESTE] * 6 and p.modo == SURGE
    g.paso(NADA)
    assert p.modo == CASTING


def test_la_variante_b_retoma_el_seguimiento_si_detecta_en_el_surge(vacio):
    p = PolillaSurge(surge_celdas=6)
    g = Grilla(p, vacio)
    g.paso(ALTA)
    for _ in range(7):
        g.paso(NADA)
    assert p.modo == SURGE
    g.paso(ALTA)
    assert p.modo == RASTREO


def test_la_version_fiel_no_hace_surge(vacio):
    """Sin la variante, al agotar el buffer se pasa DIRECTO al casting."""
    p = Polilla()
    g = Grilla(p, vacio)
    g.paso(ALTA)
    for _ in range(5):
        g.paso(NADA)
    assert p.modo == CASTING and SURGE not in p.pasos_por_modo


def test_la_variante_b_se_reproduce(comun, protocolo):
    cfg = EstrategiaCfg(id='polilla_surge', nombre='Polilla + surge', usa_sensor=True,
                        parametros=tuple(sorted(
                            {**protocolo.estrategia('polilla').params,
                             'surge_celdas': 6}.items())))
    env = construir('mapa_1.yaml', comun, protocolo)
    clave = ClaveCorrida(estrategia='polilla_surge', mapa_id=1, nivel_ruido_idx=0,
                         repeticion=0, fase='piloto')
    ep = correr_episodio(env, crear_estrategia(cfg), clave)
    reproducir(crear_estrategia(cfg), ep.clave, ep.observaciones, ep.acciones,
               VistaMapa.de_entorno(env), protocolo.semilla_maestra)
