"""Tests de ``UAVEnv``, el envoltorio que conecta el Modulo 1 con el Modulo 2.

Todo lo que se decide en ``UAVEnv`` condiciona por igual a las seis estrategias,
asi que una asimetria que se cuele aqui se convierte en un sesgo comun que
ninguna declara y que no aparece en los resultados. Estos tests protegen las
propiedades que impiden eso:

* las acciones son **simetricas en desplazamiento** (una celda), aunque cuesten
  tiempos distintos;
* la instancia del problema (fuente, viento, ruido) depende SOLO de la semilla
  de escenario, que es lo que hace valido el Wilcoxon pareado del Modulo 4;
* el UAV nunca sale de Omega ni entra en un obstaculo bloqueante;
* el muestreo del sensor va sobre una grilla fija de tiempo de simulacion, no
  por iteracion del lazo.

Corren SIN Gazebo, con el doble ``PilotoIdeal``. Eso es deliberado: la logica
del entorno tiene que ser verificable sin depender del simulador.
"""

import math

import numpy as np
import pytest

from tesis_sim.config import (
    cargar_entorno_comun,
    cargar_escenario,
    cargar_protocolo,
)
from tesis_sim.entorno import CARDINALES, Accion, UAVEnv
from tesis_sim.estrategia import VistaMapa
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.semillas import ClaveCorrida, derivar

MAPAS = ['mapa_1.yaml', 'mapa_2.yaml', 'mapa_3.yaml']


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


def construir(nombre_mapa, comun, protocolo, **kwargs):
    escenario = cargar_escenario(nombre_mapa, comun)
    piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                         comun.uav.velocidad_max_vertical,
                         **kwargs)
    return UAVEnv(escenario, comun, protocolo, piloto)


def clave(rep=0, mapa=1, estrategia='prueba'):
    return ClaveCorrida(estrategia=estrategia, mapa_id=mapa,
                        nivel_ruido_idx=0, repeticion=rep, fase='piloto')


# ---------------------------------------------------------------------------
# Acciones y grilla
# ---------------------------------------------------------------------------

def test_las_cuatro_acciones_mueven_una_celda_en_la_direccion_correcta():
    """+y es NORTE y +x es ESTE, en el marco de Gazebo."""
    assert Accion.NORTE.desplazamiento == (0, 1)
    assert Accion.SUR.desplazamiento == (0, -1)
    assert Accion.ESTE.desplazamiento == (1, 0)
    assert Accion.OESTE.desplazamiento == (-1, 0)


def test_las_acciones_son_simetricas_en_desplazamiento(comun, protocolo):
    """LA PROPIEDAD CENTRAL DEL DISEÑO.

    Un paso mueve una celda, cueste lo que cueste en tiempo. Si en cambio se
    definiera por duracion de comando, la anisotropia medida en Gazebo
    (hasta 2,95x entre a favor y en contra del viento) haria que las cuatro
    acciones desplazaran distinto, y un agente sobre grilla quedaria
    sistematicamente equivocado.

    Se corre CON viento y arrastre para que, de existir la asimetria, aparezca.
    """
    env = construir('mapa_1.yaml', comun, protocolo,
                    k_arrastre=0.3, viento=(2.0, 0.0))
    env.reset(clave())
    delta = comun.dominio.delta

    for accion in (Accion.ESTE, Accion.OESTE, Accion.NORTE, Accion.SUR):
        env.reset(clave())
        # Colocar el UAV en el centro del dominio, lejos de la frontera.
        nx, ny = comun.dominio.n_celdas
        cx, cy = comun.dominio.centro_celda(nx // 2, ny // 2)
        env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
        antes = comun.dominio.celda_de(env.piloto.pose()[:2])

        resultado = env.step(accion)
        assert not resultado.info['bloqueado']
        despues = resultado.observacion.celda
        di, dj = accion.desplazamiento
        assert despues == (antes[0] + di, antes[1] + dj), (
            f'{accion.name} no movio exactamente una celda: '
            f'{antes} -> {despues}')


def test_el_costo_en_tiempo_si_depende_de_la_direccion(comun, protocolo):
    """El complemento del test anterior: el desplazamiento es simetrico, el
    TIEMPO no. Es fisica real y las metricas deben recogerla, no ocultarla.
    """
    env = construir('mapa_1.yaml', comun, protocolo,
                    k_arrastre=0.5, viento=(4.0, 0.0), seguimiento=0.9)
    nx, ny = comun.dominio.n_celdas

    tiempos = {}
    for accion in (Accion.ESTE, Accion.OESTE):
        env.reset(clave())
        cx, cy = comun.dominio.centro_celda(nx // 2, ny // 2)
        env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
        t0 = env.piloto.tiempo()
        env.step(accion)
        tiempos[accion] = env.piloto.tiempo() - t0

    assert tiempos[Accion.ESTE] < tiempos[Accion.OESTE], (
        'con viento hacia +x, ir al ESTE (a favor) debe costar menos tiempo '
        'que ir al OESTE (en contra).')


# ---------------------------------------------------------------------------
# Diagonales
# ---------------------------------------------------------------------------

def test_las_cardinales_conservan_sus_valores():
    """Las diagonales se agregaron AL FINAL: los valores 0-3 no cambian, asi
    que las corridas ya registradas (que guardan la accion como entero) siguen
    significando lo mismo."""
    assert [int(a) for a in CARDINALES] == [0, 1, 2, 3]
    assert CARDINALES == (Accion.NORTE, Accion.SUR, Accion.ESTE, Accion.OESTE)
    assert not any(a.es_diagonal for a in CARDINALES)
    assert len(Accion) == 8


def test_las_diagonales_mueven_una_celda_en_cada_eje():
    assert Accion.NORESTE.desplazamiento == (1, 1)
    assert Accion.NOROESTE.desplazamiento == (-1, 1)
    assert Accion.SURESTE.desplazamiento == (1, -1)
    assert Accion.SUROESTE.desplazamiento == (-1, -1)
    assert all(a.es_diagonal for a in Accion if a not in CARDINALES)


@pytest.mark.parametrize('accion', [Accion.NORESTE, Accion.NOROESTE,
                                    Accion.SURESTE, Accion.SUROESTE])
def test_una_diagonal_llega_a_la_celda_diagonal(accion, comun, protocolo):
    """Con viento y arrastre, igual que las cardinales: un paso = una celda."""
    env = construir('mapa_1.yaml', comun, protocolo,
                    k_arrastre=0.3, viento=(2.0, 0.0))
    env.reset(clave())
    nx, ny = comun.dominio.n_celdas
    cx, cy = comun.dominio.centro_celda(nx // 2, ny // 2)
    env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
    antes = comun.dominio.celda_de(env.piloto.pose()[:2])
    resultado = env.step(accion)
    assert not resultado.info['bloqueado']
    assert resultado.info['llego']
    di, dj = accion.desplazamiento
    assert resultado.observacion.celda == (antes[0] + di, antes[1] + dj)


def test_una_diagonal_cuesta_mas_tiempo_que_una_cardinal(comun, protocolo):
    """Recorre sqrt(2) celdas: sin viento debe tardar claramente mas que una
    cardinal (no exactamente sqrt(2) veces, por la aceleracion y la llegada)."""
    env = construir('mapa_1.yaml', comun, protocolo)
    nx, ny = comun.dominio.n_celdas
    tiempos = {}
    for accion in (Accion.ESTE, Accion.NORESTE):
        env.reset(clave())
        cx, cy = comun.dominio.centro_celda(nx // 2, ny // 2)
        env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
        t0 = env.piloto.tiempo()
        env.step(accion)
        tiempos[accion] = env.piloto.tiempo() - t0
    razon = tiempos[Accion.NORESTE] / tiempos[Accion.ESTE]
    assert 1.15 < razon <= math.sqrt(2.0) + 0.05, razon


def test_el_limite_del_paso_escala_con_la_distancia(comun, protocolo):
    env = construir('mapa_3.yaml', comun, protocolo)
    for a in CARDINALES:
        assert env.limite_para(a) == env.limite_por_paso
    assert env.limite_para(Accion.SUROESTE) == pytest.approx(
        math.sqrt(2.0) * env.limite_por_paso)


def test_no_se_puede_cortar_la_esquina_de_un_obstaculo(comun, protocolo):
    """Una diagonal cuya celda destino esta libre, pero con una de sus dos
    cardinales ocupada, pasaria rozando la esquina del obstaculo: se bloquea,
    cuesta tiempo como cualquier choque y el UAV no se mueve."""
    for nombre in ('mapa_2.yaml', 'mapa_3.yaml'):
        env = construir(nombre, comun, protocolo)
        env.reset(clave(mapa=int(nombre[5])))
        nx, ny = comun.dominio.n_celdas
        for i in range(nx):
            for j in range(ny):
                if not env.celda_libre(i, j):
                    continue
                for accion in Accion:
                    if not accion.es_diagonal:
                        continue
                    di, dj = accion.desplazamiento
                    if not env.celda_libre(i + di, j + dj):
                        continue
                    if env.celda_libre(i + di, j) and env.celda_libre(i, j + dj):
                        continue
                    cx, cy = comun.dominio.centro_celda(i, j)
                    env.piloto.teletransportar(cx, cy,
                                               comun.dominio.altitud_vuelo)
                    t0 = env.piloto.tiempo()
                    resultado = env.step(accion)
                    assert resultado.info['bloqueado'] is True
                    assert resultado.info['motivo'] == 'esquina de obstaculo'
                    assert resultado.observacion.celda == (i, j)
                    assert env.piloto.tiempo() > t0
                    return
    pytest.fail('los Mapas 2-3 deberian tener alguna esquina de obstaculo')


@pytest.mark.parametrize('mapa', [2, 3])
def test_la_vista_del_mapa_bloquea_lo_mismo_que_el_entorno(mapa, comun, protocolo):
    """``VistaMapa.accion_libre`` (lo que usan las estrategias para planificar)
    y ``UAVEnv.step`` (lo que de verdad ocurre) aplican la MISMA regla, incluida
    la de las esquinas. Si divergieran, una estrategia planificaria rutas que
    el entorno bloquea. Se comprueba volando pares (celda, accion) al azar,
    con un minimo de casos de cada tipo."""
    env = construir(f'mapa_{mapa}.yaml', comun, protocolo)
    env.reset(clave(mapa=mapa))
    vista = VistaMapa.de_entorno(env)
    rng = np.random.default_rng(15)
    nx, ny = comun.dominio.n_celdas
    libres = [(i, j) for i in range(nx) for j in range(ny) if env.celda_libre(i, j)]
    # Celdas junto a obstaculos, donde estan los casos interesantes.
    bordes = [c for c in libres
              if any(not env.celda_libre(c[0] + di, c[1] + dj)
                     for di in (-1, 0, 1) for dj in (-1, 0, 1))]
    # Las esquinas son pocas: se incluyen todas (hasta 20) y se completa con
    # pares al azar.
    esquinas = [(c, a) for c in bordes for a in Accion if a.es_diagonal
                and env.celda_libre(c[0] + a.desplazamiento[0],
                                    c[1] + a.desplazamiento[1])
                and not (env.celda_libre(c[0] + a.desplazamiento[0], c[1])
                         and env.celda_libre(c[0], c[1] + a.desplazamiento[1]))]
    casos = esquinas[:20] + [(bordes[int(rng.integers(len(bordes)))],
                              Accion(int(rng.integers(8)))) for _ in range(140)]
    vistos = {'libre': 0, 'bloqueada': 0, 'esquina': 0}
    for celda, accion in casos:
        x, y = comun.dominio.centro_celda(*celda)
        env.piloto.teletransportar(x, y, comun.dominio.altitud_vuelo)
        r = env.step(accion)
        assert r.info['bloqueado'] == (not vista.accion_libre(celda, accion)), (
            celda, accion.name, r.info)
        if not r.info['bloqueado']:
            vistos['libre'] += 1
        elif r.info['motivo'] == 'esquina de obstaculo':
            vistos['esquina'] += 1
        else:
            vistos['bloqueada'] += 1
    assert min(vistos.values()) >= 5, vistos


def test_vecinas_libres_son_las_ocho_en_el_orden_del_enum(comun, protocolo):
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave())
    vista = VistaMapa.de_entorno(env)
    assert vista.vecinas_libres((15, 15)) == list(Accion)
    assert vista.vecinas_libres((0, 0)) == [Accion.NORTE, Accion.ESTE,
                                            Accion.NORESTE]


# ---------------------------------------------------------------------------
# Frontera y obstaculos
# ---------------------------------------------------------------------------

def test_no_se_puede_salir_de_omega(comun, protocolo):
    """La frontera es LOGICA: la accion se bloquea, el UAV no sale."""
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave())
    nx, ny = comun.dominio.n_celdas

    # Esquina noreste, empujando hacia afuera.
    cx, cy = comun.dominio.centro_celda(nx - 1, ny - 1)
    env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
    for accion in (Accion.NORTE, Accion.ESTE):
        resultado = env.step(accion)
        assert resultado.info['bloqueado'] is True
        assert resultado.info['motivo'] == 'fuera de Omega'
        assert comun.dominio.contiene(resultado.observacion.posicion[:2])


def test_bloquearse_igual_consume_tiempo(comun, protocolo):
    """Chocar contra la pared no puede ser una espera gratuita.

    Si costara cero, un agente podria detenerse indefinidamente sin gastar
    presupuesto, que es una accion que el conjunto {N,S,E,O} no le da.
    """
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave())
    nx, ny = comun.dominio.n_celdas
    cx, cy = comun.dominio.centro_celda(nx - 1, 5)
    env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)

    t0 = env.piloto.tiempo()
    resultado = env.step(Accion.ESTE)
    assert resultado.info['bloqueado'] is True
    assert env.piloto.tiempo() > t0


@pytest.mark.parametrize('mapa', [1, 3])
def test_chocar_muchas_veces_no_deja_que_el_viento_se_lleve_al_uav(
        mapa, comun, protocolo):
    """Un paso bloqueado sostiene en el CENTRO DE LA CELDA, no en
    la posicion del momento. Si sostuviera donde esta, cada intento (0,1 s)
    tomaria como referencia el punto ya corrido por el viento y la deriva se
    acumularia: en Gazebo, 122 choques seguidos de un DQN sin entrenar
    sacaron al X3 por la geocerca. Ninguna bateria anterior tuvo pasos
    bloqueados."""
    from tesis_sim.dqn_entorno import EntornoDQN
    env = EntornoDQN(mapa, comun=comun, protocolo=protocolo).env  # con arrastre
    env.reset(clave(mapa=mapa))
    nx, ny = comun.dominio.n_celdas
    for celda, accion in (((nx - 1, 10), Accion.ESTE), ((0, 10), Accion.OESTE),
                          ((10, ny - 1), Accion.NORTE), ((10, 0), Accion.SUR)):
        cx, cy = comun.dominio.centro_celda(*celda)
        env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)
        for _ in range(150):
            r = env.step(accion)
            assert r.info['bloqueado'] is True
        x, y = r.observacion.posicion[:2]
        assert math.hypot(x - cx, y - cy) < 0.5 * comun.dominio.delta
        assert tuple(r.observacion.celda) == celda


def test_no_se_puede_entrar_en_un_obstaculo_bloqueante(comun, protocolo):
    """Los sobrevolables NO bloquean; los altos si."""
    escenario = cargar_escenario('mapa_2.yaml', comun)
    piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                         comun.uav.velocidad_max_vertical)
    env = UAVEnv(escenario, comun, protocolo, piloto)
    env.reset(clave(mapa=2))

    # Buscar una celda libre que tenga una vecina ocupada.
    nx, ny = comun.dominio.n_celdas
    encontrado = False
    for i in range(nx):
        for j in range(ny):
            if env.ocupada[i, j]:
                continue
            for accion in Accion:
                di, dj = accion.desplazamiento
                if not env.celda_libre(i + di, j + dj) and \
                        comun.dominio.celda_valida(i + di, j + dj):
                    cx, cy = comun.dominio.centro_celda(i, j)
                    env.piloto.teletransportar(
                        cx, cy, comun.dominio.altitud_vuelo)
                    resultado = env.step(accion)
                    assert resultado.info['bloqueado'] is True
                    assert resultado.info['motivo'] == 'obstaculo bloqueante'
                    assert resultado.observacion.celda == (i, j)
                    encontrado = True
                    break
            if encontrado:
                break
        if encontrado:
            break
    assert encontrado, 'el Mapa 2 deberia tener alguna celda libre junto a un obstaculo'


def test_los_obstaculos_sobrevolables_no_bloquean(comun, protocolo):
    """Coherencia con la decision de diseño: el UAV pasa por encima."""
    escenario = cargar_escenario('mapa_2.yaml', comun)
    piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                         comun.uav.velocidad_max_vertical)
    env = UAVEnv(escenario, comun, protocolo, piloto)
    sobrevolables = escenario.obstaculos_sobrevolables(comun.dominio)
    assert sobrevolables, 'el Mapa 2 debe tener obstaculos sobrevolables'
    for obstaculo in sobrevolables:
        i, j = comun.dominio.celda_de(obstaculo.centro)
        assert not env.ocupada[i, j], (
            f'el obstaculo sobrevolable en {obstaculo.centro} no debe ocupar '
            'celda de Omega_free.')


# ---------------------------------------------------------------------------
# Reproducibilidad de la instancia
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', MAPAS)
def test_la_instancia_no_depende_de_la_estrategia(nombre, comun, protocolo):
    """EL INVARIANTE QUE HACE VALIDO EL WILCOXON PAREADO.

    Dos estrategias distintas, misma repeticion: deben enfrentar exactamente la
    misma fuente, el mismo viento y la misma pose inicial. Si el escenario se
    re-sorteara por estrategia, el test pareado del Modulo 4 quedaria mal
    especificado y la comparacion no mediria lo que dice medir.
    """
    mapa_id = int(nombre[5])
    env_a = construir(nombre, comun, protocolo)
    env_b = construir(nombre, comun, protocolo)

    obs_a = env_a.reset(clave(rep=7, mapa=mapa_id, estrategia='polillas'))
    obs_b = env_b.reset(clave(rep=7, mapa=mapa_id, estrategia='dqn'))

    assert env_a.fuente == env_b.fuente
    assert obs_a.posicion == obs_b.posicion
    assert obs_a.celda == obs_b.celda
    assert obs_a.lectura == obs_b.lectura
    assert env_a.serie_viento.actual() == env_b.serie_viento.actual()


@pytest.mark.parametrize('nombre', MAPAS)
def test_repeticiones_distintas_dan_instancias_distintas(nombre, comun, protocolo):
    """El complemento: si todas las repeticiones fueran iguales, las 30 no
    aportarian varianza y el intervalo de confianza seria falso."""
    mapa_id = int(nombre[5])
    fuentes = set()
    for rep in range(8):
        env = construir(nombre, comun, protocolo)
        env.reset(clave(rep=rep, mapa=mapa_id))
        fuentes.add(env.fuente)
    assert len(fuentes) >= 7, (
        f'{nombre}: 8 repeticiones produjeron solo {len(fuentes)} fuentes '
        'distintas.')


def test_la_misma_clave_reproduce_la_corrida(comun, protocolo):
    """Dos corridas con la misma clave y las mismas acciones deben coincidir."""
    acciones = [Accion.NORTE, Accion.ESTE, Accion.ESTE, Accion.SUR,
                Accion.OESTE, Accion.NORTE]
    trazas = []
    for _ in range(2):
        env = construir('mapa_1.yaml', comun, protocolo)
        env.reset(clave(rep=3))
        traza = [env.step(a).observacion for a in acciones]
        trazas.append([(o.celda, o.lectura, o.t) for o in traza])
    assert trazas[0] == trazas[1]


# ---------------------------------------------------------------------------
# Fuente, sensor y muestreo
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', MAPAS)
def test_la_fuente_cae_en_la_region_valida_y_en_omega_free(nombre, comun,
                                                           protocolo):
    """Fuera de la region de barlovento la pluma saldria del dominio; dentro de
    un obstaculo BLOQUEANTE la fuente no seria alcanzable (dentro de uno
    sobrevolable si puede caer)."""
    mapa_id = int(nombre[5])
    for rep in range(10):
        env = construir(nombre, comun, protocolo)
        env.reset(clave(rep=rep, mapa=mapa_id))
        x, y = env.fuente
        region = env.escenario.fuente.region_valida
        assert region['x'][0] <= x <= region['x'][1]
        assert region['y'][0] <= y <= region['y'][1]
        i, j = comun.dominio.celda_de((x, y))
        assert not env.ocupada[i, j]


def _dentro_de_sobrevolable(env, x, y):
    for o in env.escenario.obstaculos:
        if o.bloquea_navegacion(env.dominio.altitud_vuelo):
            continue
        cx, cy = o.centro
        if o.tipo == 'caja':
            if abs(x - cx) <= o.dim[0] / 2 and abs(y - cy) <= o.dim[1] / 2:
                return True
        elif math.hypot(x - cx, y - cy) <= o.radio:
            return True
    return False


@pytest.mark.parametrize('identificador, mapa, nivel, rep, esperada', [
    # Dos fuentes de la formal (tabla de E6), una DENTRO de la caja sobrevolable
    # de 5 m del Mapa 3 y otra DENTRO de la caja de 4 m del Mapa 2.
    ('polilla', 3, 0, 8, (-21.41040482807849, -2.233049707996603)),
    ('polilla', 2, 0, 1, (-18.629808035883556, 5.316167714880756)),
])
def test_la_regla_de_la_fuente_reproduce_la_formal(identificador, mapa, nivel, rep,
                                                   esperada, comun, protocolo):
    """La regla del sorteo (rechazar solo bloqueantes) fija la instancia de cada
    semilla: si alguien la "arregla" para excluir tambien los sobrevolables,
    la formal deja de reproducirse. Bit a bit contra la tabla de E6."""
    env = construir(f'mapa_{mapa}.yaml', comun, protocolo)
    k = ClaveCorrida(identificador, mapa, nivel, rep, 'formal')
    fuente = env._sortear_fuente(derivar(protocolo.semilla_maestra, k).rng('fuente'))
    assert fuente == esperada
    assert _dentro_de_sobrevolable(env, *fuente)


def test_rechazar_dentro_de_obstaculo_controla_el_sorteo(comun, protocolo):
    """Con True (los tres mapas) nunca cae en un bloqueante; con False el
    rechazo se apaga y, en el Mapa 3, alguna fuente cae en uno."""
    import dataclasses
    escenario = cargar_escenario('mapa_3.yaml', comun)
    assert escenario.fuente.rechazar_dentro_de_obstaculo
    sin_rechazo = dataclasses.replace(
        escenario, fuente=dataclasses.replace(escenario.fuente,
                                              rechazar_dentro_de_obstaculo=False))
    con = UAVEnv(escenario, comun, protocolo, PilotoIdeal(2.0, 1.0))
    sin = UAVEnv(sin_rechazo, comun, protocolo, PilotoIdeal(2.0, 1.0))
    en_bloqueante = 0
    for rep in range(200):
        k = clave(rep=rep, mapa=3)
        x, y = con._sortear_fuente(derivar(protocolo.semilla_maestra, k).rng('fuente'))
        assert not con.ocupada[comun.dominio.celda_de((x, y))]
        x, y = sin._sortear_fuente(derivar(protocolo.semilla_maestra, k).rng('fuente'))
        en_bloqueante += bool(sin.ocupada[comun.dominio.celda_de((x, y))])
    assert en_bloqueante > 0


@pytest.mark.parametrize('nombre', MAPAS)
def test_el_uav_nunca_despega_cerca_de_la_fuente(nombre, comun, protocolo):
    """Decision del 2026-09-29: un UAV real no despega al lado de la fuga.

    Sin la cota, en 200 repeticiones el 2 % de las corridas de los Mapas 2 y 3
    empezaba ya dentro de delta (exito regalado en t = 0), la peor a 0,9 m.
    Mutacion verificada: sin el filtro de _sortear_celda_inicial, falla.
    """
    mapa_id = int(nombre[5])
    env = construir(nombre, comun, protocolo)
    assert protocolo.distancia_minima_inicio > protocolo.delta
    distancias = []
    for rep in range(60):
        obs = env.reset(clave(rep=rep, mapa=mapa_id))
        distancias.append(math.dist(
            comun.dominio.centro_celda(*obs.celda), env.fuente))
    assert min(distancias) >= protocolo.distancia_minima_inicio, (
        f'{nombre}: el UAV nacio a {min(distancias):.1f} m de la fuente')


def test_el_muestreo_va_sobre_una_grilla_fija_de_tiempo(comun, protocolo):
    """Las muestras caen en multiplos de 1/f_s, no una por iteracion del lazo.

    Si dependieran de las iteraciones, cuantos numeros aleatorios consume el
    sensor cambiaria con la carga de la maquina y la realizacion del ruido
    dejaria de ser reproducible.
    """
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave())
    for _ in range(5):
        env.step(Accion.NORTE)

    periodo = env.periodo_muestreo
    instantes = [t for t, _ in env.mediciones[1:]]   # la 0 es la de reset()
    assert len(instantes) > 5
    for k, t in enumerate(instantes):
        assert abs(t - k * periodo) < 1e-6, (
            f'muestra {k} en t={t}, se esperaba {k * periodo}')


def test_la_trayectoria_y_las_mediciones_se_registran(comun, protocolo):
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave())
    for _ in range(3):
        env.step(Accion.ESTE)
    assert len(env.trayectoria) > 10
    assert len(env.mediciones) > 3
    registro = env.como_registro()
    assert registro['mapa'] == 1
    assert registro['pasos'] == 3
    assert 'semillas' in registro and 'sensor' in registro


# ---------------------------------------------------------------------------
# Viento
# ---------------------------------------------------------------------------

def test_el_entorno_publica_el_viento_al_piloto(comun, protocolo):
    """Un proceso estocastico, dos consumidores: el viento que dobla la pluma
    tiene que ser el que empuja al UAV."""
    env = construir('mapa_3.yaml', comun, protocolo)
    env.reset(clave(mapa=3))
    env.step(Accion.NORTE)
    assert env.piloto.viento_publicado, 'el entorno no publico ningun viento'
    # El ultimo valor publicado debe ser el estado actual de la serie.
    _, u, direccion = env.piloto.viento_publicado[-1]
    actual = env.serie_viento.actual()
    assert u == pytest.approx(actual.u)
    assert direccion == pytest.approx(actual.direccion)


def test_el_viento_avanza_con_el_reloj_de_simulacion(comun, protocolo):
    """En el Mapa 3 el viento es turbulento: tras varios pasos debe haber
    cambiado, y haberlo hecho contra el tiempo de SIMULACION."""
    env = construir('mapa_3.yaml', comun, protocolo)
    env.reset(clave(mapa=3))
    primero = env.serie_viento.actual()
    for _ in range(6):
        env.step(Accion.NORTE)
    ultimo = env.serie_viento.actual()
    assert (primero.u, primero.direccion) != (ultimo.u, ultimo.direccion)


def test_en_el_mapa_1_el_viento_es_constante(comun, protocolo):
    """El Mapa 1 es de viento uniforme: la serie no debe moverse."""
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave())
    primero = env.serie_viento.actual()
    for _ in range(6):
        env.step(Accion.ESTE)
    ultimo = env.serie_viento.actual()
    assert primero.u == pytest.approx(ultimo.u)
    assert primero.direccion == pytest.approx(ultimo.direccion)


# ---------------------------------------------------------------------------
# Terminacion
# ---------------------------------------------------------------------------

def test_termina_al_entrar_en_el_radio_de_convergencia(comun, protocolo):
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave())
    # Colocar el UAV una celda al norte de la fuente y bajar hacia ella.
    fx, fy = env.fuente
    i, j = comun.dominio.celda_de((fx, fy))
    cx, cy = comun.dominio.centro_celda(i, j + 1)
    env.piloto.teletransportar(cx, cy, comun.dominio.altitud_vuelo)

    resultado = env.step(Accion.SUR)
    assert resultado.info['distancia_a_la_fuente'] <= protocolo.delta
    assert resultado.terminado is True
    assert resultado.truncado is False


def test_se_trunca_al_agotar_el_presupuesto_de_tiempo(comun, protocolo):
    """t_max es el denominador de la tasa de exito: tiene que morder."""
    env = construir('mapa_1.yaml', comun, protocolo)
    env.reset(clave(rep=11))
    # Fuente FUERA de Omega, para que el exito sea imposible por construccion y
    # el test aisle la condicion de truncamiento. Con una fuente valida, el
    # zigzag del UAV podria alcanzarla por casualidad y el test seria inestable.
    env.fuente = (-500.0, -500.0)
    truncado = False
    for _ in range(4000):
        accion = Accion.NORTE if (env._pasos // 15) % 2 == 0 else Accion.SUR
        resultado = env.step(accion)
        if resultado.terminado:
            pytest.fail('no deberia encontrar la fuente en esta prueba')
        if resultado.truncado:
            truncado = True
            break
    assert truncado
    assert env._t_sim >= protocolo.t_max


def test_step_antes_de_reset_falla_con_mensaje_claro(comun, protocolo):
    env = construir('mapa_1.yaml', comun, protocolo)
    with pytest.raises(RuntimeError, match='reset'):
        env.step(Accion.NORTE)


# ---------------------------------------------------------------------------
# Lazo de posicion bajo viento fuerte
# ---------------------------------------------------------------------------

def _celda_con_vecinas_libres(env):
    nx, ny = env.dominio.n_celdas
    for i in range(nx // 2, nx - 1):
        for j in range(ny // 2, ny - 1):
            if all(env.celda_libre(i + di, j + dj)
                   for di, dj in ((0, 0), (1, 0), (-1, 0), (0, 1), (0, -1))):
                return i, j
    raise AssertionError('no hay celda con las cuatro vecinas libres')


def test_bajo_viento_fuerte_el_uav_llega_y_se_estabiliza(comun, protocolo):
    """El lazo de posicion NO puede dejar error permanente bajo viento.

    Con un lazo solo proporcional, una deriva sostenida d se equilibra con un
    error ~ d / Kp. Se elige un arrastre que reproduce el orden de magnitud del
    Mapa 3 sobre el X3 real (error P de ~0,9 m, por encima de la tolerancia de
    llegada de 0,5 m): se midio que asi ningun reset estabilizaba y
    que buena parte de los pasos agotaban su limite sin llegar.

    Con la accion integral el error permanente desaparece: todos llegan.
    Mutacion verificada: con ``ganancia_integral = 0`` este test falla.
    """
    env = construir('mapa_3.yaml', comun, protocolo,
                    k_arrastre=0.12, seguimiento=0.9)
    env.reset(clave(mapa=3))
    assert env.ultimo_reset_estable, 'el reset no logro estabilizar'

    i, j = _celda_con_vecinas_libres(env)
    for accion in (Accion.ESTE, Accion.OESTE, Accion.NORTE, Accion.SUR):
        cx, cy = env.dominio.centro_celda(i, j)
        env.piloto.teletransportar(cx, cy, env.dominio.altitud_vuelo)
        assert env.piloto.estabilizar((cx, cy), env.dominio.altitud_vuelo)
        resultado = env.step(accion)
        assert resultado.info['llego'], (
            f'{accion.name}: el UAV no alcanzo la celda contigua bajo viento')


def test_reset_despega_en_el_punto_despejado_antes_de_ir_a_la_partida(
        comun, protocolo):
    """El orden del reset es preparar -> despegar en
    ``punto_despegue`` -> teletransportar a la partida -> estabilizar. Si el
    despegue falla, el reset NO es estable (falla de planta)."""
    env = construir('mapa_2.yaml', comun, protocolo)
    llamadas = []
    original = env.piloto.despegar

    def espia(x, y, z, _ok=[True]):
        llamadas.append((x, y, z))
        original(x, y, z)
        return _ok[0]

    env.piloto.despegar = espia
    env.reset(clave(rep=6, mapa=2))
    assert llamadas == [(*comun.dominio.punto_despegue,
                         comun.dominio.altitud_vuelo)]
    assert env.ultimo_despegue_estable and env.ultimo_reset_estable

    espia.__defaults__[0][0] = False      # MUTACION: el despegue falla
    env.reset(clave(rep=6, mapa=2))
    assert not env.ultimo_despegue_estable
    assert not env.ultimo_reset_estable


@pytest.mark.parametrize('afuera, corta', [(19.0, False), (21.0, True)])
def test_geocerca_corta_el_episodio_como_falla_de_planta(
        comun, protocolo, afuera, corta):
    """A mas de GEOCERCA (20 m, decision del autor) fuera de Omega
    el episodio se corta y se marca como falla de PLANTA. A 19 m no."""
    from tesis_sim.episodio import correr_episodio
    env = construir('mapa_1.yaml', comun, protocolo)
    assert env.GEOCERCA == 20.0
    env.reset(clave(rep=0))
    original = env.piloto._aplicar
    _, x_max, _, _ = comun.dominio.limites_gazebo

    def escaparse(cmd):          # la planta pierde el control: se va al este
        original(cmd)
        env.piloto._p[0] = x_max + afuera
    env.piloto._aplicar = escaparse

    r = env.step(Accion.NORTE)
    assert r.truncado is corta
    assert (r.info.get('falla_planta') == 'geocerca') is corta
