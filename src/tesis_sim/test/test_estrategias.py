"""Tests del Modulo 2 (interfaz + baselines) y de la corrida completa.

Protegen las propiedades que hacen justa la comparacion entre estrategias:

* las que no usan el sensor NO PUEDEN leerlo (reciben NaN, sin viento);
* los baselines nunca intentan moverse a una celda bloqueada;
* cada estrategia es determinista dada su semilla (si no, la memoria medida
  por reproduccion no corresponderia a la corrida real, y la corrida no seria
  replicable);
* la observacion trae TODAS las muestras del tramo, sin huecos ni duplicados;
* las metricas por corrida respetan sus definiciones (Ec. 5, 6 y 8).

Corren SIN Gazebo, con ``PilotoIdeal``.
"""

import dataclasses
import math
import subprocess
import sys

import numpy as np
import pytest

from tesis_sim.baselines import BASELINES, EspiralCuadrada, Lawnmower, RandomWalk
from tesis_sim.config import (
    EstrategiaCfg,
    cargar_entorno_comun,
    cargar_escenario,
    cargar_protocolo,
)
from tesis_sim.entorno import Accion, Observacion, UAVEnv
from tesis_sim.episodio import (
    REGISTRO,
    ErrorDeReproduccion,
    correr_episodio,
    crear_estrategia,
    medir_memoria,
    reproducir,
)
from tesis_sim.estrategia import Estrategia, VistaMapa, filtrar_observacion
from tesis_sim.piloto import PilotoIdeal
from tesis_sim.semillas import ClaveCorrida

MAPAS = ['mapa_1.yaml', 'mapa_2.yaml', 'mapa_3.yaml']


@pytest.fixture(scope='module')
def comun():
    return cargar_entorno_comun()


@pytest.fixture(scope='module')
def protocolo(comun):
    return cargar_protocolo('protocolo.yaml', comun)


def construir(nombre_mapa, comun, protocolo):
    escenario = cargar_escenario(nombre_mapa, comun)
    piloto = PilotoIdeal(comun.uav.velocidad_max_horizontal,
                         comun.uav.velocidad_max_vertical)
    return UAVEnv(escenario, comun, protocolo, piloto)


def clave(estrategia, mapa=1, rep=0):
    return ClaveCorrida(estrategia=estrategia, mapa_id=mapa,
                        nivel_ruido_idx=0, repeticion=rep, fase='piloto')


def mapa_de(nombre, comun, protocolo):
    return VistaMapa.de_entorno(construir(nombre, comun, protocolo))


# ---------------------------------------------------------------------------
# Coherencia con protocolo.yaml
# ---------------------------------------------------------------------------

def test_los_tres_baselines_del_protocolo_estan_implementados(protocolo):
    tradicionales = {e.id for e in protocolo.estrategias if not e.usa_sensor}
    assert tradicionales == set(BASELINES)
    for cfg in protocolo.estrategias:
        if cfg.id in BASELINES:
            estrategia = crear_estrategia(cfg)
            assert estrategia.id == cfg.id
            assert estrategia.usa_sensor is False


def test_crear_estrategia_rechaza_usa_sensor_incoherente():
    cfg = EstrategiaCfg(id='random_walk', nombre='x', usa_sensor=True)
    with pytest.raises(ValueError, match='usa_sensor'):
        crear_estrategia(cfg)


def test_crear_estrategia_avisa_si_falta_implementar(protocolo):
    # Estan todas implementadas: se usa una inventada.
    cfg = dataclasses.replace(protocolo.estrategia('lawnmower'), id='inventada')
    with pytest.raises(KeyError, match='no implementada'):
        crear_estrategia(cfg)


def test_los_parametros_salen_del_yaml(protocolo):
    """La propuesta pide no codificar parametros en el codigo fuente."""
    lawnmower = crear_estrategia(protocolo.estrategia('lawnmower'))
    assert lawnmower.espaciado == protocolo.estrategia('lawnmower').params[
        'espaciado_celdas']


# ---------------------------------------------------------------------------
# Separacion entre grupos
# ---------------------------------------------------------------------------

def test_sin_sensor_la_lectura_llega_como_nan_y_sin_viento(comun, protocolo):
    env = construir('mapa_1.yaml', comun, protocolo)
    obs = env.reset(clave('random_walk'))
    assert not math.isnan(obs.lectura)

    vista = filtrar_observacion(obs, usa_sensor=False)
    assert math.isnan(vista.lectura)
    assert vista.viento is None
    assert vista.muestras == ()
    # La posicion y el tiempo si llegan: sin ellos no se puede navegar.
    assert vista.posicion == obs.posicion and vista.t == obs.t

    assert filtrar_observacion(obs, usa_sensor=True) is obs


class _Espia(Estrategia):
    """Registra lo que ve. Sirve para verificar el filtro DENTRO de la corrida."""

    id = 'espia'
    usa_sensor = False

    def reiniciar(self, mapa, rng):
        super().reiniciar(mapa, rng)
        self.vistas = []

    def decidir(self, obs):
        self.vistas.append(obs)
        return self.mapa.vecinas_libres(obs.celda)[0]


def test_la_corrida_aplica_el_filtro(comun, protocolo):
    """Mutacion verificada: si correr_episodio pasa ``obs`` sin filtrar, falla."""
    env = construir('mapa_1.yaml', comun, protocolo)
    espia = _Espia()
    ep = correr_episodio(env, espia, clave('espia'))
    assert ep.pasos > 0
    assert all(math.isnan(v.lectura) and v.viento is None and v.muestras == ()
               for v in espia.vistas)


# ---------------------------------------------------------------------------
# Muestras del tramo
# ---------------------------------------------------------------------------

def test_las_muestras_de_los_tramos_son_todas_las_del_sensor(comun, protocolo):
    """Sin huecos ni duplicados: concatenadas, son exactamente env.mediciones.

    Decision del 2026-09-29: el agente ve las ~20 muestras de cada paso, no
    solo la lectura al llegar. Si se perdiera alguna, el ruido efectivo que ve
    cada estrategia dependeria de como se cortan los tramos.
    """
    env = construir('mapa_2.yaml', comun, protocolo)
    obs = env.reset(clave('x', mapa=2))
    todas = list(obs.muestras)
    for accion in (Accion.NORTE, Accion.ESTE, Accion.ESTE, Accion.SUR):
        obs = env.step(accion).observacion
        assert len(obs.muestras) >= 5, 'un paso de 2 m a 10 Hz da muchas muestras'
        todas.extend(obs.muestras)
    assert todas == env.mediciones


# ---------------------------------------------------------------------------
# Baselines
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('nombre', MAPAS)
@pytest.mark.parametrize('id_estrategia', sorted(BASELINES))
def test_los_baselines_nunca_intentan_entrar_a_una_celda_bloqueada(
        nombre, id_estrategia, comun, protocolo):
    """Chocar cuesta tiempo: un baseline que choca mide choques, no busqueda.

    Mutacion verificada: con RandomWalk sorteando entre las cuatro acciones,
    este test falla.
    """
    mapa_id = int(nombre[5])
    env = construir(nombre, comun, protocolo)
    estrategia = crear_estrategia(protocolo.estrategia(id_estrategia))
    ep = correr_episodio(env, estrategia, clave(id_estrategia, mapa_id, rep=1))
    mapa = VistaMapa.de_entorno(env)
    for obs, accion in zip(ep.observaciones, ep.acciones):
        di, dj = Accion(accion).desplazamiento
        destino = (obs.celda[0] + di, obs.celda[1] + dj)
        assert mapa.celda_libre(destino), (
            f'{id_estrategia} intento ir de {obs.celda} a {destino}')


def test_un_barrido_completo_del_lawnmower_pasa_a_delta_de_todo(comun, protocolo):
    """Con espaciado 3 (= 2*delta / lado de celda), todo punto de Omega queda a
    <= delta de alguna celda del plan. Es lo que justifica el espaciado."""
    mapa = mapa_de('mapa_1.yaml', comun, protocolo)
    lawnmower = Lawnmower(espaciado_celdas=3)
    lawnmower.reiniciar(mapa, np.random.default_rng(0))
    plan = lawnmower._planificar((0, 0))
    centros = np.array([mapa.dominio.centro_celda(*c) for c in plan])
    nx, ny = mapa.n_celdas
    for i in range(nx):
        for j in range(ny):
            p = np.array(mapa.dominio.centro_celda(i, j))
            assert np.min(np.linalg.norm(centros - p, axis=1)) <= protocolo.delta


@pytest.mark.parametrize('nombre', MAPAS)
def test_los_planes_solo_contienen_celdas_libres(nombre, comun, protocolo):
    mapa = mapa_de(nombre, comun, protocolo)
    for clase in (Lawnmower, EspiralCuadrada):
        estrategia = clase(espaciado_celdas=3)
        estrategia.reiniciar(mapa, np.random.default_rng(0))
        plan = estrategia._planificar((15, 15))
        assert plan and all(mapa.celda_libre(c) for c in plan)


def test_el_lawnmower_empieza_por_el_costado_mas_cercano(comun, protocolo):
    mapa = mapa_de('mapa_1.yaml', comun, protocolo)
    lawnmower = Lawnmower(espaciado_celdas=3)
    lawnmower.reiniciar(mapa, np.random.default_rng(0))
    assert lawnmower._planificar((2, 3))[0] == (1, 0)       # SO -> hacia el N
    assert lawnmower._planificar((27, 26))[0] == (28, 29)   # NE -> hacia el S


def test_la_espiral_se_abre_desde_el_inicio(comun, protocolo):
    """E 3, N 3, O 6, S 6, E 9...: vueltas separadas 3 celdas."""
    mapa = mapa_de('mapa_1.yaml', comun, protocolo)
    espiral = EspiralCuadrada(espaciado_celdas=3)
    espiral.reiniciar(mapa, np.random.default_rng(0))
    plan = espiral._planificar((15, 15))
    assert plan[:3] == [(16, 15), (17, 15), (18, 15)]
    assert plan[3:6] == [(18, 16), (18, 17), (18, 18)]
    assert plan[6:12] == [(17, 18), (16, 18), (15, 18), (14, 18), (13, 18), (12, 18)]
    assert plan[12:18] == [(12, 17), (12, 16), (12, 15), (12, 14), (12, 13), (12, 12)]


def test_el_random_walk_depende_de_su_semilla(comun, protocolo):
    cfg = protocolo.estrategia('random_walk')
    trazas = []
    for rep in (0, 0, 1):
        env = construir('mapa_1.yaml', comun, protocolo)
        ep = correr_episodio(env, crear_estrategia(cfg), clave('random_walk', rep=rep))
        trazas.append(ep.acciones[:40])
    assert trazas[0] == trazas[1]
    assert trazas[0] != trazas[2]


# ---------------------------------------------------------------------------
# Reproducibilidad y memoria
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('id_estrategia', sorted(BASELINES))
def test_la_memoria_se_mide_en_un_proceso_nuevo(id_estrategia, comun,
                                                protocolo):
    """RSS pico de un proceso nuevo: incluye interprete y librerias (decision
    del 2026-09-29), asi que no puede ser de unos pocos KB."""
    cfg = protocolo.estrategia(id_estrategia)
    env = construir('mapa_2.yaml', comun, protocolo)
    ep = correr_episodio(env, crear_estrategia(cfg), clave(id_estrategia, 2))
    pico = medir_memoria(cfg, ep, VistaMapa.de_entorno(env),
                         protocolo.semilla_maestra)
    assert 10 * 2**20 < pico < 2 * 2**30, f'{pico / 2**20:.1f} MB'
    assert ep.memoria_pico == pico
    assert ep.metricas()['memoria_pico_bytes'] == pico


def test_la_memoria_no_depende_de_quien_llama(tmp_path, comun, protocolo):
    """Un script que importa ROS 2 y otro que no deben medir LO MISMO.

    Dos versiones anteriores fallaban: con ``multiprocessing`` (spawn) el hijo
    re-importaba el programa llamador (~35 vs ~61 MB), y con ``ru_maxrss`` el
    hijo heredaba la RSS pico del padre (31,2 vs 38,7 MB; mutacion verificada:
    volviendo a ``ru_maxrss`` este test falla).
    """
    import pickle
    cfg = protocolo.estrategia('random_walk')
    env = construir('mapa_1.yaml', comun, protocolo)
    ep = correr_episodio(env, crear_estrategia(cfg), clave('random_walk'))
    datos = tmp_path / 'ep.pkl'
    datos.write_bytes(pickle.dumps(
        (cfg, ep, VistaMapa.de_entorno(env), protocolo.semilla_maestra)))
    programa = tmp_path / 'medir.py'
    medidas = []
    for cabecera in ('', 'import rclpy, rclpy.node  # carga ROS 2\n'):
        programa.write_text(
            cabecera
            + 'import pickle, sys\n'
            + 'from tesis_sim.episodio import medir_memoria\n'
            + 'if __name__ == "__main__":\n'
            + f'    cfg, ep, mapa, m = pickle.loads(open({str(datos)!r}, "rb").read())\n'
            + '    print(medir_memoria(cfg, ep, mapa, m))\n')
        salida = subprocess.run([sys.executable, str(programa)], check=True,
                                capture_output=True, text=True).stdout
        medidas.append(int(salida.strip().splitlines()[-1]))
    assert abs(medidas[0] - medidas[1]) < 2 * 2**20, (
        f'{medidas[0] / 2**20:.1f} MB sin ROS vs {medidas[1] / 2**20:.1f} MB con ROS')


def test_el_registro_no_importa_las_estrategias_por_adelantado():
    """Igualdad de condiciones en la memoria: como se cuentan las librerias,
    cada estrategia debe cargar SOLO las suyas. Si importar el ejecutor cargara
    todas, el random walk pagaria por PyTorch cuando exista el DQN.

    Mutacion verificada: importando ``baselines`` al tope de episodio.py, falla.
    """
    codigo = ('import sys, tesis_sim.episodio; '
              'print([m for m in sys.modules if m.startswith("tesis_sim.")])')
    salida = subprocess.run([sys.executable, '-c', codigo], check=True,
                            capture_output=True, text=True).stdout
    for ruta in REGISTRO.values():
        assert ruta.split(':')[0] not in salida, salida


class _Tramposa(RandomWalk):
    """Usa el generador GLOBAL de NumPy en vez del suyo: no reproducible."""

    def decidir(self, obs):
        opciones = self.mapa.vecinas_libres(obs.celda)
        return opciones[int(np.random.randint(len(opciones)))]


def test_una_estrategia_no_reproducible_se_detecta(comun, protocolo):
    env = construir('mapa_1.yaml', comun, protocolo)
    ep = correr_episodio(env, _Tramposa(), clave('random_walk'))
    with pytest.raises(ErrorDeReproduccion):
        reproducir(_Tramposa(), ep.clave, ep.observaciones, ep.acciones,
                   VistaMapa.de_entorno(env), protocolo.semilla_maestra)


def test_una_estrategia_honesta_se_reproduce(comun, protocolo):
    cfg = protocolo.estrategia('random_walk')
    env = construir('mapa_1.yaml', comun, protocolo)
    ep = correr_episodio(env, crear_estrategia(cfg), clave('random_walk'))
    reproducir(crear_estrategia(cfg), ep.clave, ep.observaciones, ep.acciones,
               VistaMapa.de_entorno(env), protocolo.semilla_maestra)


def test_el_tamano_del_modelo(comun, protocolo):
    """El random walk no tiene modelo; los seguidores de ruta, su plan."""
    mapa = mapa_de('mapa_1.yaml', comun, protocolo)
    rw = RandomWalk()
    rw.reiniciar(mapa, np.random.default_rng(0))
    assert rw.tamano_modelo() == 0
    env = construir('mapa_1.yaml', comun, protocolo)
    lawnmower = Lawnmower()
    correr_episodio(env, lawnmower, clave('lawnmower'))
    assert lawnmower.tamano_modelo() > 0


# ---------------------------------------------------------------------------
# Metricas de la corrida
# ---------------------------------------------------------------------------

@pytest.mark.parametrize('id_estrategia', sorted(BASELINES))
def test_metricas_coherentes_con_sus_definiciones(id_estrategia, comun, protocolo):
    cfg = protocolo.estrategia(id_estrategia)
    for rep in range(3):
        env = construir('mapa_1.yaml', comun, protocolo)
        ep = correr_episodio(env, crear_estrategia(cfg), clave(id_estrategia, rep=rep))
        assert ep.exito != ep.truncado
        assert 0.0 < ep.cobertura <= 1.0
        # Cada paso recorre una celda (2 m); la trayectoria fisica no puede
        # ser mas corta que eso, salvo por la tolerancia de llegada.
        assert ep.longitud >= 0.75 * comun.dominio.delta * ep.pasos
        assert not ep.estimacion_propia
        if ep.exito:
            assert ep.t_loc == ep.t_final <= protocolo.t_max + 5.0
            # s-sombrero = posicion final => e_loc <= delta por construccion.
            assert ep.e_loc <= protocolo.delta
        else:
            # Ec. 6: el error de localizacion solo existe al converger.
            assert math.isnan(ep.t_loc) and math.isnan(ep.e_loc)
            assert ep.t_final >= protocolo.t_max
            assert ep.distancia_final > protocolo.delta


def test_la_clave_debe_ser_de_la_misma_estrategia(comun, protocolo):
    """Con la clave de otra estrategia se usaria su semilla de algoritmo."""
    env = construir('mapa_1.yaml', comun, protocolo)
    with pytest.raises(ValueError, match='semilla'):
        correr_episodio(env, RandomWalk(), clave('lawnmower'))


# ---------------------------------------------------------------------------
# Rutas con 8 acciones
# ---------------------------------------------------------------------------

def _vista(nombre, comun, protocolo):
    env = construir(nombre, comun, protocolo)
    env.reset(ClaveCorrida('lawnmower', int(nombre[5]), 0, 0, 'piloto'))
    return VistaMapa.de_entorno(env)


def _largo(ruta):
    return sum(math.sqrt(2.0) if a.es_diagonal else 1.0 for a in ruta)


def test_la_ruta_es_la_mas_corta_en_metros_en_espacio_libre(comun, protocolo):
    """Sin obstaculos el largo optimo es la distancia octil:
    max(|di|,|dj|) + (sqrt(2) - 1) * min(|di|,|dj|). Un BFS (que cuenta pasos)
    empataria rutas de largos distintos y podria devolver una mas larga."""
    vista = _vista('mapa_1.yaml', comun, protocolo)
    rng = np.random.default_rng(15)
    for _ in range(60):
        o = tuple(int(v) for v in rng.integers(0, 30, 2))
        d = tuple(int(v) for v in rng.integers(0, 30, 2))
        ruta = vista.ruta_mas_corta(o, d)
        di, dj = abs(d[0] - o[0]), abs(d[1] - o[1])
        octil = max(di, dj) + (math.sqrt(2.0) - 1.0) * min(di, dj)
        assert _largo(ruta) == pytest.approx(octil)


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_la_ruta_esquiva_obstaculos_sin_cortar_esquinas(nombre, comun, protocolo):
    vista = _vista(nombre, comun, protocolo)
    libres = [(i, j) for i in range(30) for j in range(30) if vista.celda_libre((i, j))]
    rng = np.random.default_rng(3)
    for _ in range(40):
        o = libres[int(rng.integers(len(libres)))]
        d = libres[int(rng.integers(len(libres)))]
        ruta = vista.ruta_mas_corta(o, d)
        celda = o
        for a in ruta:
            assert vista.accion_libre(celda, a)
            celda = (celda[0] + a.desplazamiento[0], celda[1] + a.desplazamiento[1])
        assert celda == d
        # Nunca mas corta que en espacio libre (cota inferior octil).
        di, dj = abs(d[0] - o[0]), abs(d[1] - o[1])
        assert _largo(ruta) >= max(di, dj) + (math.sqrt(2.0) - 1.0) * min(di, dj) - 1e-9
        assert vista.ruta_mas_corta(o, d) == ruta          # determinista


def _distancias_referencia(vista, origen):
    """Dijkstra independiente, con floats, sobre todo el mapa."""
    import heapq
    dist = {origen: 0.0}
    cola = [(0.0, origen)]
    while cola:
        d, c = heapq.heappop(cola)
        if d > dist[c] + 1e-12:
            continue
        for a in vista.vecinas_libres(c):
            n = (c[0] + a.desplazamiento[0], c[1] + a.desplazamiento[1])
            nd = d + (math.sqrt(2.0) if a.es_diagonal else 1.0)
            if nd < dist.get(n, math.inf) - 1e-12:
                dist[n] = nd
                heapq.heappush(cola, (nd, n))
    return dist


@pytest.mark.parametrize('nombre', ['mapa_2.yaml', 'mapa_3.yaml'])
def test_la_ruta_es_la_mas_corta_en_metros_con_obstaculos(nombre, comun, protocolo):
    """Contra una referencia independiente. Fija que la ruta minimiza METROS y
    no pasos: contando pasos, rodear un obstaculo por diagonales o por
    cardinales cuesta lo mismo, pero no mide lo mismo."""
    vista = _vista(nombre, comun, protocolo)
    libres = [(i, j) for i in range(30) for j in range(30) if vista.celda_libre((i, j))]
    rng = np.random.default_rng(8)
    for _ in range(12):
        o = libres[int(rng.integers(len(libres)))]
        ref = _distancias_referencia(vista, o)
        for _ in range(25):
            d = libres[int(rng.integers(len(libres)))]
            assert _largo(vista.ruta_mas_corta(o, d)) == pytest.approx(ref[d])


def test_el_random_walk_usa_las_ocho_direcciones(comun, protocolo):
    vista = _vista('mapa_1.yaml', comun, protocolo)
    rw = RandomWalk()
    rw.reiniciar(vista, np.random.default_rng(0))
    obs = Observacion(posicion=(0, 0, 10), celda=(15, 15), lectura=float('nan'),
                      viento=None, t=0.0)
    elegidas = {rw.decidir(obs) for _ in range(200)}
    assert elegidas == set(Accion)
