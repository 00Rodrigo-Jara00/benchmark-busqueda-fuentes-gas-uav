"""Runner de E6 (Modulo 3): ejecutar una corrida de la matriz y registrarla.

Todo lo de este modulo corre SIN Gazebo (el piloto se inyecta), asi que se
prueba con ``PilotoIdeal``. Los scripts ``scripts/e6.py`` (orquestador: un
Gazebo nuevo por corrida) y ``scripts/correr_corrida_e6.py`` (una corrida
sobre el Gazebo vivo) son envoltorios delgados encima de esto.

Piezas:

* :func:`crear_entorno` -- ``UAVEnv`` con el nivel de ruido y el downwash de
  la corrida. Hasta E4 el script de baterias fijaba ``nivel_ruido_idx = 0`` y
  no tenia downwash.
* :func:`sensibilidad_delta` -- distancia minima a la fuente y exito con
  radios mayores que delta, con la MISMA regla que el exito.
* :func:`fila` / :func:`series` -- lo que se guarda: una fila de la tabla de
  metricas y un ``.npz`` con la trayectoria y las mediciones completas.
* :class:`Registro` -- la tabla en disco, la reanudacion por identificador y
  el manifiesto que ata los resultados al codigo, la configuracion y los
  modelos con que se obtuvieron.
"""

from __future__ import annotations

import csv
import datetime
import hashlib
import json
import math
import os
import subprocess
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np

from tesis_sim.config import (
    EntornoComun,
    Protocolo,
    cargar_escenario,
    directorio_config,
)
from tesis_sim.entorno import UAVEnv
from tesis_sim.episodio import Episodio, correr_episodio, crear_estrategia
from tesis_sim.matriz import Corrida
from tesis_sim.semillas import derivar

__all__ = [
    'ErrorDeManifiesto',
    'Registro',
    'crear_entorno',
    'ejecutar',
    'fila',
    'manifiesto',
    'sensibilidad_delta',
    'series',
]


# -- ejecutar -----------------------------------------------------------------

def crear_entorno(corrida: Corrida, comun: EntornoComun, protocolo: Protocolo,
                  piloto) -> UAVEnv:
    """``UAVEnv`` con las condiciones de la corrida (mapa, ruido, downwash y,
    en el experimento adicional, sin corte al entrar en delta)."""
    escenario = cargar_escenario(corrida.mapa_yaml, comun)
    if escenario.id != corrida.clave.mapa_id:
        raise ValueError(
            f'{corrida.mapa_yaml} declara mapa.id = {escenario.id}, pero la '
            f'corrida es del mapa {corrida.clave.mapa_id}.')
    if corrida.sin_corte:
        protocolo = protocolo.sin_corte()
    return UAVEnv(escenario, comun, protocolo, piloto,
                  multiplicador_ruido=corrida.multiplicador_ruido,
                  aplicar_downwash=corrida.downwash)


def ejecutar(corrida: Corrida, env: UAVEnv, protocolo: Protocolo):
    """Corre la corrida sobre ``env``. Devuelve ``(episodio, estrategia)``."""
    if env.multiplicador_ruido != corrida.multiplicador_ruido \
            or env.aplicar_downwash != corrida.downwash \
            or env.escenario.id != corrida.clave.mapa_id \
            or env.protocolo.corte_al_llegar == corrida.sin_corte:
        raise ValueError(
            f'el entorno no corresponde a {corrida.identificador}: '
            'usar crear_entorno().')
    estrategia = crear_estrategia(protocolo.estrategia(corrida.clave.estrategia))
    return correr_episodio(env, estrategia, corrida.clave), estrategia


# -- sensibilidad a delta -----------------------------------------------------

def _puntos_de_evaluacion(ep: Episodio) -> List[Tuple[float, float, float]]:
    """(t, x, y) donde el entorno evaluo el exito: inicio y fin de cada paso.

    Son los mismos puntos que usa ``UAVEnv.step`` (la posicion al terminar el
    paso) mas la de partida (exito en t = 0). NO la trayectoria fisica
    completa: un UAV que roza los 3 m en mitad de un paso pero termina el paso
    a 3,2 m no tuvo exito, y la sensibilidad tiene que aplicar esa misma regla
    o compararia exitos medidos de dos formas distintas.
    """
    puntos = [(o.t, o.posicion[0], o.posicion[1]) for o in ep.observaciones]
    if ep.posicion_final is not None:
        puntos.append((ep.t_final, ep.posicion_final[0], ep.posicion_final[1]))
    return puntos


def _etiqueta_radio(r: float) -> str:
    return f'{r:g}m'.replace('.', '_')


def sensibilidad_delta(ep: Episodio, radios: Sequence[float],
                       trayectoria: Sequence[Tuple[float, float, float, float]] = ()
                       ) -> Dict[str, object]:
    """Distancia minima a la fuente y exito a posteriori con cada radio.

    Columnas: ``d_min`` (minimo sobre los puntos de evaluacion), y por cada
    radio r: ``exito_<r>`` y ``t_<r>`` (primer instante dentro de r, NaN si
    nunca). ``d_min_trayectoria`` (minimo sobre la trayectoria fisica a
    10 Hz) es solo diagnostico: puede quedar bajo delta en una corrida
    fallida, por lo dicho en :func:`_puntos_de_evaluacion`.
    """
    puntos = _puntos_de_evaluacion(ep)
    distancias = [(t, math.dist((x, y), ep.fuente)) for t, x, y in puntos]
    salida: Dict[str, object] = {
        'd_min': min((d for _, d in distancias), default=math.nan),
        'd_min_trayectoria': min(
            (math.dist((x, y), ep.fuente) for _, x, y, _ in trayectoria),
            default=math.nan),
    }
    for r in radios:
        t_r = next((t for t, d in distancias if d <= r), math.nan)
        etiqueta = _etiqueta_radio(r)
        salida[f'exito_{etiqueta}'] = not math.isnan(t_r)
        salida[f't_{etiqueta}'] = t_r
    return salida


# -- lo que se guarda ---------------------------------------------------------

def fila(corrida: Corrida, ep: Episodio, env: UAVEnv, protocolo: Protocolo,
         estrategia=None) -> Dict[str, object]:
    """Fila de la tabla de metricas. Columnas FIJAS para todas las corridas.

    Lo propio de cada estrategia (modos de la polilla, detecciones) va en una
    sola columna JSON, ``diagnostico``: asi la tabla se puede ir agregando
    linea a linea sin que cambie el encabezado.
    """
    semillas = derivar(protocolo.semilla_maestra, corrida.clave).entropia_documentada()
    puntos = _puntos_de_evaluacion(ep)
    inicio = puntos[0][1:] if puntos else (math.nan, math.nan)
    f = ep.metricas()
    f.update({
        # El identificador de la CORRIDA (con el sufijo __downwash), no el de
        # la clave: la gemela comparte clave con la principal.
        'identificador': corrida.identificador,
        'fase': corrida.clave.fase,
        'subexperimento': corrida.subexperimento,
        'downwash': corrida.downwash,
        'multiplicador_ruido': corrida.multiplicador_ruido,
        'mapa_yaml': corrida.mapa_yaml,
        'delta': protocolo.delta,
        't_max': protocolo.t_max,
        'semilla_escenario': semillas['escenario'],
        'semilla_algoritmo': semillas['algoritmo'],
        'fuente_x': ep.fuente[0],
        'fuente_y': ep.fuente[1],
        'inicio_x': inicio[0],
        'inicio_y': inicio[1],
        'distancia_inicial': math.dist(inicio, ep.fuente) if puntos else math.nan,
        'reset_estable': ep.registro_entorno.get('reset_estable'),
    })
    f.update(sensibilidad_delta(ep, protocolo.delta_sensibilidad, env.trayectoria))
    diagnostico = {}
    if estrategia is not None:
        for modo, n in getattr(estrategia, 'pasos_por_modo', {}).items():
            diagnostico[f'pasos_{modo}'] = n
        if hasattr(estrategia, 'detecciones'):
            diagnostico['detecciones'] = estrategia.detecciones
    f['diagnostico'] = json.dumps(diagnostico, sort_keys=True)
    return f


def series(ep: Episodio, env: UAVEnv) -> Dict[str, np.ndarray]:
    """Series completas de la corrida, para recomputar metricas sin re-correr.

    ``trayectoria``: (t, x, y, z) a la frecuencia de control (10 Hz).
    ``mediciones``: (t, z) del sensor a f_s, TAL COMO LAS GENERO EL SENSOR
    (las estrategias sin sensor no las vieron, pero existen igual).
    ``pasos``: (t, x, y) al inicio y al final de cada paso (donde se evalua el
    exito). ``acciones``: la decision de cada paso.
    """
    return {
        'trayectoria': np.asarray(env.trayectoria, dtype=np.float64).reshape(-1, 4),
        'mediciones': np.asarray(env.mediciones, dtype=np.float64).reshape(-1, 2),
        'pasos': np.asarray(_puntos_de_evaluacion(ep), dtype=np.float64).reshape(-1, 3),
        'acciones': np.asarray(ep.acciones, dtype=np.int8),
        'fuente': np.asarray(ep.fuente, dtype=np.float64),
    }


# -- manifiesto -----------------------------------------------------------------

class ErrorDeManifiesto(RuntimeError):
    """La reanudacion se haria con otro codigo, configuracion o modelos."""


def _sha256(ruta: Path) -> str:
    h = hashlib.sha256()
    with open(ruta, 'rb') as f:
        for bloque in iter(lambda: f.read(1 << 20), b''):
            h.update(bloque)
    return h.hexdigest()


def _git(*args: str, cwd: Path) -> str:
    try:
        return subprocess.run(['git', *args], cwd=cwd, capture_output=True,
                              text=True, check=True).stdout.strip()
    except (OSError, subprocess.CalledProcessError):
        return ''


def manifiesto(protocolo: Protocolo, repo: Path,
               dir_modelos: Optional[Path] = None) -> Dict[str, object]:
    """Lo que identifica CON QUE se obtuvieron los resultados.

    * commit de git y si habia cambios sin commitear en archivos versionados
      (los ``.pt`` no versionados no cuentan: van aparte, por hash);
    * hash de cada YAML de configuracion INSTALADO (el que de verdad se lee);
    * hash de cada modelo del DQN;
    * semilla maestra.
    """
    configs = {p.name: _sha256(p) for p in sorted(directorio_config().glob('*.yaml'))}
    modelos = {}
    if dir_modelos is not None and dir_modelos.is_dir():
        for p in sorted(dir_modelos.glob('mapa_*/modelo_final.pt')):
            modelos[str(p.relative_to(dir_modelos))] = _sha256(p)
    return {
        'git_commit': _git('rev-parse', 'HEAD', cwd=repo),
        'git_sucio': bool(_git('status', '--porcelain', '--untracked-files=no',
                               cwd=repo)),
        'configuracion_sha256': configs,
        'modelos_dqn': str(dir_modelos) if dir_modelos is not None else None,
        'modelos_dqn_sha256': modelos,
        'semilla_maestra': protocolo.semilla_maestra,
    }


#: Campos del manifiesto que NO deben cambiar al reanudar. El commit si puede
#: cambiar (p. ej. un commit de documentacion a mitad de E6): lo que importa
#: es que configuracion, modelos y semilla sean los mismos. Los commits por
#: los que paso la fase quedan anotados en ``historial``.
_CAMPOS_INVARIANTES = ('configuracion_sha256', 'modelos_dqn_sha256', 'semilla_maestra')


# -- registro en disco --------------------------------------------------------

class Registro:
    """``<raiz>/<fase>/``: ``tabla.csv``, ``series/<id>.npz``, ``manifiesto.json``.

    Reanudacion: una corrida esta HECHA si su identificador figura en la
    tabla. El orden de escritura lo garantiza: primero el ``.npz`` (escrito a
    un temporal y renombrado, que es atomico), despues la fila (con fsync).
    Si el proceso muere entre ambos, la fila falta, la corrida se repite y su
    ``.npz`` se sobrescribe con uno identico (es determinista).
    """

    def __init__(self, raiz: Path, fase: str):
        self.dir = Path(raiz) / fase
        self.dir_series = self.dir / 'series'
        self.ruta_tabla = self.dir / 'tabla.csv'
        self.ruta_manifiesto = self.dir / 'manifiesto.json'

    # manifiesto
    def abrir(self, actual: Dict[str, object], forzar: bool = False) -> None:
        """Crea la carpeta y el manifiesto, o verifica que coincida."""
        self.dir_series.mkdir(parents=True, exist_ok=True)
        ahora = datetime.datetime.now().isoformat(timespec='seconds')
        if not self.ruta_manifiesto.exists():
            datos = dict(actual, creado=ahora,
                         historial=[{'fecha': ahora, 'git_commit': actual['git_commit'],
                                     'git_sucio': actual['git_sucio']}])
        else:
            datos = json.loads(self.ruta_manifiesto.read_text())
            distintos = [c for c in _CAMPOS_INVARIANTES if datos.get(c) != actual.get(c)]
            if distintos and not forzar:
                raise ErrorDeManifiesto(
                    f'{self.ruta_manifiesto}: cambiaron {distintos} desde que se '
                    'empezo esta fase. Reanudar mezclaria resultados de dos '
                    'configuraciones distintas. Usar otra carpeta, o --forzar '
                    'si el cambio es inocuo (queda anotado en el historial).')
            datos.setdefault('historial', []).append(
                {'fecha': ahora, 'git_commit': actual['git_commit'],
                 'git_sucio': actual['git_sucio'],
                 **({'forzado': distintos} if distintos else {})})
        tmp = self.ruta_manifiesto.with_suffix('.tmp')
        tmp.write_text(json.dumps(datos, indent=2, sort_keys=True))
        os.replace(tmp, self.ruta_manifiesto)

    # tabla
    def hechas(self) -> Set[str]:
        if not self.ruta_tabla.exists():
            return set()
        with open(self.ruta_tabla, newline='') as f:
            return {r['identificador'] for r in csv.DictReader(f)}

    def guardar(self, f: Dict[str, object], datos: Dict[str, np.ndarray]) -> None:
        identificador = str(f['identificador'])
        self.dir_series.mkdir(parents=True, exist_ok=True)
        destino = self.dir_series / f'{identificador}.npz'
        tmp = self.dir_series / f'{identificador}.tmp.npz'
        np.savez_compressed(tmp, **datos)
        os.replace(tmp, destino)

        columnas = list(f)
        nueva = not self.ruta_tabla.exists() or self.ruta_tabla.stat().st_size == 0
        if not nueva:
            with open(self.ruta_tabla, newline='') as fh:
                encabezado = next(csv.reader(fh))
            if encabezado != columnas:
                raise ValueError(
                    f'{self.ruta_tabla}: las columnas de la corrida '
                    f'{identificador} no coinciden con el encabezado de la tabla.')
            if identificador in self.hechas():
                raise ValueError(f'{identificador} ya esta en {self.ruta_tabla}.')
        with open(self.ruta_tabla, 'a', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=columnas)
            if nueva:
                w.writeheader()
            w.writerow(f)
            fh.flush()
            os.fsync(fh.fileno())
