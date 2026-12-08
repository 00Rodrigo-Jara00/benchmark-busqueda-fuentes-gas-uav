"""Gestion determinista de semillas del benchmark.

La propuesta compromete (seccion 4.4) que "para cada ejecucion se utilizara una
semilla aleatoria documentada que determine de forma reproducible la posicion
inicial del UAV, la posicion de la fuente contaminante y las perturbaciones
estocasticas del viento", y que el conjunto de semillas se publique junto al
codigo. Este modulo implementa esa derivacion.

Decision de diseño central: comparacion pareada
-----------------------------------------------
Las semillas se derivan en dos familias INDEPENDIENTES:

* **Escenario** -- `f(maestra, fase, mapa, nivel_ruido, repeticion)`. Fija la
  instancia del problema: pose inicial del UAV, posicion de la fuente `s*`,
  perturbaciones del viento y realizacion del ruido del sensor. **No depende de
  la estrategia**, de modo que las seis estrategias evaluadas enfrentan
  exactamente la misma instancia en la misma repeticion.

* **Algoritmo** -- `f(maestra, fase, estrategia, mapa, nivel_ruido, repeticion)`.
  Alimenta unicamente la estocasticidad interna del metodo (random walk,
  exploracion epsilon-greedy del DQN, desempates del KLD).

Esto no es un detalle de implementacion. El Modulo 4 aplica **Wilcoxon
pareado**, y el pareo solo esta bien especificado si la observacion `i` de cada
algoritmo proviene de la misma instancia de escenario. Si el escenario se
re-sorteara por estrategia, las muestras dejarian de ser pareadas y el test
seria invalido.

Reproducibilidad de la derivacion
---------------------------------
Se usa `numpy.random.SeedSequence`, que garantiza flujos estadisticamente
independientes a partir de una clave estructurada, y es estable entre procesos,
maquinas y versiones de NumPy. Los identificadores de texto (nombre de
estrategia, nombre de flujo) se convierten a entero con BLAKE2b y **no** con
`hash()`, que en Python 3 esta aleatorizado por proceso y por tanto no es
reproducible entre ejecuciones.
"""

from __future__ import annotations

import hashlib
from dataclasses import dataclass
from typing import Dict, Iterable, Mapping, Sequence, Tuple

import numpy as np

__all__ = [
    'FASES',
    'FLUJOS_ESCENARIO',
    'FLUJOS_ALGORITMO',
    'ClaveCorrida',
    'SemillasCorrida',
    'derivar',
    'etiqueta_a_entero',
    'tabla_de_semillas',
]


# Etiquetas de dominio que separan las dos familias de semillas. Su unico
# proposito es garantizar que la familia de escenario y la de algoritmo nunca
# colisionen aunque el resto de la clave coincida.
_DOMINIO_ESCENARIO = 1
_DOMINIO_ALGORITMO = 2

#: ``entrenamiento`` es la del DQN: sus episodios sortean fuentes,
#: vientos y ruido de la misma distribucion que las corridas de evaluacion,
#: pero con semillas DISJUNTAS, para que la red nunca vea durante el
#: entrenamiento una instancia con la que despues se la evalua. Va al final:
#: el indice de cada fase entra en la semilla, y asi las de ``piloto`` y
#: ``formal`` no cambian.
FASES: Tuple[str, ...] = ('piloto', 'formal', 'entrenamiento')

#: Flujos aleatorios que definen la instancia del problema. Identicos para
#: todas las estrategias en una misma (fase, mapa, nivel_ruido, repeticion).
FLUJOS_ESCENARIO: Tuple[str, ...] = (
    'pose_inicial',   # posicion de spawn del UAV dentro de Omega_free
    'fuente',         # posicion de la fuente contaminante s*
    'viento',         # perturbaciones estocasticas del viento
    'sensor',         # realizacion del ruido eps_t ~ N(0, sigma_n^2)
)

#: Flujos aleatorios internos de cada estrategia.
FLUJOS_ALGORITMO: Tuple[str, ...] = (
    'politica',       # random walk, epsilon-greedy, desempates
    'inicializacion',  # p. ej. pesos iniciales de la red del DQN
)


def etiqueta_a_entero(etiqueta: str) -> int:
    """Convierte una etiqueta de texto en un entero estable de 64 bits.

    Se usa BLAKE2b en vez de :func:`hash` porque el hash de cadenas de Python
    esta aleatorizado por proceso (``PYTHONHASHSEED``): usarlo haria que las
    semillas cambiaran entre ejecuciones y romperia la reproducibilidad que el
    benchmark promete.
    """
    digest = hashlib.blake2b(etiqueta.encode('utf-8'), digest_size=8).digest()
    return int.from_bytes(digest, byteorder='big')


@dataclass(frozen=True)
class ClaveCorrida:
    """Identifica univocamente una corrida dentro de la matriz experimental."""

    estrategia: str
    mapa_id: int
    nivel_ruido_idx: int
    repeticion: int
    fase: str = 'formal'

    def __post_init__(self) -> None:
        if self.fase not in FASES:
            raise ValueError(
                f'fase invalida: {self.fase!r} (esperado uno de {FASES})')
        if self.mapa_id < 1:
            raise ValueError(f'mapa_id debe ser >= 1, se recibio {self.mapa_id}')
        if self.nivel_ruido_idx < 0:
            raise ValueError(
                f'nivel_ruido_idx debe ser >= 0, se recibio {self.nivel_ruido_idx}')
        if self.repeticion < 0:
            raise ValueError(
                f'repeticion debe ser >= 0, se recibio {self.repeticion}')

    @property
    def identificador(self) -> str:
        """Nombre canonico de la corrida, usable como nombre de archivo."""
        return (f'{self.fase}__mapa{self.mapa_id}'
                f'__ruido{self.nivel_ruido_idx}'
                f'__{self.estrategia}'
                f'__rep{self.repeticion:03d}')


@dataclass(frozen=True)
class SemillasCorrida:
    """Semillas derivadas para una corrida concreta.

    Expone generadores ya construidos por flujo y, ademas, la entropia efectiva
    de cada familia en hexadecimal, que es el valor que se documenta y publica
    junto a los resultados.
    """

    clave: ClaveCorrida
    _escenario: 'np.random.SeedSequence'
    _algoritmo: 'np.random.SeedSequence'
    _rngs: Mapping[str, 'np.random.Generator']

    def rng(self, flujo: str) -> 'np.random.Generator':
        """Devuelve el generador independiente asociado a ``flujo``."""
        try:
            return self._rngs[flujo]
        except KeyError:
            disponibles = ', '.join(sorted(self._rngs))
            raise KeyError(
                f'flujo desconocido: {flujo!r}. Disponibles: {disponibles}'
            ) from None

    @property
    def flujos(self) -> Tuple[str, ...]:
        return tuple(self._rngs)

    def entropia_documentada(self) -> Dict[str, str]:
        """Semillas efectivas en hex, para publicar junto a los resultados.

        Reproducir una corrida exacta solo requiere la semilla maestra y la
        clave; estos valores permiten ademas verificar a posteriori que una
        replicacion partio del mismo estado.
        """
        def _hex(ss: 'np.random.SeedSequence') -> str:
            estado = ss.generate_state(4, dtype=np.uint32)
            return ''.join(f'{int(x):08x}' for x in estado)

        return {
            'escenario': _hex(self._escenario),
            'algoritmo': _hex(self._algoritmo),
        }

    def como_registro(self) -> Dict[str, object]:
        """Fila plana lista para volcar al log de la corrida."""
        entropia = self.entropia_documentada()
        return {
            'identificador': self.clave.identificador,
            'fase': self.clave.fase,
            'mapa_id': self.clave.mapa_id,
            'nivel_ruido_idx': self.clave.nivel_ruido_idx,
            'estrategia': self.clave.estrategia,
            'repeticion': self.clave.repeticion,
            'semilla_escenario': entropia['escenario'],
            'semilla_algoritmo': entropia['algoritmo'],
        }


def _seed_sequence(maestra: int, spawn_key: Sequence[int]) -> 'np.random.SeedSequence':
    return np.random.SeedSequence(entropy=maestra, spawn_key=tuple(spawn_key))


def derivar(maestra: int, clave: ClaveCorrida) -> SemillasCorrida:
    """Deriva todas las semillas de una corrida a partir de la semilla maestra.

    La derivacion es puramente funcional: la misma ``maestra`` y la misma
    ``clave`` producen siempre exactamente los mismos generadores, en cualquier
    maquina y en cualquier orden de ejecucion. No hay estado global ni
    dependencia del orden en que se recorra la matriz experimental, lo que
    permite re-ejecutar una unica corrida fallida sin alterar las demas.
    """
    fase_idx = FASES.index(clave.fase)

    # La clave de escenario deliberadamente NO incluye la estrategia: es lo que
    # hace que las seis estrategias compartan instancia y el Wilcoxon pareado
    # sea valido.
    ss_escenario = _seed_sequence(maestra, (
        _DOMINIO_ESCENARIO,
        fase_idx,
        clave.mapa_id,
        clave.nivel_ruido_idx,
        clave.repeticion,
    ))

    ss_algoritmo = _seed_sequence(maestra, (
        _DOMINIO_ALGORITMO,
        fase_idx,
        etiqueta_a_entero(clave.estrategia),
        clave.mapa_id,
        clave.nivel_ruido_idx,
        clave.repeticion,
    ))

    rngs: Dict[str, 'np.random.Generator'] = {}
    for flujo in FLUJOS_ESCENARIO:
        hijo = _seed_sequence(
            maestra,
            tuple(ss_escenario.spawn_key) + (etiqueta_a_entero(flujo),))
        rngs[flujo] = np.random.default_rng(hijo)
    for flujo in FLUJOS_ALGORITMO:
        hijo = _seed_sequence(
            maestra,
            tuple(ss_algoritmo.spawn_key) + (etiqueta_a_entero(flujo),))
        rngs[flujo] = np.random.default_rng(hijo)

    return SemillasCorrida(
        clave=clave,
        _escenario=ss_escenario,
        _algoritmo=ss_algoritmo,
        _rngs=rngs,
    )


def tabla_de_semillas(
    maestra: int,
    estrategias: Iterable[str],
    mapas: Iterable[int],
    niveles_ruido: Iterable[int],
    repeticiones: int,
    fase: str = 'formal',
) -> list:
    """Genera la tabla completa de semillas de una fase experimental.

    Es el artefacto que la propuesta compromete a publicar junto al codigo,
    para que los resultados sean "exactamente replicables".
    """
    filas = []
    for mapa_id in mapas:
        for nivel in niveles_ruido:
            for estrategia in estrategias:
                for rep in range(repeticiones):
                    clave = ClaveCorrida(
                        estrategia=estrategia,
                        mapa_id=mapa_id,
                        nivel_ruido_idx=nivel,
                        repeticion=rep,
                        fase=fase,
                    )
                    filas.append(derivar(maestra, clave).como_registro())
    return filas
