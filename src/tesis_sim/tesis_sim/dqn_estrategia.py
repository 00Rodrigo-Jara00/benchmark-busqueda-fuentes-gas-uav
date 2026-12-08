"""Estrategia DQN: el agente entrenado, volando dentro del benchmark.

Cumple el contrato del Modulo 2 (:class:`~tesis_sim.estrategia.Estrategia`)
igual que la polilla y los baselines, asi que corre con el mismo
``correr_episodio`` sobre Gazebo y se mide con las mismas metricas.

Que hace en cada paso: arma el estado ``(M, P, C)`` con
:class:`~tesis_sim.dqn_entorno.ConstructorEstado` (la MISMA clase que lo armo
durante el entrenamiento) y elige la accion de mayor Q. Fiel a Byun y Nam
(2022), ec. 5: la politica de uso es **determinista**, sin exploracion
(epsilon = 0). Empates: la de menor indice (``argmax``).

Decisiones de la evaluacion:

1. **Un modelo por mapa**: carga ``<directorio_modelos>/mapa_N/modelo_final.pt``
   segun ``VistaMapa.mapa_id``.
2. **C_pico y la ocupacion vienen DENTRO del modelo**, no se recalculan: el
   estado se normaliza exactamente como al entrenar, y si la ocupacion del
   modelo no coincide con la del mapa (modelo equivocado) se rechaza.
3. **CPU y un solo hilo**: todas las estrategias se evaluan en CPU (por la
   metrica de memoria), y con un hilo el ms/paso es comparable con el de las
   demas, que son Python de un hilo. Ademas, la inferencia en CPU con un hilo
   es determinista, lo que exige la medicion de memoria por reproduccion.
4. **No estima la fuente**: ``estimar_fuente() = None``, asi que la regla del
   benchmark usa la posicion final como s-sombrero (como los baselines).
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch

from .dqn_entorno import ConstructorEstado, ID_ESTRATEGIA
from .dqn_red import CLAVES_EVALUACION, HiperparametrosDQN, RedQ
from .entorno import Accion, Observacion
from .estrategia import Estrategia, VistaMapa

__all__ = ['EstrategiaDQN', 'ruta_modelo']


def ruta_modelo(directorio: str, mapa_id: int) -> Path:
    base = Path(os.path.expanduser(directorio))
    return base / f'mapa_{int(mapa_id)}' / 'modelo_final.pt'


class EstrategiaDQN(Estrategia):
    id = ID_ESTRATEGIA
    usa_sensor = True

    def __init__(self, directorio_modelos: str = 'resultados/dqn',
                 **hiperparametros):
        # El bloque del YAML trae tambien los hiperparametros del
        # entrenamiento: se aceptan (crear_estrategia los pasa todos) pero
        # la arquitectura que manda es la guardada en el modelo.
        nombres = set(HiperparametrosDQN.__dataclass_fields__) | CLAVES_EVALUACION
        desconocidos = set(hiperparametros) - nombres
        if desconocidos:
            raise TypeError(f'parametros del dqn desconocidos: '
                            f'{sorted(desconocidos)}')
        self.directorio_modelos = str(directorio_modelos)
        self.red: Optional[RedQ] = None
        self.constructor: Optional[ConstructorEstado] = None
        self._mapa_cargado: Optional[int] = None
        self._primer_paso = True

    def reiniciar(self, mapa: VistaMapa, rng: np.random.Generator) -> None:
        super().reiniciar(mapa, rng)
        if mapa.mapa_id is None:
            raise ValueError('el DQN necesita VistaMapa.mapa_id para elegir '
                             'su modelo (uno por mapa).')
        if self._mapa_cargado != mapa.mapa_id:
            self._cargar(mapa)
        self.constructor = ConstructorEstado(mapa.ocupada, self._c_pico,
                                             self._historia)
        self._primer_paso = True

    def _cargar(self, mapa: VistaMapa) -> None:
        ruta = ruta_modelo(self.directorio_modelos, mapa.mapa_id)
        if not ruta.exists():
            raise FileNotFoundError(
                f'no hay modelo entrenado para el mapa {mapa.mapa_id}: {ruta} '
                f'(entrenarlo con scripts/entrenar_dqn.py --mapa '
                f'{mapa.mapa_id}; directorio de trabajo: {os.getcwd()})')
        d = torch.load(ruta, map_location='cpu', weights_only=False)
        if d['mapa_id'] != mapa.mapa_id or not np.array_equal(
                d['ocupada'], np.asarray(mapa.ocupada, dtype=bool)):
            raise ValueError(f'{ruta}: el modelo es del mapa {d["mapa_id"]} '
                             f'y no coincide con la ocupacion del mapa '
                             f'{mapa.mapa_id}.')
        torch.set_num_threads(1)
        red = RedQ(tuple(d['forma_estado']), canales=d['canales_conv'],
                   kernel=d['kernel'], ocultas=d['unidades_ocultas'])
        red.load_state_dict(d['red'])
        self.red = red.eval()
        for p in self.red.parameters():
            p.requires_grad_(False)
        self._c_pico = float(d['c_pico'])
        self._historia = int(d['historia'])
        self._mapa_cargado = mapa.mapa_id

    def q_valores(self, obs: Observacion) -> np.ndarray:
        """Suma ``obs`` a la historia y devuelve los 8 valores Q del estado."""
        if self._primer_paso:
            self.constructor.reiniciar(obs)
            self._primer_paso = False
        else:
            self.constructor.agregar(obs)
        with torch.no_grad():
            x = torch.from_numpy(self.constructor.tensor())[None]
            return self.red(x)[0].numpy()

    def decidir(self, obs: Observacion) -> Accion:
        return Accion(int(np.argmax(self.q_valores(obs))))

    def estado_modelo(self) -> Optional[Dict[str, np.ndarray]]:
        """Los pesos de la red: base de la metrica de tamano del modelo."""
        if self.red is None:
            return None
        return {k: v.numpy() for k, v in self.red.state_dict().items()}
