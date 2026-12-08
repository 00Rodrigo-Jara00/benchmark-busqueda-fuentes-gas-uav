"""Red, buffer de repeticion y entrenador del DQN.

Fiel a Byun y Nam (2022), Tabla 1 y texto; los valores viven en el bloque
``parametros`` de la estrategia ``dqn`` en ``protocolo.yaml``:

* Red: 2 convolucionales (32, 32 filtros 3x3, stride 1, padding 1) y 2 densas
  (128 -> 8), ReLU. "Two convolutional layers and two fully connected layers".
* Replay de 10^6, gamma = 0,99, Adam (lr 1e-4), perdida Smooth-L1, un paso de
  aprendizaje cada 4 pasos del entorno, red objetivo copiada cada 100
  episodios, epsilon lineal de 1 a 0,01 hasta el episodio 10 000, 20 000
  episodios.

Decisiones propias (el articulo no las da, 2026-10-03):

1. **Bootstrap en el corte por tiempo.** ``truncado`` (agotar t_max) no es un
   estado terminal del problema sino un presupuesto: el objetivo TD sigue
   siendo ``r + gamma * max Q'(s')``. Solo ``terminado`` (llegar) anula el
   bootstrap. Tratar el corte como terminal ensenaria que los estados del
   final son malos por si mismos, y el estado no lleva el tiempo restante
   para distinguirlos (Pardo et al. 2018).
2. **Lote de 32**, el valor canonico de Mnih et al. (2015).
3. **Buffer compacto**: guarda las celdas y las rho de la historia (unos 42
   bytes por transicion) y rearma las imagenes al muestrear, con el mismo
   resultado bit a bit que :class:`~tesis_sim.dqn_entorno.ConstructorEstado`.
   Como imagenes, 10^6 transiciones ocuparian 50 GB.
4. **Adam eps = 1e-8**: el articulo escribe "10e-8"; se lee como la notacion
   habitual.
5. **Empieza a aprender apenas el buffer junta un lote.** El articulo no da un
   periodo de calentamiento; no se inventa uno.

Version 2
------------------------------------------------------------
El DQN de arriba, con la ec. 3, NO convergio: acampa en el pico de la pluma
. La version 2 cambia cuatro cosas, todas en el YAML:

* **1a, ``recompensa: v2``**: la ec. 3 sin el +rho (ver
  :func:`~tesis_sim.dqn_entorno.recompensa_v2`). Es lo que CAMBIA el
  incentivo.
* **1b, potencial** (Ng, Harada y Russell 1999): a cada recompensa se le suma
  ``F = gamma * Phi(s') - Phi(s)`` con ``Phi(s) = -k * d(p, s*) / Delta``
  (distancia a la fuente en celdas, ``k_potencial``). Conserva la politica
  optima de la recompensa a la que se suma, asi que SOLO no arregla nada
  (con la ec. 3, lo optimo seguiria siendo acampar): acelera aprender la de
  1a. Phi(s') = 0 cuando la transicion no tiene futuro (``fin``); en el corte
  por t_max con bootstrap, Phi(s') es el de la posicion final, como el resto
  del objetivo TD. La distancia sale del entorno, nunca del estado: la red no
  la ve.
* **2, Double DQN** (van Hasselt et al. 2016, ``double_dqn``): la accion del
  objetivo la elige la red en linea y la valora la red objetivo.
* **2, epsilon de 1 a 0,05 en 15 000 episodios.** La decision 2 tambien
  copiaba la red objetivo cada 1000 pasos del entorno (``objetivo_cada_pasos``)
  en vez de cada 100 episodios; con eso los valores Q DIVERGIERON y se volvio al
  valor del paper (2026-10-06). La copia por
  pasos sigue disponible.

Version 3
--------------------------------------------------------------
La v2 (con la copia cada 100 episodios) ya no diverge, pero sigue ACAMPANDO
en la pluma: -1 dentro contra -2 fuera es un bonus de +1 por paso. Una
ablacion 2x2 en el Mapa 1 mostro que ese bonus es lo que decide. La v3 cambia
dos valores del YAML: ``recompensa: v3`` (-2 dentro y fuera de la pluma, ver
:func:`~tesis_sim.dqn_entorno.recompensa_v3`) y ``k_potencial: 2``. Con k = 2,
acercarse una celda paga ~+2: compensa el -2 del paso.

:data:`VARIANTE_BYUN_NAM` devuelve los valores de la v1 y :data:`VARIANTE_V2`
los de la v2; con ellos el entrenamiento es el mismo de entonces (k = 0 no
suma nada).

Reproducibilidad: los pesos iniciales salen del flujo ``inicializacion`` de la
clave del episodio 0 y la exploracion y el muestreo del buffer, del flujo
``politica`` de cada episodio. Con ``torch.use_deterministic_algorithms`` la
misma semilla da los mismos pesos, y reanudar desde un punto de control da
exactamente lo mismo que no haberse detenido (lo fija un test).

Este modulo SI importa PyTorch. ``dqn_entorno`` no, a proposito.
"""
from __future__ import annotations

import copy
import os
from dataclasses import asdict, dataclass, fields
from typing import Callable, Dict, Optional, Sequence, Tuple

# cuBLAS solo es determinista con un espacio de trabajo fijo, y lo lee al crear
# su primer handle: hay que fijarlo antes de tocar la GPU.
os.environ.setdefault('CUBLAS_WORKSPACE_CONFIG', ':4096:8')

import numpy as np
import torch
from torch import nn

from .config import Protocolo
from .dqn_entorno import HISTORIA, ID_ESTRATEGIA, N_ACCIONES
from .semillas import ClaveCorrida, derivar

__all__ = [
    'CLAVES_EVALUACION',
    'BufferCompacto',
    'Entrenador',
    'HiperparametrosDQN',
    'RedQ',
    'VARIANTE_BYUN_NAM',
    'VARIANTE_V2',
    'armar_estados',
    'epsilon_del_episodio',
    'objetivo_td',
    'potencial',
    'termino_potencial',
    'valor_siguiente',
]


#: Claves del bloque ``parametros`` de ``dqn`` que no son del entrenamiento
#: sino de la evaluacion (las lee :class:`~tesis_sim.dqn_estrategia.EstrategiaDQN`).
CLAVES_EVALUACION = frozenset({'directorio_modelos'})

#: Cambios sobre el YAML que reproducen el DQN v1 (ec. 3 y DQN clasico),
#: el que se reporta en E7 como resultado negativo.
VARIANTE_BYUN_NAM = dict(recompensa='byun_nam', k_potencial=0.0,
                         double_dqn=False, objetivo_cada_pasos=0,
                         objetivo_cada_episodios=100, epsilon_final=0.01,
                         epsilon_episodios=10_000)

#: Cambios sobre el YAML que reproducen la v2 (con la copia cada 100
#: episodios): acampa en la pluma.
VARIANTE_V2 = dict(recompensa='v2', k_potencial=1.0)


@dataclass(frozen=True)
class HiperparametrosDQN:
    """Bloque ``parametros`` de la estrategia ``dqn`` (ver ``protocolo.yaml``)."""

    canales_conv: int = 32
    kernel: int = 3
    unidades_ocultas: int = 128
    capacidad_buffer: int = 1_000_000
    episodios: int = 20_000
    gamma: float = 0.99
    lr: float = 1e-4
    adam_eps: float = 1e-8
    aprender_cada_pasos: int = 4
    #: Copia de la red objetivo: cada N pasos del entorno O cada N episodios;
    #: exactamente uno de los dos es > 0.
    objetivo_cada_pasos: int = 0
    objetivo_cada_episodios: int = 100
    epsilon_inicial: float = 1.0
    epsilon_final: float = 0.05
    epsilon_episodios: int = 15_000
    tamano_lote: int = 32
    bootstrap_en_corte: bool = True
    recompensa: str = 'v3'
    k_potencial: float = 2.0
    double_dqn: bool = True

    def __post_init__(self):
        if (self.objetivo_cada_pasos > 0) == (self.objetivo_cada_episodios > 0):
            raise ValueError('la red objetivo se copia cada N pasos O cada N '
                             'episodios: exactamente uno de '
                             'objetivo_cada_pasos / objetivo_cada_episodios '
                             'debe ser > 0.')
        if self.k_potencial < 0:
            raise ValueError('k_potencial debe ser >= 0.')

    @classmethod
    def desde_protocolo(cls, protocolo: Protocolo,
                        **cambios) -> 'HiperparametrosDQN':
        """Lee el YAML. ``cambios`` sobrescribe valores (solo tests y humo)."""
        datos = {k: v for k, v in protocolo.estrategia(ID_ESTRATEGIA).params.items()
                 if k not in CLAVES_EVALUACION}
        nombres = {f.name for f in fields(cls)}
        faltan = nombres - set(datos)
        if faltan:
            raise KeyError(f'faltan parametros del dqn en protocolo.yaml: '
                           f'{sorted(faltan)}')
        sobran = set(datos) - nombres
        if sobran:
            raise KeyError(f'parametros del dqn desconocidos: {sorted(sobran)}')
        if set(cambios) - nombres:
            raise KeyError(f'parametros del dqn desconocidos: '
                           f'{sorted(set(cambios) - nombres)}')
        datos.update(cambios)
        tipos = {f.name: f.type for f in fields(cls)}
        conv = {'int': int, 'float': float, 'bool': bool, 'str': str}
        return cls(**{k: conv[tipos[k]](v) for k, v in datos.items()})


def epsilon_del_episodio(episodio: int, hp: HiperparametrosDQN) -> float:
    """Lineal de ``epsilon_inicial`` a ``epsilon_final`` en ``epsilon_episodios``
    episodios; despues, constante."""
    frac = min(1.0, episodio / hp.epsilon_episodios)
    return hp.epsilon_inicial + frac * (hp.epsilon_final - hp.epsilon_inicial)


class RedQ(nn.Module):
    """Tabla 1: conv(32, 3x3) - conv(32, 3x3) - densa(128) - densa(8), ReLU.

    Con padding 1 las convoluciones conservan el 30x30, asi que la primera
    densa recibe 32 * 30 * 30 = 28 800 entradas (~3,7 millones de pesos).
    """

    def __init__(self, forma_estado: Tuple[int, int, int],
                 n_acciones: int = N_ACCIONES, *, canales: int = 32,
                 kernel: int = 3, ocultas: int = 128):
        super().__init__()
        c, nx, ny = forma_estado
        pad = kernel // 2
        self.convs = nn.Sequential(
            nn.Conv2d(c, canales, kernel, stride=1, padding=pad), nn.ReLU(),
            nn.Conv2d(canales, canales, kernel, stride=1, padding=pad), nn.ReLU(),
        )
        self.densas = nn.Sequential(
            nn.Flatten(),
            nn.Linear(canales * nx * ny, ocultas), nn.ReLU(),
            nn.Linear(ocultas, n_acciones),
        )

    @classmethod
    def desde_hp(cls, forma_estado, hp: HiperparametrosDQN) -> 'RedQ':
        return cls(forma_estado, canales=hp.canales_conv, kernel=hp.kernel,
                   ocultas=hp.unidades_ocultas)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.densas(self.convs(x))


def objetivo_td(recompensa: torch.Tensor, q_siguiente_max: torch.Tensor,
                fin: torch.Tensor, gamma: float) -> torch.Tensor:
    """``r + gamma * max Q'(s')``, sin el segundo termino donde ``fin``.

    ``fin`` es "no hay futuro": verdadero al llegar, y al cortar por tiempo
    solo si ``bootstrap_en_corte`` es falso (ver :meth:`Entrenador._fin`).
    """
    return recompensa + gamma * (1.0 - fin.float()) * q_siguiente_max


def valor_siguiente(red: nn.Module, objetivo: nn.Module, s2: torch.Tensor,
                    double: bool) -> torch.Tensor:
    """El ``max Q'(s')`` del objetivo TD, sin gradiente.

    DQN clasico: ``max_a Q_objetivo(s', a)``. Double DQN (van Hasselt et al.
    2016): ``Q_objetivo(s', argmax_a Q_red(s', a))``; separar quien elige de
    quien valora corta la sobreestimacion del max sobre valores ruidosos.
    """
    with torch.no_grad():
        q_obj = objetivo(s2)
        if not double:
            return q_obj.max(dim=1).values
        a = red(s2).argmax(dim=1, keepdim=True)
        return q_obj.gather(1, a).squeeze(1)


def potencial(distancia_celdas: float, k: float) -> float:
    """Phi(s) = -k * d(p, s*) / Delta: mas alto cuanto mas cerca de la fuente."""
    return -k * float(distancia_celdas)


def termino_potencial(phi_s: float, phi_s2: float, gamma: float) -> float:
    """F = gamma * Phi(s') - Phi(s) (Ng, Harada y Russell 1999).

    A lo largo de un episodio, la suma descontada de F telescopa a
    ``gamma^T Phi(s_T) - Phi(s_0)``: no depende del camino, y por eso no
    cambia que politica es la optima.
    """
    return gamma * phi_s2 - phi_s


def armar_estados(mapa: torch.Tensor, celdas: torch.Tensor,
                  rhos: torch.Tensor) -> torch.Tensor:
    """Rearma un lote de estados ``(B, 1 + 2H, nx, ny)`` desde la forma compacta.

    Args:
        mapa: ``(nx, ny)`` float32, canal M (constante del mapa).
        celdas: ``(B, H, 2)`` enteros, de la mas reciente a la mas vieja.
        rhos: ``(B, H)`` float32, en el mismo orden.

    Mismos canales que :meth:`ConstructorEstado.tensor`, bit a bit. Se arma
    con un one-hot por COMPARACION (celda == indice) en vez de asignar por
    indices: es todo elementwise, determinista sin costo extra, y 3x mas
    rapido en la GPU que ``estado[b, k, i, j] = ...`` en modo determinista.
    ``rho * 1.0`` y ``rho * 0.0`` son exactos, asi que el resultado no cambia.
    """
    b, h, _ = celdas.shape
    nx, ny = mapa.shape
    plano = celdas[:, :, 0].long() * ny + celdas[:, :, 1].long()     # (B, H)
    indices = torch.arange(nx * ny, device=mapa.device)
    uno = (plano[:, :, None] == indices).to(torch.float32)          # (B, H, nx*ny)
    posiciones = uno.view(b, h, nx, ny)
    lecturas = (uno * rhos[:, :, None]).view(b, h, nx, ny)
    return torch.cat([mapa.expand(b, 1, nx, ny), posiciones, lecturas], dim=1)


class BufferCompacto:
    """Replay circular que guarda la historia, no las imagenes.

    Por transicion: celdas de s y s' (2 x H x 2 bytes), rho de s y s'
    (2 x H x 4 bytes), accion (1), recompensa (4) y fin (1): 42 bytes con
    H = 3, o 42 MB para 10^6 transiciones (contra 50 GB como imagenes).
    """

    def __init__(self, capacidad: int, historia: int = HISTORIA):
        self.capacidad = int(capacidad)
        self.historia = int(historia)
        self.celdas = np.zeros((self.capacidad, 2, historia, 2), dtype=np.uint8)
        self.rhos = np.zeros((self.capacidad, 2, historia), dtype=np.float32)
        self.accion = np.zeros(self.capacidad, dtype=np.uint8)
        self.recompensa = np.zeros(self.capacidad, dtype=np.float32)
        self.fin = np.zeros(self.capacidad, dtype=np.bool_)
        self._siguiente = 0
        self._n = 0

    def __len__(self) -> int:
        return self._n

    @property
    def bytes_por_transicion(self) -> int:
        return (self.celdas[0].nbytes + self.rhos[0].nbytes
                + self.accion[0].nbytes + self.recompensa[0].nbytes
                + self.fin[0].nbytes)

    def agregar(self, celdas_s: Sequence, rhos_s: Sequence, accion: int,
                recompensa: float, celdas_s2: Sequence, rhos_s2: Sequence,
                fin: bool) -> None:
        k = self._siguiente
        self.celdas[k, 0] = celdas_s
        self.celdas[k, 1] = celdas_s2
        self.rhos[k, 0] = rhos_s
        self.rhos[k, 1] = rhos_s2
        self.accion[k] = accion
        self.recompensa[k] = recompensa
        self.fin[k] = fin
        self._siguiente = (k + 1) % self.capacidad
        self._n = min(self._n + 1, self.capacidad)

    def muestrear(self, n: int, rng: np.random.Generator) -> np.ndarray:
        """Indices uniformes con reposicion (como Mnih et al. 2015)."""
        return rng.integers(0, self._n, size=n)

    def estado_guardable(self) -> Dict[str, np.ndarray]:
        return {'celdas': self.celdas[:self._n], 'rhos': self.rhos[:self._n],
                'accion': self.accion[:self._n],
                'recompensa': self.recompensa[:self._n],
                'fin': self.fin[:self._n],
                'puntero': np.array([self._siguiente, self._n])}

    def cargar(self, d: Dict[str, np.ndarray]) -> None:
        n = int(d['puntero'][1])
        for nombre in ('celdas', 'rhos', 'accion', 'recompensa', 'fin'):
            getattr(self, nombre)[:n] = d[nombre]
        self._siguiente, self._n = int(d['puntero'][0]), n


class Entrenador:
    """Bucle de entrenamiento del DQN sobre un :class:`EntornoDQN`.

    Args:
        env: el entorno (un modelo por mapa).
        hp: hiperparametros.
        semilla_maestra: la del protocolo.
        dispositivo: ``'cuda'`` para entrenar; los tests usan ``'cpu'``.
    """

    def __init__(self, env, hp: HiperparametrosDQN, semilla_maestra: int,
                 dispositivo: str = 'cpu'):
        torch.use_deterministic_algorithms(True)
        torch.backends.cudnn.benchmark = False
        if getattr(env, 'recompensa', None) != hp.recompensa:
            raise ValueError(f'el entorno usa la recompensa '
                             f'{getattr(env, "recompensa", None)!r} y los '
                             f'hiperparametros piden {hp.recompensa!r}.')
        self.env = env
        self.hp = hp
        self.maestra = int(semilla_maestra)
        self.dispositivo = torch.device(dispositivo)
        # Pesos iniciales: flujo 'inicializacion' del episodio 0.
        rng_init = derivar(self.maestra, self._clave(0)).rng('inicializacion')
        torch.manual_seed(int(rng_init.integers(0, 2**63 - 1)))
        self.red = RedQ.desde_hp(env.forma_estado, hp).to(self.dispositivo)
        self.objetivo = copy.deepcopy(self.red).eval()
        for p in self.objetivo.parameters():
            p.requires_grad_(False)
        self.optim = torch.optim.Adam(self.red.parameters(), lr=hp.lr,
                                      eps=hp.adam_eps)
        self.buffer = BufferCompacto(hp.capacidad_buffer,
                                     env.constructor.historia)
        self.mapa = torch.as_tensor(env.constructor.mapa,
                                    device=self.dispositivo)
        self.episodio = 0          # el proximo a jugar
        self.pasos_totales = 0
        self.aprendizajes = 0
        # No hace falta guardarlo en el punto de control: con copia por pasos
        # la proxima copia se deduce de pasos_totales, que si se guarda.
        self.copias_objetivo = 0

    def _clave(self, episodio: int) -> ClaveCorrida:
        return ClaveCorrida(ID_ESTRATEGIA, self.env.mapa_id,
                            self.env.nivel_ruido_idx, int(episodio),
                            fase='entrenamiento')

    def _fin(self, paso) -> bool:
        """Sin futuro para el objetivo TD (decision propia 1)."""
        return bool(paso.terminado or
                    (paso.truncado and not self.hp.bootstrap_en_corte))

    def elegir(self, estado: np.ndarray, epsilon: float,
               rng: np.random.Generator) -> int:
        """epsilon-greedy. Sortea SIEMPRE el uniforme, explore o no, para que
        la secuencia aleatoria no dependa de lo que valga Q."""
        if rng.random() < epsilon:
            return int(rng.integers(0, N_ACCIONES))
        with torch.no_grad():
            x = torch.as_tensor(estado, device=self.dispositivo)[None]
            return int(self.red(x).argmax(dim=1).item())

    def lote(self, idx: np.ndarray):
        """Tensores ``(s, a, r, s', fin)`` de las transiciones ``idx``."""
        b = self.buffer
        dev = self.dispositivo
        celdas = torch.as_tensor(b.celdas[idx], device=dev)   # (B, 2, H, 2)
        rhos = torch.as_tensor(b.rhos[idx], device=dev)       # (B, 2, H)
        # s y s' en una sola llamada: (2B, ...) y se parte.
        n = len(idx)
        ambos = armar_estados(self.mapa,
                              celdas.transpose(0, 1).reshape(2 * n, -1, 2),
                              rhos.transpose(0, 1).reshape(2 * n, -1))
        a = torch.as_tensor(b.accion[idx], device=dev).long()
        r = torch.as_tensor(b.recompensa[idx], device=dev)
        fin = torch.as_tensor(b.fin[idx], device=dev)
        return ambos[:n], a, r, ambos[n:], fin

    def aprender(self, rng: np.random.Generator) -> float:
        """Un paso de gradiente sobre un lote del buffer. Devuelve la perdida."""
        s, a, r, s2, fin = self.lote(
            self.buffer.muestrear(self.hp.tamano_lote, rng))
        q = self.red(s).gather(1, a[:, None]).squeeze(1)
        y = objetivo_td(r, valor_siguiente(self.red, self.objetivo, s2,
                                           self.hp.double_dqn),
                        fin, self.hp.gamma)
        perdida = nn.functional.smooth_l1_loss(q, y)
        self.optim.zero_grad(set_to_none=True)
        perdida.backward()
        self.optim.step()
        self.aprendizajes += 1
        return float(perdida.item())

    def jugar_episodio(self) -> Dict[str, object]:
        """Juega y aprende un episodio completo. Devuelve su fila de registro."""
        ep = self.episodio
        eps = epsilon_del_episodio(ep, self.hp)
        rng = derivar(self.maestra, self._clave(ep)).rng('politica')
        estado = self.env.reset(ep)
        cons = self.env.constructor
        con_potencial = self.hp.k_potencial > 0
        if con_potencial:
            phi = potencial(self.env.distancia_celdas, self.hp.k_potencial)
        retorno, retorno_potencial, perdidas, casos = 0.0, 0.0, [], {}
        while True:
            celdas_s, rhos_s = cons.celdas, cons.rhos
            a = self.elegir(estado, eps, rng)
            paso = self.env.step(a)
            fin = self._fin(paso)
            r = paso.recompensa
            if con_potencial:
                # Phi(s') = 0 sin futuro (Ng et al.: potencial nulo en el
                # terminal); si no, el de la posicion nueva.
                phi2 = (0.0 if fin else
                        potencial(self.env.distancia_celdas, self.hp.k_potencial))
                f = termino_potencial(phi, phi2, self.hp.gamma)
                r += f
                retorno_potencial += f
                phi = phi2
            self.buffer.agregar(celdas_s, rhos_s, a, r,
                                cons.celdas, cons.rhos, fin)
            self.pasos_totales += 1
            retorno += paso.recompensa
            caso = paso.info['caso']
            casos[caso] = casos.get(caso, 0) + 1
            if (self.pasos_totales % self.hp.aprender_cada_pasos == 0
                    and len(self.buffer) >= self.hp.tamano_lote):
                perdidas.append(self.aprender(rng))
            if (self.hp.objetivo_cada_pasos > 0 and
                    self.pasos_totales % self.hp.objetivo_cada_pasos == 0):
                self._copiar_objetivo()
            if paso.terminado or paso.truncado:
                break
            estado = paso.estado
        self.episodio += 1
        if (self.hp.objetivo_cada_episodios > 0 and
                self.episodio % self.hp.objetivo_cada_episodios == 0):
            self._copiar_objetivo()
        return {
            'episodio': ep,
            'pasos': int(paso.info['pasos']),
            't_sim': float(paso.info['t_sim']),
            # Suma de la recompensa del entorno (ec. 3 o v2), sin el potencial:
            # comparable entre versiones. El potencial va aparte.
            'retorno': retorno,
            'retorno_potencial': retorno_potencial,
            'llego': bool(paso.terminado),
            'epsilon': eps,
            'perdida_media': float(np.mean(perdidas)) if perdidas else float('nan'),
            'aprendizajes': len(perdidas),
            'choques': casos.get('A', 0),
            'vueltas_atras': casos.get('B', 0),
            'pasos_en_pluma': casos.get('pluma', 0),
            'falla_planta': str(paso.info.get('falla_planta', '')),
        }

    def _copiar_objetivo(self) -> None:
        self.objetivo.load_state_dict(self.red.state_dict())
        self.copias_objetivo += 1

    def entrenar(self, hasta_episodio: int,
                 al_terminar: Optional[Callable[[Dict[str, object]], None]] = None
                 ) -> None:
        """Juega episodios hasta que ``self.episodio == hasta_episodio``."""
        while self.episodio < hasta_episodio:
            fila = self.jugar_episodio()
            if al_terminar is not None:
                al_terminar(fila)

    # -- puntos de control --------------------------------------------------

    def guardar(self, ruta: str) -> None:
        """Todo lo necesario para reanudar EXACTO: pesos, Adam, buffer y
        contadores. La aleatoriedad es por episodio, no hay estado que guardar."""
        torch.save({
            'red': self.red.state_dict(),
            'objetivo': self.objetivo.state_dict(),
            'optim': self.optim.state_dict(),
            'buffer': self.buffer.estado_guardable(),
            'episodio': self.episodio,
            'pasos_totales': self.pasos_totales,
            'aprendizajes': self.aprendizajes,
            'hp': asdict(self.hp),
            'mapa_id': self.env.mapa_id,
        }, ruta)

    def guardar_modelo(self, ruta: str) -> None:
        """Lo que necesita la estrategia de evaluacion, y nada mas: los pesos
        (en CPU), la arquitectura, y las dos constantes del mapa con que se
        armo el estado al entrenar (C_pico y la ocupacion). Asi la evaluacion
        normaliza rho exactamente igual, y un modelo de otro mapa se rechaza."""
        cons = self.env.constructor
        torch.save({
            'red': {k: v.detach().cpu() for k, v in self.red.state_dict().items()},
            'forma_estado': tuple(self.env.forma_estado),
            'canales_conv': self.hp.canales_conv,
            'kernel': self.hp.kernel,
            'unidades_ocultas': self.hp.unidades_ocultas,
            'historia': cons.historia,
            'c_pico': cons.c_pico,
            'ocupada': np.asarray(cons.mapa > 0),
            'mapa_id': self.env.mapa_id,
            'episodios': self.episodio,
            # Solo informativo: la evaluacion no depende de la recompensa.
            'recompensa': self.hp.recompensa,
            'double_dqn': self.hp.double_dqn,
        }, ruta)

    def cargar(self, ruta: str) -> None:
        d = torch.load(ruta, map_location=self.dispositivo, weights_only=False)
        if d['hp'] != asdict(self.hp) or d['mapa_id'] != self.env.mapa_id:
            raise ValueError(f'{ruta}: el punto de control es de otro mapa o '
                             'de otros hiperparametros.')
        self.red.load_state_dict(d['red'])
        self.objetivo.load_state_dict(d['objetivo'])
        self.optim.load_state_dict(d['optim'])
        self.buffer.cargar(d['buffer'])
        self.episodio = int(d['episodio'])
        self.pasos_totales = int(d['pasos_totales'])
        self.aprendizajes = int(d['aprendizajes'])
