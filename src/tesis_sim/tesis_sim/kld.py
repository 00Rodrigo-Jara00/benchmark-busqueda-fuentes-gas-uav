"""KLD con clustering (Ercolani et al. 2022) adaptado a localizacion.

Fuentes primarias (``docs/referencias/``):

* Ercolani, Tang, Humne y Martinoli (2022): la estrategia. Es de MAPEO de gas,
  no de localizacion de fuente; la capa de dos fases (explorar / ir a s-sombrero)
  es una adaptacion propia.
* Reggente y Lilienthal (2010): el mapa Kernel DM+V/W (ecs. 1-12).

Cuatro piezas:

1. :class:`KernelDMVW` -- el mapa de concentracion (media, varianza,
   confianza), con el kernel gaussiano estirado a lo largo del viento.
2. :func:`kld_y_entropia` -- un histograma por celda, la KLD entre P y P + una
   muestra virtual en su media (Ercolani ec. 4) y la entropia (ec. 2).
3. :func:`kmeans_celdas` y :func:`tsp_camino_abierto` -- las zonas y su orden.
4. :class:`KLDClustering` -- la estrategia del Modulo 2.

Adaptaciones declaradas:

1. **2D**: el benchmark vuela a altura fija. Kernel bivariado; la restriccion
   de volumen constante de Reggente (ec. 9) pasa a AREA constante:
   ``a = sigma0 + gamma*|v|`` y ``b = sigma0**2 / a``.
2. **sigma0 y r_co en celdas** (1 y 3 celdas = 2 m y 6 m): la misma razon que
   el articulo (0,1 m y 0,3 m con celdas de 0,1 m en un tunel de viento).
3. **Viento medido** por el anemometro (``Observacion.viento``), no conocido
   a priori.
4. **Pesos con pico 1** (``exp(-q/2)`` sin la constante de normalizacion). Con
   area constante, ``|Sigma|`` es el mismo para toda muestra, asi que la
   constante se cancela en R/Omega y V/Omega y solo reescala sigma_Omega:
   ``sigma_omega2 = 1`` = "una muestra en el centro de la celda".
5. **Histogramas**: N_b = 10 bins sobre lecturas normalizadas por el minimo y
   el maximo vistos EN LA CORRIDA (sin informacion externa); prior uniforme de
   1 por bin + cada muestra cercana, contada con su peso de kernel; Q = P + 1
   muestra virtual en el bin de la media de P.
6. **K-Means sobre las celdas LIBRES**, K = 15, centroides iniciales al azar
   (flujo ``politica``). **TSP de camino abierto** (Held-Karp) entre
   centroides, desde la zona del despegue.
7. **Primera celda de cada zona por entropia/distancia** (r_H, ec. 3) y las
   siguientes por KLD maxima (ec. 5), siempre entre celdas libres NO visitadas
   de la zona. Empates de KLD (celdas sin muestras): la mas cercana.
8. **Salida anticipada** de una zona si t > 0,8 T_c y NINGUNA celda
   actualizada de la zona tiene gas (el articulo no da el umbral de
   proporcion). "Tiene gas" = media del mapa > fondo + 3 desviaciones de UNA
   lectura de fondo (el criterio 3 sigma de la polilla, sesgo de +0,4 sigma
   incluido).
9. **Dos fases** (version modificada del ``.md``): EXPLORAR hasta
   0,6 t_max -- las zonas se reparten ese tiempo, no t_max -- y despues EXPLOTAR
   hacia s-sombrero = celda actualizada de media maxima; irreversible. Si el
   recorrido de zonas termina antes, pasa a EXPLOTAR. Estando EN s-sombrero sin
   haber llegado a la fuente, oscila con la primera vecina libre (no hay
   accion "quedarse").
10. **Muestras en movimiento**: las ~15 muestras de un paso se ubican
    interpolando linealmente en el tiempo entre la posicion anterior y la
    actual (la observacion trae (t, z), no la posicion de cada muestra).
11. **Movimiento**: hacia el objetivo por la ruta mas corta de la grilla
    (``VistaMapa.ruta_mas_corta``); el objetivo se elige al llegar al anterior,
    como en el articulo ("sets as next goal").
"""
from __future__ import annotations

import math
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

from .entorno import Accion, Observacion
from .estrategia import Estrategia, VistaMapa

__all__ = [
    'KLDClustering',
    'KernelDMVW',
    'integrar_observacion',
    'kld_y_entropia',
    'kmeans_celdas',
    'tsp_camino_abierto',
]

EXPLORAR = 'explorar'
EXPLOTAR = 'explotar'


# ---------------------------------------------------------------------------
# 1. El mapa: Kernel DM+V/W (Reggente y Lilienthal 2010)
# ---------------------------------------------------------------------------

class KernelDMVW:
    """Mapa de media y varianza de la concentracion sobre la grilla (2D).

    Args:
        cx, cy: centros de las celdas, arreglos ``(nx, ny)`` en metros.
        sigma0: ancho del kernel sin viento (m).
        rco: radio de corte: una muestra no afecta celdas mas lejanas (m).
        gamma: estiramiento por el viento (s): ``a = sigma0 + gamma*|v|``.
        sigma_omega2: escala de la confianza, ec. 6 (en unidades de peso).
    """

    def __init__(self, cx: np.ndarray, cy: np.ndarray, *, sigma0: float,
                 rco: float, gamma: float, sigma_omega2: float = 1.0):
        self.cx = np.asarray(cx, dtype=float)
        self.cy = np.asarray(cy, dtype=float)
        self.forma = self.cx.shape
        self.sigma0 = float(sigma0)
        self.rco = float(rco)
        self.gamma = float(gamma)
        self.sigma_omega2 = float(sigma_omega2)
        self._x0 = float(self.cx[0, 0])
        self._y0 = float(self.cy[0, 0])
        self._dx = float(self.cx[1, 0] - self.cx[0, 0])
        self._dy = float(self.cy[0, 1] - self.cy[0, 0])
        n = self.cx.size
        self.omega = np.zeros(n)            # ec. 2
        self.R = np.zeros(n)                # ec. 3
        self.V = np.zeros(n)                # ec. 4
        self._suma_r = 0.0
        self._suma_tau = 0.0
        self.n = 0
        # Muestras en forma dispersa (celda plana, peso, indice de la
        # muestra), para rehacer los histogramas cuando cambia la escala.
        self._celdas: List[np.ndarray] = []
        self._pesos: List[np.ndarray] = []
        self._muestra: List[np.ndarray] = []
        self.r: List[float] = []

    # -- kernel ---------------------------------------------------------------

    def semiejes(self, vx: float, vy: float) -> Tuple[float, float]:
        """Ec. 10 y la version 2D de la ec. 11 (area constante)."""
        a = self.sigma0 + self.gamma * math.hypot(vx, vy)
        return a, self.sigma0 ** 2 / a

    def pesos(self, x: float, y: float, vx: float = 0.0, vy: float = 0.0
              ) -> Tuple[np.ndarray, np.ndarray]:
        """Celdas (indices planos) a <= r_co de (x, y) y su peso, con pico 1."""
        nx, ny = self.forma
        r_i = int(math.ceil(self.rco / abs(self._dx))) + 1
        r_j = int(math.ceil(self.rco / abs(self._dy))) + 1
        i0 = int(round((x - self._x0) / self._dx))
        j0 = int(round((y - self._y0) / self._dy))
        ii = np.arange(max(i0 - r_i, 0), min(i0 + r_i, nx - 1) + 1)
        jj = np.arange(max(j0 - r_j, 0), min(j0 + r_j, ny - 1) + 1)
        I, J = np.meshgrid(ii, jj, indexing='ij')
        dx = self.cx[I, J] - x
        dy = self.cy[I, J] - y
        dentro = dx * dx + dy * dy <= self.rco * self.rco
        a, b = self.semiejes(vx, vy)
        phi = math.atan2(vy, vx)
        c, s = math.cos(phi), math.sin(phi)
        u = c * dx + s * dy            # a lo largo del viento
        w = -s * dx + c * dy           # transversal
        q = (u / a) ** 2 + (w / b) ** 2
        peso = np.exp(-0.5 * q)
        planos = (I * ny + J)[dentro]
        return planos.astype(np.int64), peso[dentro]

    def celda_plana(self, x: float, y: float) -> int:
        nx, ny = self.forma
        i = min(max(int(round((x - self._x0) / self._dx)), 0), nx - 1)
        j = min(max(int(round((y - self._y0) / self._dy)), 0), ny - 1)
        return i * ny + j

    # -- integracion ----------------------------------------------------------

    def agregar(self, x: float, y: float, r: float, vx: float = 0.0,
                vy: float = 0.0) -> None:
        """Integra la lectura ``r`` tomada en (x, y) con viento (vx, vy)."""
        celdas, w = self.pesos(x, y, vx, vy)
        # tau_i = (r_i - r_k(i))^2 con la media ACTUAL de la celda de la
        # muestra (ec. 5): el mapa se construye en linea.
        tau = (r - float(self.media_plana()[self.celda_plana(x, y)])) ** 2
        self.omega[celdas] += w
        self.R[celdas] += w * r
        self.V[celdas] += w * tau
        self._suma_r += r
        self._suma_tau += tau
        self.n += 1
        self._celdas.append(celdas)
        self._pesos.append(w)
        self._muestra.append(np.full(celdas.size, self.n - 1, dtype=np.int64))
        self.r.append(float(r))

    def confianza_plana(self) -> np.ndarray:
        """Ec. 6."""
        return 1.0 - np.exp(-self.omega / self.sigma_omega2)

    def media_plana(self) -> np.ndarray:
        """Ec. 7: mezcla con la media global donde hay poca confianza."""
        if self.n == 0:
            return np.zeros(self.omega.size)
        r_bar = self._suma_r / self.n
        alfa = self.confianza_plana()
        local = np.divide(self.R, self.omega, out=np.full_like(self.R, r_bar),
                          where=self.omega > 0)
        return alfa * local + (1.0 - alfa) * r_bar

    def varianza_plana(self) -> np.ndarray:
        """Ec. 8."""
        if self.n == 0:
            return np.zeros(self.omega.size)
        v_tot = self._suma_tau / self.n
        alfa = self.confianza_plana()
        local = np.divide(self.V, self.omega, out=np.full_like(self.V, v_tot),
                          where=self.omega > 0)
        return alfa * local + (1.0 - alfa) * v_tot

    def actualizadas_plana(self) -> np.ndarray:
        """Celdas a las que llego al menos una muestra (Ercolani ec. 7)."""
        return self.omega > 0

    def media(self) -> np.ndarray:
        return self.media_plana().reshape(self.forma)

    def muestras_dispersas(self) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        if not self._celdas:
            vacio = np.zeros(0, dtype=np.int64)
            return vacio, np.zeros(0), vacio
        return (np.concatenate(self._celdas), np.concatenate(self._pesos),
                np.concatenate(self._muestra))


def integrar_observacion(kernel: KernelDMVW, obs: Observacion,
                         previa: Optional[Tuple[float, float, float]]
                         ) -> Tuple[float, float, float]:
    """Integra al mapa las muestras de un paso (adaptacion 10).

    Cada muestra ``(t, z)`` se ubica interpolando en el tiempo entre la
    posicion anterior (``previa`` = (t, x, y)) y la actual; todas con el viento
    medido al final del paso. Sin ``previa`` o sin muestras (la observacion
    del reset) integra la lectura puntual. Devuelve la nueva ``previa``. La
    usan la estrategia y ``scripts/calibrar_gamma_kld.py``, para que el mapa
    de la calibracion sea el mismo que el del vuelo.
    """
    if obs.viento is not None:
        vx = obs.viento.u * math.cos(obs.viento.direccion)
        vy = obs.viento.u * math.sin(obs.viento.direccion)
    else:
        vx = vy = 0.0
    x1, y1 = obs.posicion[0], obs.posicion[1]
    if previa is None or not obs.muestras:
        kernel.agregar(x1, y1, float(obs.lectura), vx, vy)
    else:
        t0, x0, y0 = previa
        dt = obs.t - t0
        for t, z in obs.muestras:
            f = min(max((t - t0) / dt, 0.0), 1.0) if dt > 0 else 1.0
            kernel.agregar(x0 + f * (x1 - x0), y0 + f * (y1 - y0),
                           float(z), vx, vy)
    return (obs.t, x1, y1)


# ---------------------------------------------------------------------------
# 2. Histogramas, KLD y entropia (Ercolani ecs. 2 y 4)
# ---------------------------------------------------------------------------

def kld_y_entropia(mapa: KernelDMVW, n_bins: int = 10
                   ) -> Tuple[np.ndarray, np.ndarray]:
    """KLD(P || Q) y H(P) por celda (planas), en bits.

    P = histograma de la celda: prior uniforme de 1 por bin + cada muestra
    cercana, contada con su peso de kernel, en el bin de su lectura
    normalizada. Q = P + una muestra virtual (peso 1) en el bin del valor
    esperado de P. La normalizacion es min-max de las lecturas de la corrida.
    """
    n_celdas = mapa.omega.size
    conteos = np.zeros((n_celdas, n_bins))
    celdas, pesos, muestra = mapa.muestras_dispersas()
    if mapa.n > 0:
        r = np.asarray(mapa.r)
        lo, hi = float(r.min()), float(r.max())
        rn = (r - lo) / (hi - lo) if hi > lo else np.zeros_like(r)
        bins = np.minimum((rn * n_bins).astype(np.int64), n_bins - 1)
        conteos = np.bincount(celdas * n_bins + bins[muestra], weights=pesos,
                              minlength=n_celdas * n_bins
                              ).reshape(n_celdas, n_bins)
    p = (1.0 + conteos) / (n_bins + conteos.sum(axis=1, keepdims=True))
    centros = (np.arange(n_bins) + 0.5) / n_bins
    mu = p @ centros
    bin_mu = np.minimum((mu * n_bins).astype(np.int64), n_bins - 1)
    conteos_q = conteos.copy()
    conteos_q[np.arange(n_celdas), bin_mu] += 1.0
    q = (1.0 + conteos_q) / (n_bins + conteos_q.sum(axis=1, keepdims=True))
    kld = np.sum(p * np.log2(p / q), axis=1)
    entropia = -np.sum(p * np.log2(p), axis=1)
    return kld, entropia


# ---------------------------------------------------------------------------
# 3. Zonas: K-Means y TSP de camino abierto
# ---------------------------------------------------------------------------

def kmeans_celdas(puntos: np.ndarray, k: int, rng: np.random.Generator,
                  max_iter: int = 300) -> Tuple[np.ndarray, np.ndarray]:
    """K-Means (L2) con centroides iniciales en k puntos al azar distintos.

    Itera hasta que los centroides no cambian (Ercolani §II-C). Devuelve
    ``(etiquetas, centroides)``. Una zona que se vacia conserva su centroide.
    """
    puntos = np.asarray(puntos, dtype=float)
    centroides = puntos[rng.choice(len(puntos), size=k, replace=False)].copy()
    etiquetas = np.zeros(len(puntos), dtype=np.int64)
    for _ in range(max_iter):
        d2 = ((puntos[:, None, :] - centroides[None, :, :]) ** 2).sum(axis=2)
        etiquetas = np.argmin(d2, axis=1)
        nuevos = centroides.copy()
        for c in range(k):
            miembros = puntos[etiquetas == c]
            if len(miembros):
                nuevos[c] = miembros.mean(axis=0)
        if np.array_equal(nuevos, centroides):
            break
        centroides = nuevos
    return etiquetas, centroides


def tsp_camino_abierto(dist: np.ndarray, inicio: int) -> List[int]:
    """Orden de visita de costo minimo que parte en ``inicio`` y pasa una vez
    por cada nodo, sin volver (Held-Karp, O(2^K K^2)). Empates: menor indice."""
    k = len(dist)
    if k == 1:
        return [inicio]
    n_mask = 1 << k
    costo = np.full((n_mask, k), np.inf)
    padre = np.full((n_mask, k), -1, dtype=np.int64)
    costo[1 << inicio, inicio] = 0.0
    nodos = np.arange(k)
    for mask in range(n_mask):
        if not (mask >> inicio) & 1:
            continue
        fila = costo[mask]
        if not np.isfinite(fila).any():
            continue
        # cand[j, n]: llegar a n desde j
        cand = fila[:, None] + dist
        mejor_j = np.argmin(cand, axis=0)
        mejor = cand[mejor_j, nodos]
        for n in range(k):
            if (mask >> n) & 1:
                continue
            nm = mask | (1 << n)
            if mejor[n] < costo[nm, n]:
                costo[nm, n] = mejor[n]
                padre[nm, n] = mejor_j[n]
    lleno = n_mask - 1
    fin = int(np.argmin(costo[lleno]))
    orden, mask = [fin], lleno
    while orden[-1] != inicio or mask != (1 << inicio):
        j = int(padre[mask, orden[-1]])
        mask ^= 1 << orden[-1]
        orden.append(j)
    return orden[::-1]


# ---------------------------------------------------------------------------
# 4. La estrategia
# ---------------------------------------------------------------------------

class KLDClustering(Estrategia):
    id = 'kld_clustering'
    usa_sensor = True

    def __init__(self, n_clusters: int = 15, sigma0_celdas: float = 1.0,
                 rco_celdas: float = 3.0, gamma: float = 0.0,
                 sigma_omega2: float = 1.0, n_bins: int = 10,
                 fraccion_exploracion: float = 0.6,
                 fraccion_salida: float = 0.8, k_umbral: float = 3.0):
        self.n_clusters = int(n_clusters)
        self.sigma0_celdas = float(sigma0_celdas)
        self.rco_celdas = float(rco_celdas)
        self.gamma = float(gamma)
        self.sigma_omega2 = float(sigma_omega2)
        self.n_bins = int(n_bins)
        self.fraccion_exploracion = float(fraccion_exploracion)
        self.fraccion_salida = float(fraccion_salida)
        self.k_umbral = float(k_umbral)

    # -- preparacion ------------------------------------------------------------

    def reiniciar(self, mapa: VistaMapa, rng: np.random.Generator) -> None:
        super().reiniciar(mapa, rng)
        if mapa.sensor is None or mapa.t_max is None:
            raise ValueError('el KLD necesita la ficha del sensor y t_max en '
                             'la VistaMapa.')
        dom = mapa.dominio
        nx, ny = mapa.n_celdas
        self.forma = (nx, ny)
        cx = np.zeros((nx, ny))
        cy = np.zeros((nx, ny))
        for i in range(nx):
            for j in range(ny):
                cx[i, j], cy[i, j] = dom.centro_celda(i, j)
        self.cx, self.cy = cx, cy
        self.kernel = KernelDMVW(cx, cy, sigma0=self.sigma0_celdas * dom.delta,
                                 rco=self.rco_celdas * dom.delta,
                                 gamma=self.gamma,
                                 sigma_omega2=self.sigma_omega2)
        self.umbral_gas = mapa.sensor.umbral_promedio(1, self.k_umbral)
        self.t_explorar = self.fraccion_exploracion * float(mapa.t_max)

        self.libres = [(i, j) for i in range(nx) for j in range(ny)
                       if mapa.celda_libre((i, j))]
        self._libre_plana = np.zeros(nx * ny, dtype=bool)
        for i, j in self.libres:
            self._libre_plana[i * ny + j] = True
        puntos = np.array([(cx[c], cy[c]) for c in self.libres])
        etiquetas, self.centroides = kmeans_celdas(puntos, self.n_clusters, rng)
        self.zona_de: Dict[Tuple[int, int], int] = {
            c: int(e) for c, e in zip(self.libres, etiquetas)}
        self.celdas_zona: List[List[Tuple[int, int]]] = [
            [c for c in self.libres if self.zona_de[c] == z]
            for z in range(self.n_clusters)]

        self.fase = EXPLORAR
        self.visitadas = set()
        self.ruta_zonas: List[int] = []
        #: Orden de las zonas que dio el TSP (diagnostico).
        self.centroides_orden: List[int] = []
        self.zona: Optional[int] = None
        self.objetivo: Optional[Tuple[int, int]] = None
        self.primera_de_zona = True
        self.t_ini_zona = 0.0
        self.T_zona = 0.0
        self._prev: Optional[Tuple[float, float, float]] = None   # (t, x, y)
        self._recorrido_planeado = False
        self.pasos_por_modo: Dict[str, int] = {}
        self.cambio_de_fase_t: Optional[float] = None

    # -- percepcion -------------------------------------------------------------

    def _integrar(self, obs: Observacion) -> None:
        self._prev = integrar_observacion(self.kernel, obs, self._prev)

    # -- zonas ------------------------------------------------------------------

    def _no_visitadas(self, zona: int) -> List[Tuple[int, int]]:
        return [c for c in self.celdas_zona[zona] if c not in self.visitadas]

    def _zona_tiene_gas(self, zona: int) -> bool:
        media = self.kernel.media()
        act = self.kernel.actualizadas_plana().reshape(self.forma)
        return any(act[c] and media[c] > self.umbral_gas
                   for c in self.celdas_zona[zona])

    def _entrar_a_siguiente_zona(self, t: float) -> bool:
        while self.ruta_zonas:
            z = self.ruta_zonas.pop(0)
            if self._no_visitadas(z):
                self.zona = z
                self.t_ini_zona = t
                restantes = 1 + len(self.ruta_zonas)
                self.T_zona = max(self.t_explorar - t, 0.0) / restantes
                self.primera_de_zona = True
                self.objetivo = None
                return True
        self.zona = None
        return False

    def _debe_salir_de_zona(self, t: float) -> bool:
        transcurrido = t - self.t_ini_zona
        if transcurrido >= self.T_zona:
            return True
        if not self._no_visitadas(self.zona):
            return True
        return (transcurrido > self.fraccion_salida * self.T_zona
                and not self._zona_tiene_gas(self.zona))

    def _elegir_objetivo(self, actual: Tuple[int, int]) -> Optional[Tuple[int, int]]:
        candidatas = [c for c in self._no_visitadas(self.zona) if c != actual]
        if not candidatas:
            return None
        kld, entropia = kld_y_entropia(self.kernel, self.n_bins)
        x0, y0 = self.cx[actual], self.cy[actual]
        ny = self.forma[1]
        mejor, clave_mejor = None, None
        for c in candidatas:
            d = math.hypot(self.cx[c] - x0, self.cy[c] - y0)
            k = c[0] * ny + c[1]
            if self.primera_de_zona:
                clave = (-(entropia[k] / d),)                 # r_H, ec. 3
            else:
                clave = (-kld[k], d)                          # r_KLD, ec. 5
            if clave_mejor is None or clave < clave_mejor:
                mejor, clave_mejor = c, clave
        self.primera_de_zona = False
        return mejor

    # -- decision ---------------------------------------------------------------

    def celda_estimada(self) -> Optional[Tuple[int, int]]:
        """s-sombrero: celda LIBRE actualizada de media maxima del mapa.

        Libre: el kernel tambien riega las celdas ocupadas, pero la fuente
        esta en Omega_free y hacia una celda ocupada no hay ruta.
        """
        act = self.kernel.actualizadas_plana() & self._libre_plana
        if not act.any():
            return None
        media = np.where(act, self.kernel.media_plana(), -np.inf)
        k = int(np.argmax(media))
        return divmod(k, self.forma[1])

    def estimar_fuente(self) -> Optional[Tuple[float, float]]:
        c = self.celda_estimada()
        if c is None:
            return None
        return (float(self.cx[c]), float(self.cy[c]))

    def _ir_a(self, actual, destino) -> Accion:
        return self.mapa.ruta_mas_corta(actual, destino)[0]

    def decidir(self, obs: Observacion) -> Accion:
        actual = tuple(obs.celda)
        t = float(obs.t)
        self._integrar(obs)
        self.visitadas.add(actual)

        if not self._recorrido_planeado:
            self._recorrido_planeado = True
            inicio = self.zona_de.get(actual)
            if inicio is None:  # pragma: no cover      # despegue sobre una celda no libre: la mas cercana
                inicio = int(np.argmin(((self.centroides
                                         - (self.cx[actual], self.cy[actual])) ** 2
                                        ).sum(axis=1)))
            d = np.linalg.norm(self.centroides[:, None] - self.centroides[None],
                               axis=2)
            self.ruta_zonas = tsp_camino_abierto(d, inicio)
            self.centroides_orden = list(self.ruta_zonas)
            self._entrar_a_siguiente_zona(t)

        if self.fase == EXPLORAR:
            if t >= self.t_explorar:
                self._pasar_a_explotar(t)
            else:
                while self.zona is not None and self._debe_salir_de_zona(t):
                    self._entrar_a_siguiente_zona(t)
                if self.zona is None:
                    self._pasar_a_explotar(t)
        if self.fase == EXPLORAR:
            if self.objetivo is None or self.objetivo == actual:
                self.objetivo = self._elegir_objetivo(actual)
            while self.objetivo is None:
                if not self._entrar_a_siguiente_zona(t):
                    self._pasar_a_explotar(t)
                    break
                self.objetivo = self._elegir_objetivo(actual)
        if self.fase == EXPLORAR:
            self._contar('explorar')
            return self._ir_a(actual, self.objetivo)

        self._contar('explotar')
        destino = self.celda_estimada()
        if destino is None or destino == actual:
            return self.mapa.vecinas_libres(actual)[0]
        return self._ir_a(actual, destino)

    def _pasar_a_explotar(self, t: float) -> None:
        self.fase = EXPLOTAR
        self.cambio_de_fase_t = t
        self.zona = None
        self.ruta_zonas = []

    def _contar(self, modo: str) -> None:
        self.pasos_por_modo[modo] = self.pasos_por_modo.get(modo, 0) + 1

    def estado_modelo(self) -> object:
        """El mapa y las muestras: crece con la corrida (memoria del KLD)."""
        celdas, pesos, muestra = self.kernel.muestras_dispersas()
        return {'omega': self.kernel.omega, 'R': self.kernel.R,
                'V': self.kernel.V, 'r': np.asarray(self.kernel.r),
                'celdas': celdas, 'pesos': pesos, 'muestra': muestra}
