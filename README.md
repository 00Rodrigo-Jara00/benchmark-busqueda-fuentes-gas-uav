# Benchmark de búsqueda activa de fuentes de gas con UAV simulados

[![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.24987574.svg)](https://doi.org/10.5281/zenodo.24987574)

Código, configuración y registros de entrenamiento del benchmark
computacional reproducible descrito en la tesis *«Benchmark computacional
reproducible para algoritmos de búsqueda activa bajo incertidumbre en UAV
simulados»* (Magíster en Ciencias de la Computación, Universidad del Bío-Bío).

El benchmark compara seis estrategias de búsqueda (tres de referencia,
que son cobertura sistemática, trayectoria predefinida y búsqueda aleatoria,
y tres adaptativas, que son seguimiento de pluma bio-inspirado, KLD con
clustering y un DQN) en tres mapas de
complejidad creciente, con un UAV simulado en Gazebo y ROS 2, ruido de
medición en tres niveles y efecto downwash.

*English summary.* This repository contains the code, configuration files
and training logs of a reproducible computational benchmark for active
gas-source search strategies with simulated UAVs (ROS 2 Humble and Gazebo
Fortress). Six strategies are compared on three maps under three
measurement-noise levels, with and without rotor downwash. Every run is
deterministic: with a fresh Gazebo server per run, a run can be replayed
bit for bit. Model weights and the raw time series of every run are
distributed as a release asset. Comments and documentation are in Spanish.

## Contenido

```
src/tesis_sim/          paquete ROS 2 (Python): entorno, dispersión, estrategias,
                        DQN, runner de experimentos, análisis estadístico y tests
  config/               entorno_comun.yaml, protocolo.yaml, mapa_{1,2,3}.yaml
  test/                 752 tests (pytest)
src/tesis_worlds/       paquete ROS 2 (CMake): mundos SDF generados, modelo del
                        UAV X3, plugins de Gazebo y texturas del humo
scripts/                ejecución de experimentos, entrenamiento, verificación,
                        análisis y figuras
docs/plan_analisis_e7.md   plan de análisis registrado antes de calcular,
                           con sus enmiendas fechadas
resultados/dqn*/        registros de entrenamiento de las cuatro versiones del DQN
```

## Requisitos

- Ubuntu 22.04, Python 3.10.12
- ROS 2 Humble y Gazebo Fortress (Gazebo Sim 6.18.0) con `ros_gz`
- Las dependencias de Python de `requirements.txt` (NumPy 1.21.5,
  SciPy 1.8.0, Matplotlib 3.5.1, PyYAML 5.4.1, pytest 6.2.5,
  PyTorch 2.5.1)

Los resultados de la tesis se obtuvieron en un equipo con una RTX 3060 Ti.
La evaluación usa solo la CPU, con un hilo. La GPU solo acelera el
entrenamiento del DQN.

## Instalación

```bash
source /opt/ros/humble/setup.bash
python3 -m venv --system-site-packages ~/venvs/tesis
source ~/venvs/tesis/bin/activate
pip install -r requirements.txt
colcon build
source install/setup.bash
```

Los scripts `.sh` cargan ese entorno virtual. Si está en otra ruta, se indica
con la variable `VENV_TESIS`.

## Pruebas

```bash
cd src/tesis_sim
python3 -m pytest -q
```

Las pruebas del análisis usan los modelos del DQN y la potencia registrada
(`resultados/e7_potencia`), que vienen en el archivo del *release*. Sin esos
datos, una prueba falla y otras se omiten.

## Datos y modelos

Los modelos entrenados del DQN (`resultados/dqn_v3/mapa_N/modelo_final.pt`)
y las series de cada corrida se publican como archivo del *release*
`v1.0-tesis`, archivado en Zenodo
([doi:10.5281/zenodo.24987574](https://doi.org/10.5281/zenodo.24987574)):

| Carpeta | Contenido | Tamaño |
|---|---|---|
| `resultados/dqn_v3/` | modelos finales del DQN, uno por mapa | 45 MB |
| `resultados/e6/piloto/` | fase piloto: tabla, series y manifiesto | 20 MB |
| `resultados/e6/formal/` | fase formal (1080 corridas) | 115 MB |
| `resultados/e7_sin_corte/` | experimento adicional sin corte en δ | 115 MB |
| `resultados/e7_downwash_niveles/` | experimento adicional de downwash por nivel | 47 MB |
| `resultados/e7_analisis_real/` | análisis confirmatorio (informe, resultados y metadatos) | < 1 MB |
| `resultados/e7_potencia/` | potencia del diseño, calculada antes de la corrida real | < 1 MB |
| `resultados/e7_verificacion_statsmodels/` | verificación cruzada contra statsmodels | 1 MB |
| `resultados/e7_figuras/` | figuras del análisis | < 1 MB |

El archivo se descomprime en la raíz del repositorio.

## Reproducción

**Una corrida.** Con un servidor de Gazebo nuevo y pausado por corrida, el
lazo es determinista bit a bit:

```bash
scripts/e6.sh --fase piloto --reps 1 --salida resultados/e6_prueba
```

**Repetición 0 de la fase formal**, comparada con la guardada (series `.npz`
bit a bit y la tabla salvo las columnas que dependen del reloj o de la
máquina):

```bash
scripts/e6.sh --fase formal --reps 1 --salida resultados/e6_repro
python3 scripts/comparar_repro_e6.py .
```

**Sin Gazebo**, a partir de las series guardadas:
`scripts/reproducir_desde_series.py` reconstruye las observaciones de una
corrida formal y exige que la estrategia tome las mismas acciones.

**Análisis estadístico** según el plan registrado:

```bash
python3 scripts/analisis_e7.py            # ensayo en seco con datos sintéticos
python3 scripts/figuras_e7.py
```

## Versiones y huellas de la configuración

El manifiesto de cada fase registra el SHA-256 de los archivos de
configuración y de los modelos. Por eso los YAML no se editan, ni siquiera
sus comentarios.

- La etiqueta `fase-formal` contiene el código y la configuración con que se
  ejecutó la fase formal.
- La etiqueta `v1.0-tesis` contiene el estado final, con el que se
  ejecutaron los experimentos adicionales.

| Archivo | Fase formal | Experimentos adicionales |
|---|---|---|
| `protocolo.yaml` | `befd171b` | `befd171b` |
| `entorno_comun.yaml` | `ef4786aa` | `8a402a33` |
| `mapa_1.yaml` | `0b27670a` | `0b27670a` |
| `mapa_2.yaml` | `fe6b6576` | `beeec33d` |
| `mapa_3.yaml` | `deded979` | `deded979` |
| Modelos DQN (mapas 1, 2, 3) | `ba8fae27`, `f2445050`, `a300df4e` | iguales |

```bash
sha256sum src/tesis_sim/config/*.yaml resultados/dqn_v3/mapa_*/modelo_final.pt
```

## Nota sobre el historial

Este repositorio es una versión pública del repositorio de desarrollo, con
historial nuevo. Los commits que registran los manifiestos y metadatos de
los resultados corresponden a ese repositorio de desarrollo. Se editaron comentarios y textos de ayuda del código para
quitar referencias a notas internas de trabajo. La lógica es la misma
(mismo árbol sintáctico, salvo rutas y mensajes). Los comentarios de los
archivos YAML se conservan tal cual por las huellas anteriores. Cuando
mencionan una «sesión» o la «bitácora», se refieren a esas notas internas,
que no se publican.

## Cita

Código y datos de la versión `v1.0-tesis`, archivados en Zenodo:
[doi:10.5281/zenodo.24987574](https://doi.org/10.5281/zenodo.24987574).
Los metadatos completos están en `CITATION.cff`.

## Licencia

Apache 2.0. Ver `LICENSE`, salvo el modelo del UAV indicado abajo.

## Atribución

`src/tesis_worlds/models/X3_tesis/` es una copia local del modelo
[X3 UAV](https://app.gazebosim.org/OpenRobotics/fuel/models/X3%20UAV)
(versión 6) de OpenRobotics, autores Carlos Agüero y Cole Biesemeyer,
distribuido bajo la licencia
[Creative Commons Attribution 4.0 International](https://creativecommons.org/licenses/by/4.0/).
Cambios respecto del original: las rutas de las mallas apuntan a la copia
local y se agregó `<enable_wind>` al fuselaje (`base_link`). Las mallas,
masas e inercias no se modificaron.
