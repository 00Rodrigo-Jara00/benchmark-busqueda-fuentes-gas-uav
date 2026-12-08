#!/bin/bash
# Lanza los TRES entrenamientos del DQN en paralelo, en segundo plano
#. Cada uno escribe en <salida>/mapa_N/ y su salida en
# <salida>/mapa_N.log. Reanudable: volver a correrlo sigue desde el
# ultimo punto de control (cada 250 episodios) con el mismo resultado.
#
# Uso:
#   scripts/entrenar_dqn_todos.sh                         # v3 (el YAML) -> resultados/dqn_v3
#   scripts/entrenar_dqn_todos.sh resultados/dqn_v2 v2    # la v2
#   scripts/entrenar_dqn_todos.sh resultados/dqn byun_nam # la v1
#
# Duracion medida con la v1 (RTX 3060 Ti, en paralelo): 2,9 / 5,0 / 4,8 h;
# ~1,25 GB de RAM por proceso. Ver el progreso:
#   tail -f resultados/dqn_v3/mapa_*.log
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
# OJO: Los scripts usan el install/: recompilar ANTES.
colcon build --packages-select tesis_sim > /dev/null
source install/setup.bash
source "${VENV_TESIS:-$HOME/venvs/tesis}/bin/activate"

if pgrep -f "scripts/entrenar_dqn.py" > /dev/null; then
  echo "FALLO: ya hay entrenamientos corriendo:" >&2
  pgrep -af "scripts/entrenar_dqn.py" >&2
  exit 1
fi
nvidia-smi --query-gpu=name,memory.used,memory.total --format=csv,noheader

SALIDA="${1:-resultados/dqn_v3}"
VARIANTE="${2:-protocolo}"
mkdir -p "$SALIDA"
for m in 1 2 3; do
  nohup python3 scripts/entrenar_dqn.py --mapa "$m" --variante "$VARIANTE" \
    --salida "$SALIDA/mapa_$m" >> "$SALIDA/mapa_$m.log" 2>&1 &
  echo "mapa $m: PID $!  (log: $SALIDA/mapa_$m.log)"
done
