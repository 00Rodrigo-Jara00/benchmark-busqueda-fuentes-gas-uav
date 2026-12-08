#!/bin/bash
# Carga el entorno (ROS, install/, venv) y lanza el orquestador de E6.
# Mismos argumentos que scripts/e6.py. Sin `set -u`: rompe setup.bash de ROS.
#   scripts/e6.sh --fase piloto
#   setsid nohup scripts/e6.sh --fase formal > resultados/e6_formal.stdout 2>&1 < /dev/null &
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source install/setup.bash
source "${VENV_TESIS:-$HOME/venvs/tesis}/bin/activate"
exec python3 scripts/e6.py "$@"
