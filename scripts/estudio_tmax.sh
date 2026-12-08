#!/bin/bash
# Estudio de t_max.
#
# 1. Bateria a t_max = 900 s de las 7 estrategias x 3 mapas x 10 reps (piloto);
#    las curvas exito vs t_max salen recortando con t_loc.
# 2. El KLD usa t_max para decidir (explora hasta 0,6 t_max): se corre ademas
#    a 600 y 300 s, sin recorte.
# Despues: scripts/curvas_tmax.py aplica el criterio pre-registrado.
#
# Uso (desacoplado; reanudable porque bateria_aislada.sh lo es):
#   setsid nohup scripts/estudio_tmax.sh > resultados/tmax.stdout 2>&1 < /dev/null &
set -eo pipefail
cd "$(dirname "$0")/.."
LOG=resultados/tmax.log
log() { echo "[$(date '+%d/%m %H:%M:%S')] $*" | tee -a "$LOG"; }

log "inicio: estudio de t_max"
T_MAX=900 scripts/bateria_aislada.sh resultados/tmax_900 "1 2 3" 10 \
  lawnmower polilla polilla_surge random_walk trayectoria_predefinida \
  kld_clustering dqn >> resultados/tmax_900.log 2>&1
log "bateria 900 s terminada"
T_MAX=600 scripts/bateria_aislada.sh resultados/tmax_kld_600 "1 2 3" 10 \
  kld_clustering >> resultados/tmax_kld_600.log 2>&1
log "KLD 600 s terminado"
T_MAX=300 scripts/bateria_aislada.sh resultados/tmax_kld_300 "1 2 3" 10 \
  kld_clustering >> resultados/tmax_kld_300.log 2>&1
log "KLD 300 s terminado"
source "${VENV_TESIS:-$HOME/venvs/tesis}/bin/activate"
python3 scripts/curvas_tmax.py > resultados/tmax_curvas.txt 2>&1 \
  && log "curvas en resultados/tmax_curvas.txt" \
  || log "FALLO curvas_tmax.py (ver resultados/tmax_curvas.txt)"
log "fin"
