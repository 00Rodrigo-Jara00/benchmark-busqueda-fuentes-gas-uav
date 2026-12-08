#!/bin/bash
# Bateria de corridas sobre Gazebo real con UN SERVIDOR NUEVO POR CORRIDA.
#
# Por que: dos corridas seguidas sobre el mismo servidor no son
# identicas bit a bit; el reset hereda estado del servidor. Con un servidor
# nuevo por corrida la trayectoria se reproduce exactamente. Cuesta ~10 s de
# arranque por corrida.
#
# Uso:
#   scripts/bateria_aislada.sh SALIDA_DIR MAPAS REPS ESTRATEGIA [ESTRATEGIA...]
#   scripts/bateria_aislada.sh resultados/bateria "1 2 3" 5 lawnmower random_walk
#   T_MAX=900 scripts/bateria_aislada.sh resultados/tmax "1 2 3" 10 lawnmower
#    
#
# Deja un CSV por (mapa, estrategia) en SALIDA_DIR y los parciales en
# SALIDA_DIR/partes/. Mata cada servidor por PID (nunca pkill sobre el nombre
# de un script: mataria al shell que lo lanza).
set -eo pipefail
cd "$(dirname "$0")/.."
source /opt/ros/humble/setup.bash
source install/setup.bash
source "${VENV_TESIS:-$HOME/venvs/tesis}/bin/activate"

SALIDA=$1; MAPAS=$2; REPS=$3; shift 3
mkdir -p "$SALIDA/partes"

if pgrep -f "^ign gazebo" >/dev/null; then
  echo "FALLO: hay servidores de Gazebo vivos; limpiar antes." >&2; exit 1
fi

for m in $MAPAS; do
  for e in "$@"; do
    for ((r = 0; r < REPS; r++)); do
      parte="$SALIDA/partes/mapa${m}_${e}_rep$(printf %03d $r).csv"
      [ -s "$parte" ] && continue          # reanudable
      ign gazebo -s -v 1 "mapa_$m.sdf" > "$SALIDA/partes/gazebo.log" 2>&1 &
      GZ=$!
      sleep 6
      python3 scripts/correr_baselines_gazebo.py --mundo "mapa_$m" \
        --mapa "mapa_$m.yaml" --estrategias "$e" --reps 1 --rep-inicial "$r" \
        --salida "$parte" ${T_MAX:+--t-max "$T_MAX"} | grep -v '^->' || true
      kill "$GZ" 2>/dev/null || true; sleep 2; kill -9 "$GZ" 2>/dev/null || true
      sleep 1
      if pgrep -f "^ign gazebo" >/dev/null; then
        echo "FALLO: quedo un servidor de Gazebo vivo tras la corrida $parte" >&2
        exit 1
      fi
    done
    python3 - "$SALIDA" "$m" "$e" <<'PY'
import csv, glob, sys
salida, m, e = sys.argv[1:]
filas = []
for p in sorted(glob.glob(f'{salida}/partes/mapa{m}_{e}_rep*.csv')):
    filas += list(csv.DictReader(open(p)))
cols = list(dict.fromkeys(k for f in filas for k in f))
with open(f'{salida}/mapa{m}_{e}.csv', 'w', newline='') as f:
    w = csv.DictWriter(f, fieldnames=cols, restval=''); w.writeheader(); w.writerows(filas)
print(f'-> {salida}/mapa{m}_{e}.csv ({len(filas)} corridas)')
PY
  done
done
