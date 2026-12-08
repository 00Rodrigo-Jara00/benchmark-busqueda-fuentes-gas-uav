#!/bin/bash
# Repite UNA corrida de E6 con la GUI de Gazebo abierta, a ritmo real, con la
# fuente dibujada (columna roja, zona de exito de radio delta a la altitud de
# vuelo y humo). Al terminar la compara bit a bit con la guardada en
# resultados/e6/<fase>/series/. SOLO PARA MIRAR: no escribe en resultados/.
#
#   scripts/ver_corrida.sh formal__mapa2__ruido0__dqn__rep004
#   scripts/ver_corrida.sh formal__mapa2__ruido0__dqn__rep004 --rapido   # sin tope de tiempo real
#   scripts/ver_corrida.sh formal__mapa2__ruido0__dqn__rep004 --periodo 0.5   # pluma cada 0,5 s
#   scripts/ver_corrida.sh formal__mapa2__ruido0__dqn__rep004 --3d   # PROTOTIPO: pluma en capas, sin humo
#
# Sin `set -u`: rompe setup.bash de ROS.
set -eo pipefail
cd "$(dirname "$0")/.."
REPO=$PWD

ID=${1:?uso: scripts/ver_corrida.sh <identificador> [--rapido] [--periodo S] [--3d]}
shift
RAPIDO=
PERIODO=()
TRES_D=()
while [[ $# -gt 0 ]]; do
    case "$1" in
        --rapido) RAPIDO=--rapido; shift ;;
        --periodo) PERIODO=(--periodo-pluma "${2:?falta el valor de --periodo}"); shift 2 ;;
        --3d) TRES_D=(--pluma-3d); shift ;;
        *) echo "FALLO: opcion desconocida $1"; exit 1 ;;
    esac
done
FASE=${ID%%__*}
MAPA=$(echo "$ID" | sed -n 's/.*__mapa\([0-9]\)__.*/\1/p')
[[ "$FASE" == piloto || "$FASE" == formal ]] || { echo "FALLO: fase desconocida en $ID"; exit 1; }
[[ -n "$MAPA" ]] || { echo "FALLO: no se reconoce el mapa en $ID"; exit 1; }

source /opt/ros/humble/setup.bash
source install/setup.bash
source "${VENV_TESIS:-$HOME/venvs/tesis}/bin/activate"
export IGN_IP=127.0.0.1

if pgrep -f '^ign gazebo' > /dev/null; then
    echo "FALLO: ya hay un Gazebo vivo (pgrep -af '^ign gazebo'); cerrarlo antes."
    exit 1
fi

TMP=$(mktemp -d /tmp/ver_corrida_XXXXXX)
if [[ "$RAPIDO" == --rapido ]]; then
    MUNDO=mapa_$MAPA.sdf                        # el del benchmark, sin tope
else
    python3 scripts/generar_mundos.py --tiempo-real "$TMP/mundos" > /dev/null
    MUNDO=$TMP/mundos/mapa_$MAPA.sdf             # copia con RTF 1
fi

# GUI = la configuracion por defecto de Gazebo + el plugin que apaga la
# escritura de profundidad del humo (sin el, cada bocanada deja un recuadro
# vacio en la pluma). No se toca ~/.ignition/gazebo/6/gui.config.
python3 - "$TMP/gui.config" <<'FIN_GUI'
import sys
from pathlib import Path
base = Path('/usr/share/ignition/ignition-gazebo6/gui/gui.config').read_text()
bloque = '''<plugin filename="HumoSinProfundidad" name="Humo sin profundidad">
  <ignition-gui>
    <property key="resizable" type="bool">false</property>
    <property key="width" type="double">5</property>
    <property key="height" type="double">5</property>
    <property key="state" type="string">floating</property>
    <property key="showTitleBar" type="bool">false</property>
  </ignition-gui>
</plugin>
'''
# OJO: AL PRINCIPIO de la lista: agregado al final, la GUI de Gazebo casi nunca
# lo cargaba.
i = base.index('<plugin ')
Path(sys.argv[1]).write_text(base[:i] + bloque + base[i:])
FIN_GUI
export IGN_GUI_PLUGIN_PATH="$REPO/install/tesis_worlds/lib/tesis_worlds/gui_plugins${IGN_GUI_PLUGIN_PATH:+:$IGN_GUI_PLUGIN_PATH}"
# -v 3: el plugin avisa en el log cuando arregla el humo.
ign gazebo -v 3 --gui-config "$TMP/gui.config" "$MUNDO" > "$TMP/gazebo.log" 2>&1 &
GZ=$!
sleep 8
# Camara: vista general del area desde el sur.
python3 - <<'EOF' > "$TMP/camara.txt"
import math
cam, obj = (0.0, -62.0, 42.0), (0.0, 0.0, 0.0)
dx, dy, dz = (o - c for o, c in zip(obj, cam))
yaw, pitch = math.atan2(dy, dx), -math.atan2(dz, math.hypot(dx, dy))
cy, sy = math.cos(yaw / 2), math.sin(yaw / 2)
cp, sp = math.cos(pitch / 2), math.sin(pitch / 2)
print(f'pose: {{position: {{x: {cam[0]} y: {cam[1]} z: {cam[2]}}} '
      f'orientation: {{x: {-sy * sp} y: {cy * sp} z: {sy * cp} w: {cy * cp}}}}}')
EOF
ign service -s /gui/move_to/pose --reqtype ignition.msgs.GUICamera \
    --reptype ignition.msgs.Boolean --timeout 3000 --req "$(cat "$TMP/camara.txt")" > /dev/null || true

echo "Corriendo $ID con la GUI (la fuente aparece al terminar el despegue)..."
python3 scripts/correr_corrida_e6.py --fase "$FASE" --id "$ID" \
    --salida "$TMP/salida" --visual "${PERIODO[@]}" "${TRES_D[@]}"

python3 - "$REPO/resultados/e6/$FASE/series/$ID.npz" "$TMP/salida/$FASE/series/$ID.npz" <<'EOF'
import sys
from pathlib import Path
import numpy as np
guardada, nueva = map(Path, sys.argv[1:])
if not guardada.exists():
    print(f'(no hay serie guardada en {guardada}: nada que comparar)')
    sys.exit(0)
a, b = np.load(guardada), np.load(nueva)
distintas = [k for k in a.files
             if k not in b.files or a[k].shape != b[k].shape or not np.array_equal(a[k], b[k])]
print('IDENTICA bit a bit a la guardada' if not distintas
      else f'OJO: DISTINTA de la guardada en: {distintas}')
EOF

if [[ ${#TRES_D[@]} -eq 0 ]]; then
    if grep -q "HumoSinProfundidad\] depth write apagado" "$TMP/gazebo.log"; then
        echo "Humo: plugin activo (sin recuadros en la pluma)."
    else
        echo "OJO: Humo: el plugin HumoSinProfundidad NO actuo; puede haber recuadros"
        echo "   vacios en la pluma. ¿colcon build de tesis_worlds? Log: $TMP/gazebo.log"
    fi
fi
echo "Gazebo sigue abierto para mirar. Cerrar su ventana para terminar."
wait $GZ || true
rm -rf "$TMP"
