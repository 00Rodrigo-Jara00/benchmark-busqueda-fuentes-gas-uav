#!/bin/bash
# Cadena de los experimentos adicionales de E7:
#   1. SIN CORTE        1080 corridas, ~13 h -> resultados/e7_sin_corte/
#   2. DOWNWASH x NIVEL  540 corridas, ~6,5 h -> resultados/e7_downwash_niveles/
# Uno despues del otro (un solo Gazebo a la vez). Cada experimento se pasa
# hasta 2 veces: la segunda solo repite las corridas que fallaron sueltas (el
# orquestador reanuda por identificador). Al terminar cada uno corre su script
# de analisis, que verifica el pareo contra la formal.
#
# Estado:   resultados/e7_cadena.estado   (una linea por evento)
# Salidas:  resultados/e7_<experimento>.stdout, <carpeta>/formal/e6.log y analisis.txt
#
# Lanzar desacoplado de la terminal (de noche):
#   setsid nohup scripts/cadena_e7_extra.sh > resultados/e7_cadena.stdout 2>&1 < /dev/null &
# Mirar el avance:  tail -3 resultados/e7_sin_corte/formal/e6.log ; cat resultados/e7_cadena.estado
# Si se corta (luz, kill), relanzar igual: sigue donde quedo, sin repetir corridas.
cd "$(dirname "$0")/.." || exit 1
EST=resultados/e7_cadena.estado
anotar() { echo "$* $(date '+%F %T')" >> "$EST"; }

entorno() {
    source /opt/ros/humble/setup.bash && source install/setup.bash \
        && source "${VENV_TESIS:-$HOME/venvs/tesis}/bin/activate"
}

faltan() {  # $1 = carpeta del experimento; imprime cuantas corridas faltan
    tail -1 "$1/formal/e6.log" 2>/dev/null | sed -n 's/.*fin: faltan \([0-9]*\) de.*/\1/p'
}

correr() {  # $1 = opcion de e6.py, $2 = carpeta, $3 = script de analisis
    local opcion=$1 carpeta=$2 analisis=$3 nombre=${2#resultados/} pasada rc
    for pasada in 1 2; do
        anotar "INICIO $nombre pasada=$pasada"
        scripts/e6.sh --fase formal "$opcion" >> "resultados/$nombre.stdout" 2>&1
        rc=$?
        anotar "FIN $nombre pasada=$pasada rc=$rc faltan=$(faltan "$carpeta")"
        [ "$rc" -ne 0 ] && return "$rc"            # 3 fallas seguidas o preflight: algo anda mal
        [ "$(faltan "$carpeta")" = "0" ] && break
    done
    ( entorno && python3 "scripts/$analisis" ) > "resultados/${nombre}_analisis.stdout" 2>&1
    anotar "ANALISIS $nombre rc=$? $(sed -n 2p "resultados/${nombre}_analisis.stdout")"
    [ "$(faltan "$carpeta")" = "0" ]
}

# -- comprobaciones previas (las mismas que exige e6.py, antes de empezar) --------
if pgrep -f '^ign gazebo' > /dev/null; then
    echo 'FALLO: hay servidores de Gazebo vivos.'; exit 1
fi
if [ -n "$(git status --porcelain --untracked-files=no)" ]; then
    echo 'FALLO: cambios sin commitear; la fase formal exige un commit exacto.'; exit 1
fi

anotar "CADENA_INICIO commit=$(git rev-parse --short HEAD)"
correr --sin-corte resultados/e7_sin_corte analizar_sin_corte.py
rc=$?
if [ "$rc" -ne 0 ]; then
    anotar "SIN_CORTE_INCOMPLETO rc=$rc (se sigue con el downwash: son independientes)"
fi
correr --downwash-niveles resultados/e7_downwash_niveles analizar_downwash_niveles.py
anotar "CADENA_FIN rc=$?"
