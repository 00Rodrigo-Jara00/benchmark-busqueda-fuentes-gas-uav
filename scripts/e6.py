#!/usr/bin/env python3
"""
Orquestador de E6: recorre la matriz de una fase con UN GAZEBO NUEVO POR CORRIDA.

Lee la matriz de ``protocolo.yaml`` (``tesis_sim.matriz``), salta las corridas
que ya estan en la tabla (reanudacion por identificador) y, para cada una que
falte: levanta ``ign gazebo -s`` PAUSADO con el mapa de la corrida, llama a
``scripts/correr_corrida_e6.py`` y mata el servidor por PID. Antes de empezar
escribe o verifica el manifiesto (commit, hashes de la configuracion y de los
modelos del DQN): si cambiaron desde que se empezo la fase, se niega a seguir.

Uso (con el entorno cargado; ``scripts/e6.sh`` lo carga solo):
    python3 scripts/e6.py --fase piloto
    python3 scripts/e6.py --fase piloto --reps 1 --salida resultados/e6_prueba
    python3 scripts/e6.py --fase piloto --limite 10      # corta tras 10 corridas
    python3 scripts/e6.py --fase formal --sin-corte      # experimento adicional
    python3 scripts/e6.py --fase formal --downwash-niveles   # experimento adicional

Se puede interrumpir en cualquier momento (Ctrl-C, corte de luz): al volver a
lanzarlo sigue donde quedo. La corrida que estaba a medias se repite entera.
"""
from __future__ import annotations

import argparse
import datetime
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

from tesis_sim.config import cargar_entorno_comun, cargar_protocolo
from tesis_sim.matriz import enumerar, enumerar_downwash_niveles, enumerar_sin_corte
from tesis_sim.puente import puentes_vivos
from tesis_sim.runner import ErrorDeManifiesto, Registro, manifiesto

REPO = Path(__file__).resolve().parents[1]
#: Segundos que se le dan a Gazebo para arrancar (igual que bateria_aislada.sh).
ARRANQUE_GAZEBO = 6.0
#: Tope de una corrida, de pared. t_max = 300 s a RTF ~1 en el peor caso, mas
#: la medicion de memoria (el DQN carga PyTorch).
TOPE_CORRIDA = 1800.0
#: Corridas fallidas SEGUIDAS tras las que se detiene (algo anda mal en la
#: maquina, no en una corrida).
MAX_FALLAS_SEGUIDAS = 3


def gazebos_vivos() -> list:
    return subprocess.run(['pgrep', '-f', '^ign gazebo'],
                          capture_output=True, text=True).stdout.split()


def matar(proc: subprocess.Popen) -> None:
    """Por PID, nunca con pkill sobre un nombre (mataria al shell)."""
    if proc.poll() is None:
        proc.terminate()
        try:
            proc.wait(timeout=2)
        except subprocess.TimeoutExpired:
            proc.kill()
            proc.wait()


def matar_puentes_huerfanos() -> list:
    """Mata por GRUPO los puentes que dejo un hijo muerto a la fuerza.

    ``tesis_sim.puente`` lanza cada puente en su propio grupo de procesos y
    lo cierra al salir; pero si el hijo muere por SIGKILL (el tope de
    ``TOPE_CORRIDA``) no alcanza a cerrarlos. Con un puente de mas, cada
    ``multi_step`` se ejecuta dos veces. Dentro del bucle es
    seguro: el unico que pudo lanzarlos es el hijo que acaba de terminar.
    """
    pids = puentes_vivos()
    for pid in pids:
        try:
            os.killpg(os.getpgid(pid), signal.SIGKILL)
        except ProcessLookupError:
            pass
    return pids


def anotar(log: Path, texto: str) -> None:
    linea = f'{datetime.datetime.now():%Y-%m-%d %H:%M:%S}  {texto}'
    print(linea, flush=True)
    with open(log, 'a') as f:
        f.write(linea + '\n')


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.split('\n')[1])
    ap.add_argument('--fase', required=True, choices=('piloto', 'formal'))
    ap.add_argument('--salida', type=Path, default=None,
                    help='raiz de resultados (por defecto <registro.directorio>/e6)')
    ap.add_argument('--reps', type=int, default=None,
                    help='solo las primeras N repeticiones (prueba de aceptacion)')
    ap.add_argument('--limite', type=int, default=None,
                    help='detenerse tras N corridas nuevas (simula una interrupcion)')
    ap.add_argument('--sin-corte', action='store_true',
                    help='experimento adicional SIN CORTE: gemelas '
                         'de las corridas principales que no se detienen al '
                         'entrar en delta; por defecto en <resultados>/e7_sin_corte')
    ap.add_argument('--downwash-niveles', action='store_true',
                    help='experimento adicional: gemelas con '
                         'downwash en los niveles de ruido que el protocolo no '
                         'cubre; por defecto en <resultados>/e7_downwash_niveles')
    ap.add_argument('--estrategias', nargs='+', default=None,
                    help='solo estas estrategias (p. ej. el sin corte del KLD solo)')
    ap.add_argument('--forzar', action='store_true',
                    help='reanudar aunque el manifiesto haya cambiado (queda anotado)')
    args = ap.parse_args()

    if 'IGN_GAZEBO_RESOURCE_PATH' not in os.environ:
        sys.exit('FALLO: cargar el entorno (install/setup.bash) o usar scripts/e6.sh.')
    if gazebos_vivos():
        sys.exit('FALLO: hay servidores de Gazebo vivos; limpiar antes.')
    if puentes_vivos():
        # Al arrancar NO se matan solos: podrian ser de otra cosa que el usuario
        # tenga corriendo. Quedan tras un kill -9 del orquestador.
        sys.exit(f'FALLO: hay puentes ROS-Gazebo vivos (PID {puentes_vivos()}), '
                 'probablemente de una ejecucion interrumpida. Matarlos por PID '
                 '(kill <pid>) y relanzar.')

    comun = cargar_entorno_comun()
    protocolo = cargar_protocolo('protocolo.yaml', comun)
    if args.sin_corte and args.downwash_niveles:
        sys.exit('FALLO: --sin-corte y --downwash-niveles son experimentos distintos.')
    experimento = ('sin_corte' if args.sin_corte
                   else 'downwash_niveles' if args.downwash_niveles else 'e6')
    defecto = 'e6' if experimento == 'e6' else f'e7_{experimento}'
    raiz = args.salida or REPO / protocolo.directorio_resultados / defecto
    if experimento != 'e6' and (raiz / args.fase).resolve() == \
            (REPO / protocolo.directorio_resultados / 'e6' / args.fase).resolve():
        sys.exit('FALLO: un experimento adicional no puede escribir en la tabla de E6.')
    registro = Registro(raiz, args.fase)
    dir_modelos = Path(protocolo.estrategia('dqn').params['directorio_modelos'])
    if not dir_modelos.is_absolute():
        dir_modelos = REPO / dir_modelos
    actual = manifiesto(protocolo, REPO, dir_modelos)
    actual['experimento'] = experimento
    if args.fase == 'formal' and actual['git_sucio'] and not args.forzar:
        # La prueba de aceptacion corrio con cambios sin commitear: el
        # commit del manifiesto no describia exactamente el codigo. En la
        # fase formal eso no se acepta.
        sys.exit('FALLO: hay cambios sin commitear en archivos versionados. '
                 'La fase formal debe correr sobre un commit exacto.')
    try:
        registro.abrir(actual, forzar=args.forzar)
    except ErrorDeManifiesto as e:
        sys.exit(f'FALLO: {e}')

    corridas = {'e6': enumerar, 'sin_corte': enumerar_sin_corte,
                'downwash_niveles': enumerar_downwash_niveles}[experimento](
        protocolo, args.fase, comun)
    if args.reps is not None:
        corridas = tuple(c for c in corridas if c.clave.repeticion < args.reps)
    if args.estrategias is not None:
        corridas = tuple(c for c in corridas if c.clave.estrategia in args.estrategias)
    hechas = registro.hechas()
    pendientes = [c for c in corridas if c.identificador not in hechas]
    log = registro.dir / 'e6.log'
    anotar(log, f'fase {args.fase}: {len(corridas)} en la matriz, '
                f'{len(corridas) - len(pendientes)} hechas, {len(pendientes)} pendientes')

    nuevas = fallas_seguidas = 0
    for corrida in pendientes:
        if args.limite is not None and nuevas >= args.limite:
            anotar(log, f'limite de {args.limite} corridas alcanzado; se detiene')
            break
        mundo = Path(corrida.mapa_yaml).stem + '.sdf'
        with open(registro.dir / 'gazebo.log', 'w') as glog:
            gz = subprocess.Popen(['ign', 'gazebo', '-s', '-v', '1', mundo],
                                  stdout=glog, stderr=subprocess.STDOUT)
        try:
            time.sleep(ARRANQUE_GAZEBO)
            hijo = subprocess.run(
                [sys.executable, str(REPO / 'scripts' / 'correr_corrida_e6.py'),
                 '--fase', args.fase, '--id', corrida.identificador,
                 '--salida', str(raiz)]
                + ([f'--{experimento.replace("_", "-")}'] if experimento != 'e6' else []),
                cwd=REPO, capture_output=True, text=True, timeout=TOPE_CORRIDA)
            ok = hijo.returncode == 0
            salida = (hijo.stdout.strip().splitlines() or [''])[-1]
            if not ok:
                salida = f'FALLO ({hijo.returncode}): {hijo.stderr.strip()[-400:]}'
        except subprocess.TimeoutExpired:
            ok, salida = False, f'FALLO: supero {TOPE_CORRIDA:.0f} s'
        finally:
            matar(gz)
            time.sleep(1)
            huerfanos = matar_puentes_huerfanos()
            if huerfanos:
                anotar(log, f'puentes huerfanos de {corrida.identificador} '
                            f'eliminados: {huerfanos}')
        if gazebos_vivos():
            anotar(log, f'FALLO: quedo un Gazebo vivo tras {corrida.identificador}')
            sys.exit(1)
        nuevas += 1
        anotar(log, f'[{len(hechas) + nuevas}/{len(corridas)}] '
                    + (salida if ok else f'{corrida.identificador}  {salida}'))
        fallas_seguidas = 0 if ok else fallas_seguidas + 1
        if fallas_seguidas >= MAX_FALLAS_SEGUIDAS:
            anotar(log, f'{MAX_FALLAS_SEGUIDAS} fallas seguidas; se detiene')
            sys.exit(1)

    faltan = len([c for c in corridas if c.identificador not in registro.hechas()])
    anotar(log, f'fin: faltan {faltan} de {len(corridas)}')


if __name__ == '__main__':
    main()
